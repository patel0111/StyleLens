"""Search logic with no model or UI code, so it can be tested on its own."""
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def prepare_image(image):
    """Fix phone rotation and turn transparent areas white."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, image).convert("RGB")


def crop_image(image, left=0, top=0, right=0, bottom=0):
    """Trim a percentage from each side (each 0-45)."""
    left, top, right, bottom = (min(max(v, 0), 45) / 100 for v in (left, top, right, bottom))
    w, h = image.size
    x0, y0 = int(w * left), int(h * top)
    x1, y1 = max(w - int(w * right), x0 + 1), max(h - int(h * bottom), y0 + 1)
    return image.crop((x0, y0, x1, y1))


def square_224(image):
    """Same as the notebook: pad to a white square, then resize to 224 (bicubic)."""
    side = max(image.size)
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square.resize((224, 224), Image.BICUBIC)


def add_inventory(products, inventory):
    """Join stock data by product id. A product with no stock record counts as out of stock."""
    if inventory is None:
        return products.assign(in_stock=pd.NA)
    if inventory["id"].duplicated().any():
        raise ValueError("inventory has duplicate product ids")
    if not inventory["in_stock"].isin([0, 1]).all():
        raise ValueError("in_stock must be 0 or 1")
    merged = products.merge(inventory, on="id", how="left", validate="one_to_one")
    merged["in_stock"] = merged["in_stock"].fillna(0).astype(int)
    return merged


def filter_rows(products, category="All", gender="All", in_stock_only=False):
    keep = np.ones(len(products), dtype=bool)
    if category != "All":
        keep &= (products["articleType"] == category).to_numpy()
    if gender != "All":
        keep &= (products["gender"] == gender).to_numpy()
    if in_stock_only:
        keep &= (products["in_stock"] == 1).fillna(False).to_numpy(dtype=bool)
    return np.flatnonzero(keep)


def rank(embeddings, query, rows, top_k):
    """Exact cosine search (inputs are L2-normalised). Returns (row, score), best first."""
    if len(rows) == 0:
        return []
    scores = embeddings[rows] @ query
    order = np.argsort(-scores, kind="stable")[:int(top_k)]
    return [(int(rows[i]), float(scores[i])) for i in order]


def keyword_search(products, text, rows, top_k):
    """Text fallback: rank products by how many typed words appear in their details."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not words or len(rows) == 0:
        return []
    cols = ["productDisplayName", "articleType", "baseColour", "gender"]
    scored = []
    for row, values in zip(rows, products.iloc[rows][cols].fillna("").itertuples(index=False)):
        found = set(re.findall(r"[a-z0-9]+", " ".join(values).lower()))
        found |= {w + "s" for w in found} | {w[:-1] for w in found if w.endswith("s")}
        hits = len(words & found)
        if hits:
            scored.append((int(row), hits / len(words)))
    return sorted(scored, key=lambda r: -r[1])[:int(top_k)]
