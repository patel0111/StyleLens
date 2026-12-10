"""Product pictures for display only. The model and search index are unchanged."""
import base64
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HD_DATASET = "paramaggarwal/fashion-product-images-dataset"
# The folder layout inside the full dataset is tried in this order
HD_PATHS = ("fashion-dataset/images/{id}.jpg", "fashion-dataset/fashion-dataset/images/{id}.jpg")


def kaggle_download(path):
    import kagglehub
    return kagglehub.dataset_download(HD_DATASET, path=path)


def hd_image(product_id, download=kaggle_download):
    """Return the local path of the full-resolution picture, or None if it cannot be fetched."""
    for pattern in HD_PATHS:
        try:
            path = Path(download(pattern.format(id=product_id)))
            with Image.open(path) as im:
                im.verify()
            return path
        except Exception as error:
            logging.warning("HD image %s not loaded (%s): %s", product_id, pattern, type(error).__name__)
    return None


def to_data_uri(path, max_side=520):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        buffer = io.BytesIO()
        im.save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def load_pictures(ids, small_folder, use_hd=True, download=kaggle_download):
    """For each id return (data_uri, is_hd). Falls back to the small picture."""
    def one(product_id):
        hd = hd_image(product_id, download) if use_hd else None
        if hd is not None:
            return to_data_uri(hd), True
        return to_data_uri(Path(small_folder) / f"{product_id}.jpg"), False
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, ids))
