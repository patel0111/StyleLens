"""Small web server for the app (Python standard library only). Uploaded photos stay in memory."""
import base64
import binascii
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

from PIL import Image

import core
import images

ROOT = Path(__file__).parent
MAX_BODY = 12 * 1024 * 1024


class Store:
    """Catalogue + search. `embed` turns a PIL image into a normalised vector."""

    def __init__(self, products, embeddings, embed, image_folder, has_stock, use_hd=True):
        assert len(products) == len(embeddings), "products and embeddings do not match"
        self.products, self.embeddings, self.embed = products.reset_index(drop=True), embeddings, embed
        self.folder, self.has_stock, self.use_hd = Path(image_folder), has_stock, use_hd
        self.row_of = {int(pid): row for row, pid in enumerate(self.products["id"])}
        self.hd_cache, self.hd_failures, self.lock = {}, 0, Lock()

    def meta(self):
        counts = self.products["articleType"].value_counts()
        return {"total": len(self.products), "hasStock": self.has_stock,
                "categories": [[str(k), int(v)] for k, v in counts.items()],
                "genders": sorted(str(g) for g in self.products["gender"].dropna().unique())}

    def item(self, row, score):
        p = self.products.iloc[row]
        text = lambda k: str(p[k]) if k in p and p[k] == p[k] else ""
        return {"id": int(p["id"]), "name": text("productDisplayName"), "category": text("articleType"),
                "colour": text("baseColour"), "gender": text("gender"), "score": round(float(score), 4),
                "stock": bool(p["in_stock"] == 1) if self.has_stock else None}

    def search(self, body):
        embedding_ms = None
        start = time.perf_counter()
        mode = body.get("mode")
        top_k = min(max(int(body.get("topK", 12)), 1), 48)
        rows = core.filter_rows(self.products, body.get("category") or "All", body.get("gender") or "All",
                                bool(body.get("stockOnly")) and self.has_stock)
        if mode == "photo":
            try:
                raw = base64.b64decode(body["image"].split(",", 1)[-1], validate=True)
                picture = core.prepare_image(Image.open(io.BytesIO(raw)))
            except (KeyError, binascii.Error, OSError, AttributeError):
                raise ValueError("That file could not be read as an image.")
            with self.lock:
                embedding_start = time.perf_counter()
                query = self.embed(picture)
                embedding_ms = round(
        (time.perf_counter() - embedding_start) * 1000, 2
    )
            found = core.rank(self.embeddings, query, rows, top_k)
        elif mode == "similar":
            source = self.row_of.get(int(body.get("id", -1)))
            if source is None:
                raise ValueError("Unknown product.")
            found = core.rank(self.embeddings, self.embeddings[source], rows[rows != source], top_k)
        elif mode == "text":
            found = core.keyword_search(self.products, str(body.get("text", ""))[:200], rows, top_k)
        else:
            raise ValueError("Unknown search type.")
        return {
    "results": [self.item(r, s) for r, s in found],
    "embedding_ms": embedding_ms,
    "ms": round((time.perf_counter() - start) * 1000, 2),
    "searched": int(len(rows))
}
    def picture(self, product_id):
        """Full-resolution picture if it can be fetched, otherwise the small one."""
        if self.use_hd and self.hd_failures < 5:
            if product_id not in self.hd_cache:
                path = images.hd_image(product_id)
                if path is None:
                    self.hd_failures += 1          # stop trying after 5 failures in a row
                else:
                    self.hd_failures, self.hd_cache[product_id] = 0, path
            if product_id in self.hd_cache:
                with Image.open(self.hd_cache[product_id]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((720, 960), Image.LANCZOS)
                    out = io.BytesIO()
                    im.save(out, "JPEG", quality=90)
                return out.getvalue(), True
        return (self.folder / f"{product_id}.jpg").read_bytes(), False


def make_server(store, port=7860):
    page = (ROOT / "web" / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, data, kind="application/json", cache="no-store"):
            if isinstance(data, dict):
                data = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parts = urlparse(self.path).path.rstrip("/").split("/")
            if parts[-1] in ("", "index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if parts[-2:] == ["api", "meta"]:
                return self.send(200, store.meta())
            if len(parts) >= 2 and parts[-2] == "img" and parts[-1].isdigit() and int(parts[-1]) in store.row_of:
                try:
                    data, is_hd = store.picture(int(parts[-1]))
                except OSError:
                    return self.send(404, {"error": "Picture not found"})
                return self.send(200, data, "image/jpeg", "private, max-age=3600" if is_hd else "no-store")
            self.send(404, {"error": "Not found"})

        def do_POST(self):
            if not urlparse(self.path).path.endswith("/api/search"):
                return self.send(404, {"error": "Not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                return self.send(413, {"error": "The photo is too large."})
            try:
                self.send(200, store.search(json.loads(self.rfile.read(length))))
            except (ValueError, TypeError) as error:
                self.send(400, {"error": str(error)})
            except Exception as error:
                print("Search failed:", repr(error), flush=True)
                self.send(500, {"error": "Search failed. Check the app log."})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
