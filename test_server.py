"""Tests the web server and page with a made-up catalogue and a stand-in model (colour only).
Run: python test_server.py            (add --browser to also click through the page)"""
import base64, io, json, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
import core
from server import Store, make_server

folder = Path(tempfile.mkdtemp())
colours = {"Black": (45,45,48), "Red": (156,45,40), "Blue": (45,80,150), "Green": (50,115,75), "Brown": (140,100,62), "Purple": (120,60,115)}
rows, vectors, n = [], [], 0
def vec(img):
    v = np.asarray(img.convert("RGB").resize((32,32)), dtype="float32").reshape(-1,3)
    v = v[v.sum(1) < 700].mean(0) if (v.sum(1) < 700).any() else v.mean(0)
    v = v - 90; return (v / (np.linalg.norm(v) + 1e-8)).astype("float32")
for kind in ["Handbags", "Tshirts", "Shoes"]:
    for name, rgb in colours.items():
        n += 1
        im = Image.new("RGB", (360,480), "white"); d = ImageDraw.Draw(im)
        if kind == "Handbags": d.rounded_rectangle((70,190,290,400), 26, fill=rgb); d.arc((120,100,240,260),180,360,fill=rgb,width=14)
        elif kind == "Tshirts": d.polygon([(120,100),(240,100),(320,170),(280,220),(250,195),(250,390),(110,390),(110,195),(80,220),(40,170)], fill=rgb)
        else: d.polygon([(55,270),(160,260),(210,300),(310,320),(310,370),(55,370)], fill=rgb)
        im.save(folder / f"{n}.jpg"); vectors.append(vec(im))
        rows.append(dict(id=n, productDisplayName=f"Sample {name} {kind[:-1]}", articleType=kind, baseColour=name, gender="Women" if n % 2 else "Men"))
products = core.add_inventory(pd.DataFrame(rows), pd.DataFrame({"id": range(1,n+1), "in_stock": [int(i % 5 != 0) for i in range(1,n+1)]}))
store = Store(products, np.stack(vectors), vec, folder, has_stock=True, use_hd=False)
server = make_server(store, 0); threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}/"

def call(path, body=None):
    req = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
def search(**body):
    status, data = call("api/search", body); return status, json.loads(data)

photo = "data:image/jpeg;base64," + base64.b64encode((folder / "2.jpg").read_bytes()).decode()
assert search(mode="photo", image=photo, topK=4)[1]["results"][0]["colour"] == "Red"
assert all(r["category"] == "Shoes" for r in search(mode="photo", image=photo, category="Shoes")[1]["results"])
assert all(r["stock"] for r in search(mode="photo", image=photo, stockOnly=True, topK=48)[1]["results"])
assert 2 not in [r["id"] for r in search(mode="similar", id=2, topK=48)[1]["results"]]
assert search(mode="text", text="blue handbag")[1]["results"][0]["name"] == "Sample Blue Handbag"
assert search(mode="photo", image="data:image/jpeg;base64,bm90IGFuIGltYWdl")[0] == 400
assert search(mode="similar", id=999)[0] == 400
assert search(mode="nonsense")[0] == 400
assert call("img/1")[0] == 200 and call("img/999")[0] == 404 and call("img/../server.py")[0] == 404 and call("server.py")[0] == 404
assert json.loads(call("api/meta")[1])["total"] == 18
print("Server tests passed")

if "--browser" in sys.argv:
    from playwright.sync_api import sync_playwright
    shots = Path(sys.argv[-1])
    with sync_playwright() as p:
        browser = p.chromium.launch(); page = browser.new_page(viewport={"width":1360,"height":900}); errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        # serve under a sub-path-like prefix check: all requests in the page are relative
        page.goto(base); page.wait_for_selector("#quick button"); page.screenshot(path=shots/"start.png")
        page.set_input_files("#file", str(folder/"2.jpg")); page.wait_for_selector("#editor:not([hidden])"); page.wait_for_timeout(300)
        b = page.locator("#preview").bounding_box()
        page.mouse.move(b["x"]+b["width"]*.1, b["y"]+b["height"]*.18); page.mouse.down(); page.mouse.move(b["x"]+b["width"]*.9, b["y"]+b["height"]*.88, steps=5); page.mouse.up()
        assert page.locator("#box").is_visible()
        page.click("#go"); page.wait_for_selector(".card"); page.wait_for_timeout(1000)
        assert page.locator(".card").count() == 12 and "Red" in page.locator(".card .name").first.inner_text()
        page.locator(".heart").first.click(); assert page.inner_text("#favCount") == "1"; page.wait_for_timeout(900)
        page.screenshot(path=shots/"results.png")
        page.locator(".open").first.click(); page.wait_for_timeout(500); page.screenshot(path=shots/"detail.png")
        page.click("#mSimilar"); page.wait_for_function("document.querySelector('#title').textContent.startsWith('More like')")
        page.click("#favBtn"); assert page.locator(".card").count() == 1; page.click("#favBtn")
        page.fill("#text","blue handbag"); page.press("#text","Enter"); page.wait_for_function("document.querySelector('#title').textContent.startsWith('Results for')")
        page.select_option("#category","Shoes"); page.wait_for_timeout(700)
        page.select_option("#category","All"); page.locator("#quick button").first.click(); page.wait_for_timeout(700)
        page.select_option("#sort","name"); page.click("#reset"); page.get_by_role("button", name="Men", exact=True).click(); page.wait_for_timeout(700)
        page.set_viewport_size({"width":390,"height":844}); page.wait_for_timeout(700)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "page scrolls sideways on a phone"
        page.evaluate("scrollTo(0,0)"); page.screenshot(path=shots/"phone.png")
        assert not errors, errors
        browser.close()
    print("Browser tests passed")
server.shutdown()
