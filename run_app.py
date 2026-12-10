"""Load the trained model and exported catalogue, then start the web app."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel

import core
from server import Store, make_server

ROOT = Path(__file__).parent
DATA = ROOT / "fashion_app_data"
device = "cuda" if torch.cuda.is_available() else "cpu"
config = json.loads((DATA / "config.json").read_text())
MEAN = torch.tensor((0.4815, 0.4578, 0.4082)).view(3, 1, 1)
STD = torch.tensor((0.2686, 0.2613, 0.2758)).view(3, 1, 1)


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        clip = CLIPModel.from_pretrained(config["base_model"])
        self.vision, self.proj = clip.vision_model, clip.visual_projection

    def forward(self, x):
        return self.proj(self.vision(pixel_values=x).pooler_output)


model = Encoder()
state = torch.load(DATA / "model.pt", map_location="cpu", weights_only=True)
info = model.load_state_dict(state, strict=False)       # file holds only the fine-tuned weights
assert state and not info.unexpected_keys, "model.pt does not match this model"
model.to(device).eval()


@torch.inference_mode()
def embed(image):
    x = torch.from_numpy(np.asarray(core.square_224(image)).copy()).permute(2, 0, 1).float() / 255
    x = ((x - MEAN) / STD).unsqueeze(0).to(device)
    return torch.nn.functional.normalize(model(x), dim=1)[0].cpu().numpy()


inventory_file = ROOT / "inventory.csv"
inventory = pd.read_csv(inventory_file) if inventory_file.exists() else None
products = core.add_inventory(pd.read_csv(DATA / "products.csv"), inventory)
store = Store(products, np.load(DATA / "embeddings.npy"), embed, DATA / "images",
              has_stock=inventory is not None, use_hd=os.environ.get("HD_IMAGES", "1") == "1")
port = int(os.environ.get("PORT", 7860))
print(f"Ready on port {port} ({device}, {len(products)} products)", flush=True)
make_server(store, port).serve_forever()
