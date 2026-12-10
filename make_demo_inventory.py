"""Create SIMULATED stock data. The Kaggle dataset has no real stock, price or shop links."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
products = pd.read_csv(ROOT / "fashion_app_data" / "products.csv")
in_stock = (np.random.RandomState(42).rand(len(products)) < 0.8).astype(int)
pd.DataFrame({"id": products["id"], "in_stock": in_stock}).to_csv(ROOT / "inventory.csv", index=False)
print(f"Simulated stock: {in_stock.sum()} of {len(in_stock)} products marked in stock")
