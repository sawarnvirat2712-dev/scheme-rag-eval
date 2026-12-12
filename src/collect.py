from datasets import load_dataset
import os

os.makedirs("data/raw", exist_ok=True)
ds = load_dataset("smartduketech/indian-government-schemes-2025")["train"]
ds.to_csv("data/raw/schemes_raw.csv")
print(ds)
