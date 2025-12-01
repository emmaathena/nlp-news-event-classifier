# download dataset

from datasets import load_dataset
import pandas as pd
from pathlib import Path

# create data/raw folder if not exists
Path("data/raw").mkdir(parents=True, exist_ok=True)

# load HF dataset
dataset = load_dataset("okite97/news-data")

# convert split(s) to pandas and save
df = dataset['train'].to_pandas()

df.to_csv("data/raw/news_raw.csv", index=False)

print("Saved dataset to data/raw/news_raw.csv")
