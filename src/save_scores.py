import json
import os
from tqdm import tqdm
from load_data import load_cases
from checker import score_claim

rows = [
    {"label": c["label"], "scores": score_claim(c["claim"], c["sentences"])}
    for c in tqdm(load_cases("dev"))
]

os.makedirs("results", exist_ok=True)
with open("results/dev_scores.json", "w") as f:
    json.dump(rows, f)