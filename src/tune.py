import json
from itertools import product
from sklearn.metrics import classification_report, f1_score
from decide import decide

with open("results/dev_scores.json") as f:
    rows = json.load(f)
true = [r["label"] for r in rows]


def predict(settings):
    return [decide(r["scores"], *settings)["label"] for r in rows]


levels = [0.5, 0.7, 0.9, 0.97, 0.99]
best = max(product([3, 5, 10], levels, levels),
           key=lambda s: f1_score(true, predict(s), average="macro"))

print("best k, t_support, t_contra:", best)
print(classification_report(true, predict(best), zero_division=0))