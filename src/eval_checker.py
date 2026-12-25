from sklearn.metrics import classification_report
from tqdm import tqdm
from load_data import load_cases
from checker import check_claim

cases = load_cases("dev")
true = [c["label"] for c in cases]
preds = [check_claim(c["claim"], c["sentences"], threshold=0) for c in tqdm(cases)]


for t in [0.5, 0.7, 0.9, 0.97]:
    guess = [p["label"] if p["score"] > t else "not_found" for p in preds]
    print(f"\nthreshold {t}")
    print(classification_report(true, guess, zero_division=0))