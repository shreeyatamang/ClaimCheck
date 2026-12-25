from load_data import load_cases
from search import find_evidence


cases = [c for c in load_cases("dev") if c["evidence"]]

for k in [1, 3, 5, 10]:
    found = 0
    for case in cases:
        top = find_evidence(case["claim"], case["sentences"], k)
        if set(top) & set(case["evidence"]):
            found += 1
    print(f"top {k}: {found / len(cases):.1%}")