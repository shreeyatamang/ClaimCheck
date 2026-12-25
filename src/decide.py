def decide(scores, k=10, t_support=0.5, t_contra=0.5):
    top = scores[:k]
    yes = max(top, key=lambda s: s["entailment"])
    no = max(top, key=lambda s: s["contradiction"])

    if no["contradiction"] > max(t_contra, yes["entailment"]):
        return {"label": "contradicted", "evidence": no["id"]}
    if yes["entailment"] > t_support:
        return {"label": "supported", "evidence": yes["id"]}
    return {"label": "not_found", "evidence": None}