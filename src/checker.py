from sentence_transformers import CrossEncoder
from search import find_evidence
from decide import decide

model = CrossEncoder("cross-encoder/nli-deberta-v3-small")


def score_claim(claim, sentences, k=10):
    ids = find_evidence(claim, sentences, k)
    probs = model.predict([(sentences[i], claim) for i in ids], apply_softmax=True)
    names = [model.model.config.id2label[j].lower() for j in range(3)]
    return [{"id": i, **dict(zip(names, map(float, row)))} for i, row in zip(ids, probs)]


def check_claim(claim, sentences):
    return decide(score_claim(claim, sentences))