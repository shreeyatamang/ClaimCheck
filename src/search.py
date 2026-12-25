from functools import lru_cache
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@lru_cache(maxsize=100)
def embed(sentences):
    return model.encode(list(sentences), convert_to_tensor=True)


def find_evidence(claim, sentences, k=5):
    claim_vector = model.encode(claim, convert_to_tensor=True)
    hits = util.semantic_search(claim_vector, embed(tuple(sentences)), top_k=k)[0]
    return [hit["corpus_id"] for hit in hits]