import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

PREFIX = "Represent this sentence for searching relevant passages: "
ch = pd.read_json("data/parsed/chunks.jsonl", lines=True)
emb = np.load("index/embeddings.npy")
assert emb.shape[0] == len(ch)
ids = ch["chunk_id"].tolist()
texts = [re.sub(r"[#*]+", "", t) for t in ch["text"]]

dense_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
def tok(s): return re.findall(r"\w+", s.lower())


bm25_index = BM25Okapi([tok(t) for t in texts])
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def dense(q, k=10):
    v = dense_model.encode([PREFIX + q], normalize_embeddings=True)[0]
    return list(np.argsort(-(emb @ v))[:k])


def bm25(q, k=10):
    return list(np.argsort(-bm25_index.get_scores(tok(q)))[:k])


def hybrid(q, k=10, pool=100, c=60):
    score = {}
    for lst in (dense(q, pool), bm25(q, pool)):
        for rank, i in enumerate(lst):
            score[i] = score.get(i, 0) + 1 / (c + rank + 1)
    return sorted(score, key=score.get, reverse=True)[:k]


def hybrid_rerank(q, k=10, n=30):
    cand = hybrid(q, n)
    s = reranker.predict([(q, texts[i]) for i in cand])
    return [cand[o] for o in np.argsort(-s)[:k]]


def dense_rerank(q, k=10, n=30):
    cand = dense(q, n)
    s = reranker.predict([(q, texts[i]) for i in cand])
    return [cand[o] for o in np.argsort(-s)[:k]]
