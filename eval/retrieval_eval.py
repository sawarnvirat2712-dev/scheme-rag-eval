import json, os
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "

ch = pd.read_json("data/parsed/chunks.jsonl", lines=True)
emb = np.load("index/embeddings.npy")
assert emb.shape[0] == len(ch), "embeddings and chunks are out of sync (did embed.py run on a sample?)"
model = SentenceTransformer(MODEL)

tests = [json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8")]
answerable = [t for t in tests if t["gold_chunk_ids"]]
unanswerable = [t for t in tests if not t["gold_chunk_ids"]]

def retrieve(q, k=10):
    v = model.encode([PREFIX + q], normalize_embeddings=True)[0]
    s = emb @ v
    top = np.argsort(-s)[:k]
    return [(ch.iloc[i]["chunk_id"], float(s[i])) for i in top]

def first_rank(ids, match):
    return next((i + 1 for i, c in enumerate(ids) if match(c)), np.nan)

rows = []
for t in answerable:
    res = retrieve(t["question"])
    ids = [r[0] for r in res]
    gold = set(t["gold_chunk_ids"])
    gold_slugs = {g.split("::")[0] for g in gold}
    rows.append({
        "qid": t["qid"], "type": t["type"],
        "rank": first_rank(ids, lambda c: c in gold),
        "scheme_rank": first_rank(ids, lambda c: c.split("::")[0] in gold_slugs),
        "top1_score": res[0][1], "top1_id": ids[0],
    })
df = pd.DataFrame(rows)

def recall(col, k): return (df[col] <= k).mean()

print(f"Answerable questions: {len(df)}")
for k in (1, 3, 5, 10):
    print(f"Chunk Recall@{k}: {recall('rank', k):.3f}   Scheme Recall@{k}: {recall('scheme_rank', k):.3f}")
print(f"MRR@10 (chunk): {(1 / df['rank']).fillna(0).mean():.3f}")
print("\nRecall@5 by question type:")
print(df.groupby("type")["rank"].apply(lambda s: (s <= 5).mean()).round(3))

print("\nTop-1 similarity score (for a future abstention threshold):")
un_scores = [retrieve(t["question"], 1)[0][1] for t in unanswerable]
print(f"  answerable   mean={df['top1_score'].mean():.3f}")
print(f"  unanswerable mean={np.mean(un_scores):.3f}")

print("\nMisses (gold chunk not in top 5):")
print(df[~(df["rank"] <= 5)][["qid", "type", "rank", "scheme_rank", "top1_id"]].to_string(index=False))

os.makedirs("eval/results", exist_ok=True)
df.to_csv("eval/results/dense_baseline.csv", index=False)