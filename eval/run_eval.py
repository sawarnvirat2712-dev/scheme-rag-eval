import json, os
import numpy as np, pandas as pd
import retrievers as R

tests = [json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8")]
tests = [t for t in tests if t["gold_chunk_ids"]]

METHODS = {
    "dense": R.dense,
    "bm25": R.bm25,
    "hybrid": R.hybrid,
    "dense+rerank": R.dense_rerank,
    "hybrid+rerank": R.hybrid_rerank,
}

def rank_of(ids, pred):
    return next((r + 1 for r, i in enumerate(pred) if i in ids), np.nan)

summary, per_q = [], {}
for name, fn in METHODS.items():
    ranks, sranks = [], []
    for t in tests:
        pred = [R.ids[i] for i in fn(t["question"], 10)]
        gold = set(t["gold_chunk_ids"])
        slugs = {g.split("::")[0] for g in gold}
        ranks.append(rank_of(gold, pred))
        sranks.append(next((r + 1 for r, p in enumerate(pred) if p.split("::")[0] in slugs), np.nan))
    r = pd.Series(ranks); s = pd.Series(sranks)
    per_q[name] = r
    summary.append({
        "method": name,
        "R@1": (r <= 1).mean(), "R@3": (r <= 3).mean(), "R@5": (r <= 5).mean(),
        "R@10": (r <= 10).mean(), "MRR@10": (1 / r).fillna(0).mean(),
        "scheme R@1": (s <= 1).mean(),
        "n_miss@5": int((~(r <= 5)).sum()),
    })

out = pd.DataFrame(summary).round(3)
print(out.to_string(index=False))
os.makedirs("eval/results", exist_ok=True)
out.to_csv("eval/results/retrieval_comparison.csv", index=False)
pd.DataFrame(per_q, index=[t["qid"] for t in tests]).to_csv("eval/results/per_question_ranks.csv")