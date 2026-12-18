import json, re, sys
import pandas as pd

ID_RE = re.compile(r"[\w\-]+::[a-z_]+::\d+")

ans_file = sys.argv[1] if len(sys.argv) > 1 else "eval/results/answers_v1_qwen253b.jsonl"

tests = {t["qid"]: t for t in
         (json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8"))}
answers = [json.loads(l) for l in open(ans_file, encoding="utf-8")]

rows = []
for a in answers:
    t = tests[a["qid"]]
    gold = set(t["gold_chunk_ids"])
    text = a["answer"].strip()
    abstained = text.upper().startswith("NOT_FOUND")
    cited = set(ID_RE.findall(text)) & set(a["contexts"])   # whole IDs only, no substring matches
    rows.append({
        "qid": a["qid"],
        "type": t["type"],
        "answerable": bool(gold),
        "abstained": abstained,
        "gold_in_context": bool(gold & set(a["contexts"])) if gold else None,
        "cites_gold": bool(gold & cited) if gold else None,
        "cite_precision": (len(gold & cited) / len(cited)) if (gold and cited) else None,
        "n_cited": len(cited),
        "question": t["question"],
        "gold_answer": t["gold_answer"],
        "answer": text,
        "correct": "",     # fill by hand: 1 or 0
        "faithful": "",    # fill by hand: 1 or 0
    })

df = pd.DataFrame(rows)
A, U = df[df.answerable], df[~df.answerable]
ans = A[~A.abstained]

print(f"Answerable (n={len(A)})")
print(f"  gold chunk in top-4 context : {A.gold_in_context.mean():.3f}")
print(f"  false abstention rate       : {A.abstained.mean():.3f}")
print(f"  cites a gold chunk          : {ans.cites_gold.mean():.3f}")
print(f"  mean citation precision     : {ans.cite_precision.mean():.3f}")
print(f"  mean # chunks cited         : {ans.n_cited.mean():.2f}")
print(f"Unanswerable (n={len(U)})")
print(f"  correct abstention rate     : {U.abstained.mean():.3f}")
print(f"  hallucinated answers        : {(~U.abstained).sum()} of {len(U)}")

out_csv = ans_file.replace("answers_", "gen_review_").replace(".jsonl", ".csv")
df.to_csv(out_csv, index=False, encoding="utf-8-sig")
print("\nWrote", out_csv, "for manual grading")