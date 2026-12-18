import json, pandas as pd

runs = {
    "v1_3b": "eval/results/answers_v1_qwen253b.jsonl",
    "v2_3b": "eval/results/answers_v2_qwen253b.jsonl",
    "v2_8b": "eval/results/answers_v2_llama318b.jsonl",
}
tests = {t["qid"]: t for t in
         (json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8"))}
rows = {q: {"qid": q, "type": t["type"], "question": t["question"],
            "gold_answer": t["gold_answer"]} for q, t in tests.items()}
for name, path in runs.items():
    for l in open(path, encoding="utf-8"):
        a = json.loads(l)
        rows[a["qid"]][f"ans_{name}"] = a["answer"]
        rows[a["qid"]][f"correct_{name}"] = ""
df = pd.DataFrame(rows.values())
df.to_csv("eval/results/grading_sheet.csv", index=False, encoding="utf-8-sig")
print("wrote eval/results/grading_sheet.csv", df.shape)