import json, re
import pandas as pd

ID_RE = re.compile(r"[\w\-]+::[a-z_]+::\d+")

run = "v2_llama318b"
chunks = pd.read_json("data/parsed/chunks.jsonl", lines=True).set_index("chunk_id")["text"]

rows = []
for l in open(f"eval/results/answers_{run}.jsonl", encoding="utf-8"):
    a = json.loads(l)
    ans = a["answer"].strip()
    if "NOT_FOUND" in ans.upper():          # refusals aren't graded for faithfulness
        continue
    ctx = set(a["contexts"])
    cited = [c for c in dict.fromkeys(ID_RE.findall(ans)) if c in ctx]   # ordered, de-duplicated
    rows.append({
        "qid": a["qid"],
        "answer": ans,
        "cited_ids": ";".join(cited),
        "cited_text": "\n---\n".join(chunks[c] for c in cited if c in chunks.index)[:1500],
        "faithful": "",
    })

pd.DataFrame(rows).to_csv(f"eval/results/faithfulness_{run}.csv", index=False, encoding="utf-8-sig")
print(len(rows), "answers to grade")