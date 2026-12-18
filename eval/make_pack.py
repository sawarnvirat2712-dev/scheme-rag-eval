import pandas as pd, sys

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
ch = pd.read_json("data/parsed/chunks.jsonl", lines=True)
ch["body"] = ch["text"].str.split("\n", n=1).str[1]
ch["idx"] = ch["chunk_id"].str.rsplit("::", n=1).str[1]
ch["n"] = ch["text"].str.len()

pool = ch[(ch["idx"] == "0")
          & ch["n"].between(300, 1100)
          & ~ch["body"].duplicated(keep=False)]

quota = {"Eligibility": 5, "Benefits": 5, "Documents required": 4,
         "How to apply": 3, "Overview": 3}
picked, used = [], set()
for sec, k in quota.items():
    p = pool[(pool["section"] == sec) & ~pool["slug"].isin(used)].sample(k, random_state=seed)
    used |= set(p["slug"])
    picked.append(p)
out = pd.concat(picked)

with open(f"eval/pack_{seed}.txt", "w", encoding="utf-8") as f:
    for _, r in out.iterrows():
        f.write(f"[{r['chunk_id']}]\n{r['text']}\n\n")
print("wrote", len(out), "chunks")