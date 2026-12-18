import json, re
import pandas as pd

ID_RE = re.compile(r"[\w\-]+::[a-z_]+::\d+")
RUNS = {
    "3B v1": "eval/results/answers_v1_qwen253b.jsonl",
    "3B v2": "eval/results/answers_v2_qwen253b.jsonl",
    "8B v2": "eval/results/answers_v2_llama318b.jsonl",
}
JUDGED = {"8B v2": {"q047", "q049", "q050"}}   # refusals in substance, wrong format
WRONG = {                                       # hand-graded correct = 0
    "3B v1": {"q003", "q010", "q017", "q029", "q031", "q034", "q036", "q043"},
    "3B v2": {"q017", "q022", "q029", "q031", "q034", "q043"},
    "8B v2": {"q030", "q038"},
}

tests = {t["qid"]: t for t in
         (json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8"))}

rows = []
for name, path in RUNS.items():
    false_abs = n_a = strict = judged = n_un = n_cite = 0
    precs, counts = [], []
    for l in open(path, encoding="utf-8"):
        a = json.loads(l)
        gold = set(tests[a["qid"]]["gold_chunk_ids"])
        text = a["answer"].strip()
        abst = text.upper().startswith("NOT_FOUND")
        if gold:
            n_a += 1
            if abst:
                false_abs += 1
                continue
            cited = set(ID_RE.findall(text)) & set(a["contexts"])
            counts.append(len(cited))
            n_cite += bool(gold & cited)
            if cited:
                precs.append(len(gold & cited) / len(cited))
        else:
            n_un += 1
            strict += abst
            judged += abst or a["qid"] in JUDGED.get(name, set())
    answered = n_a - false_abs
    rows.append({
        "run": name,
        "correct (hand)": f"{50 - len(WRONG[name])}/50",
        "false abstain": f"{false_abs}/{n_a}",
        "unanswerable strict": f"{strict}/{n_un}",
        "unanswerable judged": f"{judged}/{n_un}",
        "cites gold": f"{n_cite}/{answered}",
        "cite precision": round(sum(precs) / len(precs), 3),
        "avg chunks cited": round(sum(counts) / len(counts), 2),
    })
print(pd.DataFrame(rows).to_string(index=False))