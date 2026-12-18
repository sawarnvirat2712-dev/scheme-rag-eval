import sys, os, re, json, requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
os.chdir(ROOT)

import retrievers as R

MODEL = "qwen2.5:3b"   # overridden by the 2nd command-line argument

RULES_V1 = """You answer questions about Indian government schemes using ONLY the numbered context passages.

Rules:
1. Write the answer as one or two complete sentences in plain English, stating the actual facts (names, amounts, dates, steps).
2. After the sentence(s), cite the passage ids you used in square brackets.
3. Use only facts stated in the passages. Never use outside knowledge and never invent amounts, dates or eligibility rules.
4. If the passages do not contain the answer, reply with exactly: NOT_FOUND
5. Cite ONLY the passages that directly contain the facts in your answer.

Example:
Question: How much is the monthly stipend?
Answer: The monthly stipend is Rs. 250. [abc::benefits::0]"""

RULE_V2 = """
6. For yes/no questions, answer "Yes" or "No" when the passages state criteria that settle it, and briefly give the stated criterion. Use NOT_FOUND only when the passages do not contain the information."""

PROMPTS = {"v1": RULES_V1, "v2": RULES_V1 + RULE_V2}

def build_prompt(q, idxs):
    ctx = "\n\n".join(f"[{R.ids[i]}]\n{R.texts[i]}" for i in idxs)
    return (f"Context passages:\n{ctx}\n\nQuestion: {q}\n\n"
            "Write the answer sentence first, then the citation.\nAnswer:")

def llm(system, prompt):
    r = requests.post("http://localhost:11434/api/chat", json={
        "model": MODEL, "stream": False, "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}]}, timeout=900)
    data = r.json()
    if "message" not in data:
        raise RuntimeError(f"Ollama error: {data}")
    return data["message"]["content"].strip()

def answer(q, system, k=4):
    idxs = R.dense_rerank(q, k)
    raw = llm(system, build_prompt(q, idxs))
    out = raw
    text_only = re.sub(r"\[[^\]]*\]", "", out).strip()
    if out.upper().startswith("NOT_FOUND"):
        out = "NOT_FOUND"
    elif len(text_only) < 15:
        out = llm(system + "\nIMPORTANT: your previous reply had no answer text. Write the sentence.",
                  build_prompt(q, idxs))
    return {"question": q, "answer": out, "raw": raw, "contexts": [R.ids[i] for i in idxs]}

if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    if len(sys.argv) > 2:
        MODEL = sys.argv[2]
    tag = MODEL.replace(":", "").replace(".", "")
    system = PROMPTS[version]
    out_path = f"eval/results/answers_{version}_{tag}.jsonl"
    print(f"RUN: prompt={version} model={MODEL} -> {out_path}")

    tests = [json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8")]
    os.makedirs("eval/results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for t in tests:
            a = answer(t["question"], system)
            a["qid"] = t["qid"]
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
            f.flush()
            print(t["qid"], "|", a["answer"][:90].replace("\n", " "))
    print("saved", out_path)