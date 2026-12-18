import sys, time, json
sys.path.insert(0, "src")
import rag

tests = [json.loads(l) for l in open("eval/test_set.jsonl", encoding="utf-8")]
qs = [t["question"] for t in tests[:6]]

for model in ["qwen2.5:3b", "llama3.1:8b"]:
    rag.MODEL = model
    rag.llm("Reply with OK.", "OK?")          # warm-up: loads the model, not timed
    t_ret, t_llm = [], []
    for q in qs:
        t0 = time.time(); idxs = rag.R.dense_rerank(q, 4); t1 = time.time()
        rag.llm(rag.PROMPTS["v2"], rag.build_prompt(q, idxs)); t2 = time.time()
        t_ret.append(t1 - t0); t_llm.append(t2 - t1)
    print(f"{model}: retrieval+rerank {sum(t_ret)/len(qs):.1f}s, LLM {sum(t_llm)/len(qs):.1f}s per question")