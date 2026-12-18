import sys, os, json
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

st.set_page_config(page_title="Scheme RAG", layout="wide")

@st.cache_resource(show_spinner="Loading models (first run only)...")
def load_retriever():
    import retrievers as R
    return R

@st.cache_data
def load_cached():
    out, p = {}, ROOT / "eval/results/answers_v2_llama318b.jsonl"
    if p.exists():
        for l in open(p, encoding="utf-8"):
            a = json.loads(l)
            out[a["question"].strip()] = a["answer"]
    return out

@st.cache_data
def load_questions():
    return [json.loads(l)["question"]
            for l in open(ROOT / "eval/test_set.jsonl", encoding="utf-8")]

R = load_retriever()

st.title("Indian government schemes: retrieval-augmented search")
st.caption("bge-small retrieval + cross-encoder reranking. Not official advice; "
           "verify details on myScheme.gov.in. Data: smartduketech/indian-government-schemes-2025 (CC BY 4.0).")

examples = ["(type your own)"] + load_questions()
choice = st.selectbox("Pick an evaluation question or type your own", examples)
q = st.text_input("Question", value="" if choice == examples[0] else choice)
k = st.slider("Passages to show", 3, 8, 4)

if q:
    idxs = R.dense_rerank(q, k)
    st.subheader("Answer")
    cached = load_cached().get(q.strip())
    if cached:
        st.write(cached)
        st.caption("Precomputed with llama3.1:8b (prompt v2). Check it against the passages below.")
    else:
        st.info("No precomputed answer for this question.")
        if st.checkbox("Generate live with local Ollama (qwen2.5:3b, ~30 s)"):
            import rag
            rag.MODEL = "qwen2.5:3b"
            with st.spinner("Generating..."):
                try:
                    st.write(rag.answer(q, rag.PROMPTS["v2"], k=4)["answer"])
                except Exception as e:
                    st.error(f"Ollama not available: {e}")

    st.subheader("Retrieved passages (after reranking)")
    for rank, i in enumerate(idxs, 1):
        row = R.ch.iloc[i]
        title = row["text"].splitlines()[0]
        with st.expander(f"{rank}. {title}  [{row['section']}]", expanded=(rank == 1)):
            st.text(row["text"])
            st.caption(row["chunk_id"])