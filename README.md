# Scheme RAG: evaluated retrieval-augmented QA over Indian government schemes

A retrieval-augmented question-answering system over 4,693 central and state government schemes, built with an emphasis on **measurement**: a hand-checked test set, separate retrieval and generation evaluation, controlled ablations, and an error analysis.

> **Not official advice.** Scheme details change. Always verify on [myScheme.gov.in](https://www.myscheme.gov.in).

## What this project shows

| Question | Answer from the experiments |
|---|---|
| Which retriever works best? | Dense retrieval + cross-encoder reranking (Recall@1 0.77, MRR 0.88). BM25 and hybrid search were worse than dense alone on this paraphrased question set. |
| Is retrieval or generation the bottleneck? | Generation. The gold passage was in the top-4 context for 100% of answerable questions. |
| Does the prompt matter? | Yes. A yes/no rule cut false refusals from 6/43 to 2/43 on the same 3B model, but introduced a confident wrong answer (q043). |
| Does a bigger model help? | Yes on accuracy (48/50 vs 44/50 correct), but it is about 3x slower on a 16 GB CPU laptop and follows the output format less strictly. |

## Pipeline

```
 myScheme data (CSV)
        |
   clean + parse  ->  section-level chunks (26,380)  ->  bge-small embeddings
                                                              |
 question -> embed -> top-30 by cosine -> cross-encoder rerank -> top-4 passages
                                                              |
                         LLM (Ollama: qwen2.5:3b or llama3.1:8b), answer + citations, or NOT_FOUND
```

- **Data**: [`smartduketech/indian-government-schemes-2025`](https://huggingface.co/datasets/smartduketech/indian-government-schemes-2025) (CC BY 4.0), itself derived from myScheme.gov.in. Please attribute both.
- **Chunking**: one chunk per section (overview, benefits, eligibility, how to apply, documents). Every chunk starts with `scheme name | state | owner`. Long sections are split at about 1,500 characters.
- **Embeddings**: `BAAI/bge-small-en-v1.5`, normalized, exact search with NumPy.
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 30 candidates.
- **Generation**: local models through Ollama, temperature 0, strict "answer only from passages, cite chunk ids, else `NOT_FOUND`" prompt.

## Evaluation setup

- **50 questions**: 43 answerable (benefits, eligibility, documents, how-to-apply, overview) and 7 unanswerable (3 where a scheme omits the detail, 4 where the topic is absent from the corpus).
- Each answerable question has one or more gold chunk ids and a gold answer. Unanswerable questions were checked by keyword search over the whole corpus and by reading every chunk of the scheme concerned.
- About a third of questions describe the user's situation without naming the scheme.
- **Label changes**: 3 of 50 gold labels (q021, q026, q027) were widened after error analysis, when the chunk text showed a second chunk also answered the question. Four more were corrected before any model ran (q031, q044, q045, q050). Scores were recomputed after each change.
- **Limits**: 50 questions is small, so one question moves a metric by 2 points. Results are indicative, not statistically tight.

## Results

### Retrieval (43 answerable questions)

| Method | R@1 | R@3 | R@5 | R@10 | MRR@10 | Right scheme @1 |
|---|---|---|---|---|---|---|
| Dense (bge-small) | 0.535 | 0.767 | 0.907 | 1.000 | 0.681 | 0.837 |
| BM25 | 0.395 | 0.628 | 0.698 | 0.767 | 0.535 | 0.744 |
| Hybrid (dense + BM25, RRF) | 0.442 | 0.721 | 0.860 | 0.907 | 0.606 | 0.791 |
| **Dense + rerank** | **0.767** | **1.000** | **1.000** | **1.000** | **0.880** | **0.907** |
| Hybrid + rerank | 0.767 | 1.000 | 1.000 | 1.000 | 0.880 | 0.907 |

Dense retrieval often found the right scheme but the wrong section (for example application steps instead of the documents list). The cross-encoder reads question and passage together and fixes most of those. Hybrid search did not help, probably because the questions paraphrase the source text, so keyword overlap is weak.

### Generation (50 questions, top-4 reranked passages)

| Run | Correct (graded) | False refusals | Unanswerable refused (strict / judged) | Cites a gold chunk | Citation precision | Latency per question |
|---|---|---|---|---|---|---|
| qwen2.5:3b, prompt v1 | 42/50 | 6/43 | 7/7 / 7/7 | 36/37 | 0.930 | about 30 s |
| qwen2.5:3b, prompt v2 (yes/no rule) | 44/50 | 2/43 | 7/7 / 7/7 | 37/41 | 0.876 | about 30 s |
| llama3.1:8b, prompt v2 | 48/50 | 0/43 | 4/7 / 7/7 | 39/43 | 0.831 | about 95 s |

- "Strict" requires the exact `NOT_FOUND` token. The 8B model refused in words on 3 questions without using the token, so both counts are reported.
- Faithfulness for the 8B run: **41 of 44** non-refusal answers are fully supported by the passages they cite.
- Latency is measured on a CPU-only 16 GB laptop and includes retrieval and reranking.
- "Cites a gold chunk" is a lower bound: some cited chunks are valid alternatives that are not in the gold set.

## Error analysis (selected)

| Case | Category | What happened |
|---|---|---|
| q017 | Source table flattened | The benefits table is one run-on line. The 3B model read the wrong cell (Rs. 500 instead of Rs. 1,500); the 8B read it correctly. |
| q022 | Wrong section | 3B v2 described the application steps when asked for documents. |
| q043 | Confident wrong scheme | After the yes/no rule, the 3B model named a research scholarship instead of the Tiatr competition. |
| q013, q035, q045 | Correct but unfaithful | The number is right, but the cited chunk does not contain it, or an extra qualifier was added. |
| q003 | Near-duplicate scheme | The 8B model cited a different, similar Gujarat scheme. |
| q047, q049, q050 | Format non-compliance | The 8B refused correctly but not with the exact token; q050 also cited unrelated chunks. |
| q021, q026, q027 | Incomplete gold label | A second chunk also answered the question (fixed, documented above). |
| `::1`, `::2` chunks | Chunking bug | Overlap is cut mid-word, so continuation chunks begin with fragments. Known limitation. |

## Limitations

- Small evaluation set; 3 labels were widened after seeing model errors.
- Source data is a third-party scrape of myScheme.gov.in. It may be outdated or contain errors (for example Scheme-II's description calls itself "Scheme-I"). Structured eligibility columns are sparse and were not used.
- Tables lose their structure in the source text.
- Prompt v2 and the 8B comparison were designed after seeing v1 results.
- Not tested on Hindi or mixed-language questions.
- Not legal, financial or eligibility advice.

## Run it

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/collect.py        # download dataset to data/raw/
python src/parse.py          # clean text
python src/chunk.py          # build chunks
python src/embed.py          # embed chunks into index/

python eval/run_eval.py                              # retrieval comparison
ollama pull qwen2.5:3b && ollama pull llama3.1:8b
python src/rag.py v2 qwen2.5:3b                      # generate answers
python eval/eval_generation.py eval/results/answers_v2_qwen253b.jsonl
python eval/summarize_runs.py

streamlit run app.py         # demo: live retrieval + precomputed answers
```

`data/` and `index/` are not committed. Rebuild them with the scripts above.

## Demo

`app.py` runs retrieval and reranking live (about 3 seconds per query) and shows the top passages. Answers for the 50 evaluation questions are precomputed with llama3.1:8b. A live-generation option works only on a machine with Ollama.

## Credits

Data: SmartDuke Technologies, `indian-government-schemes-2025` (CC BY 4.0), derived from myScheme.gov.in. Models: BAAI bge-small, MS MARCO MiniLM cross-encoder, Qwen2.5, Llama 3.1.