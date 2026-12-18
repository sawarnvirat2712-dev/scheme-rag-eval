# Error analysis

This file records what went wrong in the evaluation, why, and what was (or was not) done about it. Question ids (q001 to q050) refer to `eval/test_set.jsonl`.

**How to read it.** Each case says whether the cause was *verified* (checked against the chunk text) or is a *hypothesis*. Answers were compared to the gold answers in the test set, and citations were checked against the retrieved chunk text.

**Runs referred to:** 3B v1 = qwen2.5:3b with the base prompt; 3B v2 = qwen2.5:3b with the yes/no rule added; 8B v2 = llama3.1:8b with the same v2 prompt. All use dense retrieval + cross-encoder reranking, top 4 passages.

## Summary

| Stage | Failure type | Questions | Status |
|---|---|---|---|
| Retrieval (dense only) | Right scheme, wrong section | q013, q024 | Fixed by reranking |
| Retrieval (dense only) | Wrong scheme, vocabulary mismatch | q017 | Fixed by reranking |
| Generation | False refusal on yes/no questions | q003, q010, q029, q031, q036, q043 (3B v1) | Mostly fixed by prompt v2 and by the 8B model |
| Generation | Wrong section chosen | q022 (3B v2) | Not fixed; not seen in v1 or 8B |
| Generation | Confident wrong scheme | q043 (3B v2) | Side effect of prompt v2; 8B answers correctly |
| Generation | Misread flattened table | q017 (3B, all runs) | 8B answers correctly |
| Generation | Wrong or incomplete answer | q034 (3B), q030, q038 (8B) | Not fixed |
| Citation | Correct answer, unsupported citation | q013, q035, q045 | Not fixed |
| Citation | Near-duplicate scheme cited | q003, q011, q006 | Not fixed |
| Output format | Refusal without the exact token, stray citations | q047, q049, q050, q023, q039 (8B) | Not fixed |
| Evaluation set | Gold label incomplete or wrong | q021, q026, q027, q031, q044, q045, q050 | Fixed, documented |
| Data / chunking | Source typos, mid-word overlap, vague text | see below | Documented only |

## 1. Retrieval errors (dense retriever, before reranking)

Dense retrieval alone missed the gold chunk in the top 5 for 4 of 43 questions. Cross-encoder reranking put the gold chunk in the top 3 for every question.

- **q013 and q024: right scheme, wrong section.** The scheme was found (scheme recall@3 was high) but another section of the same scheme ranked above the one that answered the question; the gold chunk was 6th. The bi-encoder embeds the whole chunk, so "Eligibility" and "Benefits" chunks of one scheme look similar. *Verified* from per-question ranks. The cross-encoder reads the question and chunk together and resolves this.
- **q017: wrong scheme, vocabulary mismatch.** The gold chunk ranked 10th for dense retrieval. The scheme's name is a transliterated Hindi title ("Theka Shramik, Gharelu Mahila Kamgar Evan Hamaal Shramik..."), while the question says "contract, domestic and loading workers". *Hypothesis:* the embedding model has little signal linking the English description to the transliterated name. BM25 did not help either, since no words overlap.
- **BM25 and hybrid search scored lower than dense.** *Hypothesis, not tested:* the questions paraphrase the source text, so keyword overlap is weak, and plain reciprocal rank fusion gives BM25 equal weight to dense. A weighted fusion was not tried.

## 2. Generation errors

### 2.1 False refusals on yes/no and "is there" questions

With prompt v1, the 3B model returned `NOT_FOUND` for six answerable questions (q003, q010, q029, q031, q036, q043). In every case the gold chunk was in the context (gold-in-context was 100%), so this is a generation problem. *Verified.*

- All six are questions whose answer needs a small inference ("income is 3 lakh, the limit is 2.5 lakh, so no") or a yes/no framing, rather than a sentence that can be quoted.
- Adding the yes/no rule (prompt v2) reduced refusals to 2 of 43 (q029, q031 still refuse). The 8B model refused none.

### 2.2 The cost of the yes/no rule: confident wrong answers

- **q043 (3B v2):** answered "Yes, the Tiatr Research Scholarship Program encourages college students to take part in Tiatr performances." The retrieved chunk describes scholarships for *research about* Tiatr, not for performing it. The correct scheme (Tiatr Competition for Educational Institutions) was in the context. 3B v1 refused this question; 8B v2 answered it correctly. *Verified* from the chunk text.
- Lesson: a prompt change that lowers false refusals can trade them for wrong answers. Both rates have to be reported together, along with the unanswerable-question results.

### 2.3 Misread flattened table (q017)

The benefits chunk contains a scholarship table collapsed into one run-on line (`...Class IX to XII ₹1,000/- ₹1,500/- Graduation...`), so the boy and girl columns are not separated. The correct answer is Rs. 1,500 (girls, classes IX to XII). The 3B model answered Rs. 500 in all three of its runs, taking the first number in the line; in 3B v1 it also cited a different scheme. The 8B model answered Rs. 1,500. *Verified* from the chunk text.

- Root cause is in the *data* (table structure lost during scraping), and a larger model partly compensates.
- A fix would be to detect table-like text and rebuild it as rows. Not implemented.

### 2.4 Wrong section chosen (q022)

Asked which papers a factory worker in Goa needs for a spectacles grant, 3B v2 described the application steps (print the form, paste a photograph) instead of the documents list. The documents chunk was in the context, and 3B v1 and the 8B answered correctly. *Verified.* No fix beyond using a larger model.

### 2.5 Incomplete or incorrect answers

- **q034 (3B v1 and v2):** reported a 50% subsidy and omitted the 35% option. The chunk says 35% or 50%. *Verified.*
- **q030 (8B v2):** gave the 60% disability threshold and the age (45+) but did not say that only hearing and speech-impaired persons qualify, which is what the question asked first. *Verified.*
- **q038 (8B v2):** asked for the labour registration card a cobbler must submit, the model answered "Caste Certificate with RD number". The documents list contains both items, and the E-Shram card is the one for cobblers. *Hypothesis:* the model did not connect "labour registration card" to "E-Shram". It also cited the eligibility chunk, which does not contain either.

## 3. Citation errors

An answer can be correct and still cite a passage that does not support it. This matters because the point of RAG is that a user can check the source.

- **q013 (3B v2, 8B v2):** correct income limit (Rs. 1,03,000, urban), but the cited chunk is the benefits chunk, which lists marks-based amounts and no income limit. The limit is in the eligibility chunk. 3B v1 cited the right chunk. *Verified.*
- **q035 (3B v1, 3B v2):** the answer says the interest rate is 6% "(excluding subsidy)". That qualifier is not in the cited chunk. The numbers are right, the added phrase is not supported. *Verified.*
- **q045 (3B v2):** correct price (Rs. 5,000), but cited the benefits chunk, which does not mention it. The price is in the overview and application chunks. *Verified.*
- **q003 (8B v2):** answered "Yes" and cited a different Gujarat scheme (6% interest subsidy on study-abroad loans) whose eligibility chunk requires Scheduled Tribe status. That is a similar scheme, not the one in the question. Counted as a judgement call.
- **q011 and q006 (near-duplicate schemes):** q011 cites four sibling schemes of one Dadra and Nagar Haveli investment-promotion programme, all of which contain the same eligibility sentence (citation precision 0.25). Not wrong, but noisy. q006 (8B) cites a second Gujarat stipend scheme.

Because "cites a gold chunk" counts only the labelled gold chunks, the reported figure is a lower bound: some cited chunks are valid alternatives.

## 4. Output-format failures (8B model)

- **q047, q049, q050:** the correct behaviour is to refuse. The 8B model refused in words ("the passages do not mention...") but did not output the exact `NOT_FOUND` token, so a strict check counts them as answers. Reported both ways: 4/7 strict, 7/7 judged by hand.
- **q050:** the refusal cited two unrelated chunks (a Punjab surgery scheme and the Goa Mediclaim scheme), which makes a negative claim look supported by sources.
- **q023, q039:** stray text (`[1]`, and a note that another chunk "is not relevant").
- A fix would be a stricter output format (for example JSON with an `answerable` field) or a post-processing step. Not implemented. A version of the post-processing that truncates replies starting with `NOT_FOUND` exists in `src/rag.py`, but it does not cover replies like "No. ... [NOT_FOUND]".

## 5. Evaluation-set errors found during analysis

The test set was checked against the corpus before any model ran, but several problems only appeared afterwards:

| Question | Problem | Resolution |
|---|---|---|
| q045 | Written as unanswerable; the price was in two other chunks of the scheme | Rewritten as answerable with both chunks as gold |
| q031 | Overview chunk also answers the question | Second gold chunk added |
| q050 | Original topic (IVF) was possibly covered by a Parsi population scheme | Replaced with a topic confirmed absent |
| q044 | Question did not name the scheme; sibling pilot-training schemes exist | Verified that no sibling chunk gives an income limit; kept |
| q021, q026, q027 | A second chunk also answered the question | Gold labels widened, justified by chunk text |

Widening labels after seeing model output can only raise scores, so every change was made from the chunk text, not from whether a model passed. This is disclosed in the README.

## 6. Data and chunking issues

- **Mid-word overlap (verified):** when a long section is split, the overlap is cut by character count. Continuation chunks (`::1`, `::2`) therefore begin with fragments such as `Eligibility: ognized institution...`. Most gold chunks are the first piece (`::0`), so the measured impact is small, but it is untested. A fix is to overlap by whole lines and re-embed.
- **Source typos:** the description of *Chief Minister's Girl Child Protection Scheme-II* calls itself "Scheme-I".
- **Inconsistent metadata:** one scheme's "How to apply" is tagged `[Online]` but describes visiting an office for a paper form.
- **Vague text:** some eligibility fields say only that criteria "may vary", so nothing can be answered from them. These are useful as unanswerable-question material (q009).
- **Sparse structured fields:** age and income eligibility columns are 78% to 83% empty, so the corpus is searched through free text only.
- **Abstention by similarity score:** the mean top-1 similarity was 0.828 for answerable and 0.765 for unanswerable questions. Only the means were compared, and the overlap between the distributions was not examined, so a similarity threshold was not pursued.

## 7. What would be done next

In rough order of expected value:

1. Rebuild chunks with whole-line overlap and re-run all metrics, as a before-and-after experiment.
2. Parse flattened tables back into row-wise text.
3. Return answers as structured output (answer, cited ids, answerable flag) to remove format failures and citation noise.
4. Penalize unsupported citations in evaluation, for example with an LLM judge calibrated against hand grades.
5. Enlarge the test set (the current 50 questions give about a 2-point swing per question) and add questions in Hindi.
6. Try weighted fusion for hybrid retrieval.

## 8. Limitations of this analysis

- 50 questions and a single annotator; no inter-annotator agreement.
- Prompt v2, the model comparison and the label fixes were decided after seeing v1 results.
- Causes marked *hypothesis* were not tested with a controlled experiment.