# Experiment: can the EmbeddingGemma 2 Search demo stop answering questions it has nothing for?

For: developers and reviewers of the public Search demo (appai/web_gemma). Covers the minimum score chosen for
EmbeddingGemma 2 int8, the word check added before search, the questions they were tested on and what they still
let through.

Last verified: 2026-12-10 at `fa2f3115` (plus the uncommitted change this record describes)

| | |
|---|---|
| Date | 2026-12-10 |
| Status | done |
| Owner | Ganesh |
| Informs | no decision yet: the demo's setting only; the model choice stays proposed |
| Code | `fa2f3115` on `feat/p5-21-retrieval-eval` |

- **What:** (1) minimum cosine score 0.72 for `embeddinggemma-2-int8` (`onnx-community/embeddinggemma-2-ONNX` @
  `daa72c51`); (2) a word check: a question with no letter in any script runs no search.
- **How:** golden set v2 (160 questions, 40 off-topic) split dev/test as in the six-checks run (seed 0), plus a new
  junk set of 40 questions (`eval/golden/junk-v1.csv`), all on corpus v2 in the local evaluation Qdrant.
- **Why:** the word check stops 12/12 letter-free questions; 0.72 hides most long off-topic questions (test half:
  2/10 still shown per language) but **not short chit-chat** (still shown: EN 9/12, NE 15/16). A partial fix.

## 1. Question and hypothesis
The demo shows ten results for every question, including "2+2", because EmbeddingGemma 2 had no minimum score
(`min_score=None` in `appai/common/embedding_profiles.py`, so the page offered it as a "candidate" starting at 0.00).

Expected, from scores already measured (`per_question.csv` of run `2026-12-10_024920_golden-v2`):
- A minimum score alone **cannot** hide every off-topic question without hiding real answers. The best off-topic
  scores (EN "Why do mountains wear shoes?" 0.778, NE "सात अङ्कको रङ कस्तो हुन्छ?" 0.777) are above the median real
  answer (EN 0.774, NE 0.783).
- Questions with no letters ("2+2", "123", "???") carry no meaning for an embedding model, so they need a separate rule,
  not a score.

## 2. Options under test
| Option | Exact id | Notes |
|---|---|---|
| Minimum score 0.70 / **0.72** / 0.74 | `embeddinggemma-2-int8`, profile in `appai/common/embedding_profiles.py` | 0.72 chosen by the user, 2026-12-10 |
| Word check | `appai/pages/02_Search.py` | runs before the model; no search when the question has no letter (`str.isalpha` on any character) |

## 3. Setup
- Hardware: dev machine, WSL2, 6.6 GiB RAM. No timing is reported here.
- Data: `eval/golden/golden-v2.csv` sha256 `a5f4b309…`, 160 questions (80 EN, 80 NE; 20 off-topic each);
  `eval/golden/junk-v1.csv` sha256 `5b234a75…` (before review), 40 questions (20 EN, 20 NE), all labelled "no
  relevant source": 12 have no letters, 28 have words (greetings, keyboard mash, single words, "what is 2+2").
  Labels await review (columns `review`, `reviewer`).
- Index: corpus v2, collections `chunks-{pdf,video}-embeddinggemma-2-int8-daa72c51` (3,005 + 273 points), the same
  vectors published to the demo's Qdrant Cloud collections.
- Golden scores: re-used from `per_question.csv` of run `2026-12-10_024920_golden-v2` (sha256 `228fe644…`); no new
  golden run.

## 4. Metrics and gate (fixed before running the junk set)
"Shown nothing" means the page lists no result: the word check stopped the question, or no result reached the minimum
score.

| # | Check | Pass |
|---|---|---|
| W1 | letter-free junk questions shown nothing | 12/12 |
| W2 | golden questions stopped by the word check | 0/160 |
| S1 | real golden questions shown nothing at 0.72, test half, per language | ≤ 10% each (≤ 3/30) |
| S2 | off-topic golden questions still shown at 0.72, test half, per language | reported, no target |
| S3 | junk questions with words still shown at 0.72, per language | reported, no target |

S2 and S3 have no target on purpose: section 1 already shows a score can't hide all of them, and a target would only
invite tuning to these few questions.

Threat to validity, stated before running: the dev and test numbers for 0.70/0.72/0.74 were both seen when 0.72 was
proposed. So S1 and S2 are not a clean held-out test. The junk set (S3) is the only data not seen before the
choice.

## 5. Results
Run 2026-12-10, image `loomaai:latest` (`sha256:c35508e2e64a`, onnxruntime 1.31.1, streamlit 1.41.1), evaluation
Qdrant `qdrant/qdrant:v1.12.6-unprivileged`, offline, read-only.

| # | Check | Result | Verdict |
|---|---|---|---|
| W1 | letter-free junk questions shown nothing | 12/12 (unit test with 10 such strings + live page with "2+2", "२+२") | **pass** |
| W2 | golden questions stopped by the word check | 0/160 (unit test over the whole file) | **pass** |
| S1 | real golden questions shown nothing at 0.72, test half | EN 3/30 (10%), NE 0/30 | **pass** (EN at the limit) |
| S2 | off-topic golden questions still shown at 0.72, test half | EN 2/10, NE 2/10 (whole set: EN 5/20, NE 4/20) | reported |
| S3 | junk questions with words still shown at 0.72 | **EN 9/12, NE 15/16** | reported |

Top scores of the junk questions (run `2026-12-10_065259_junk-v1`): letter-free strings 0.737-0.816 ("5*3" 0.805,
"२×३" 0.816); questions with words: EN median 0.735 (max 0.755), NE median 0.744 (max 0.774). The median real answer
is EN 0.774 and NE 0.783, the lowest EN 0.661 and NE 0.716. Only "hello", "thank you", "how are you" and "शुभ रात्री"
fall below 0.72.

Before, with the box at 0.00, every question showed a full page of results (Max results 10): every top score above
is far over 0, and the index holds 75 items. Inferred from the scores, not re-run on the old page.

Live page, the demo's own entry (`appai/web_gemma/streamlit_app.py`) against the evaluation Qdrant:

| Question | Before | After |
|---|---|---|
| 2+2 · २+२ | 10 results | "Type your question in words" |
| How do planets cook rice? · hello | 10 results | "No confident match" |
| Why do mountains wear shoes? | 10 results | 1 result (Everest video) |
| के छ? | 10 results | **10 results** |
| What is heredity? | 10 results | 5 results, Heredity first |
| वंशाणुगतता भनेको के हो? | 10 results | 2 results, Heredity first |

### Side check: near-empty chunks
Nearly every junk question's first result was a PDF chunk with no words: "3-23", "3-19", ... (page footers of
"Planning A Training Program"), 13 of 3,005 PDF chunks have fewer than 20 letters, none of the 273 video chunks.
Searching again without those 13 chunks (read-only filter, `hub_check.py`) leaves every real-answer score unchanged
and lowers the junk still shown at 0.72 from EN 9/12 to 5/12 and NE 15/16 to 12/16. Short Nepali chit-chat
still scores like a real question without them.

## 6. Analysis
- The word check does what it claims, for every input of that kind, because it doesn't depend on a score.
- The cutoff is a partial filter. It hides most long off-topic questions ("How do planets cook rice?") but not short
  chit-chat, and Nepali least of all. The cause is the model's scores, not the setting: no value hides the junk
  without hiding real answers (at 0.74, 12/60 EN real questions show nothing, and NE junk shown is still 10/16).
- It also cuts real results: "What is heredity?" shows 5 results instead of 10. Every result hidden scored under
  0.72; whether some were useful isn't measured here.
- Threats to validity: 10 off-topic questions per language and half; the cutoff was proposed after both halves were
  seen (section 4); junk labels not reviewed yet; dev machine only.

## 7. Conclusion
The demo now answers nothing for letter-free questions and for most long off-topic questions. It still answers short
chit-chat, most of all in Nepali. Saying "it gives no answer for irrelevant questions" would be wrong. Follow-ups,
not done here: drop chunks with almost no letters at index time (needs a re-index and a republish), then a measured
method that doesn't rely on the raw score (score normalization or a reranker, within Box memory).

## 8. Artifacts
All under `data/eval-runs/2026-12-10_gemma-min-score/` (not in Git: `data/` is ignored).

| Artifact | Location | sha256 |
|---|---|---|
| Junk-set run at 0.72 | `2026-12-10_065259_junk-v1/` (`per_question.csv`, `checksums.sha256`) | `d7e31118…` (per_question.csv) |
| Near-empty chunk check | `near-empty-chunk-check.csv`, script `hub_check.py` | `8b5969e6…`, `c6a3fa6c…` |
| Live page check | `e2e_gemma.py` | n/a |
| Golden scores re-used | `data/eval-runs/2026-12-10_retrieval-4-metrics/raw-reviewed/2026-12-10_024920_golden-v2/per_question.csv` | `228fe644…` |

To reproduce the junk run (start the evaluation Qdrant with `docker start looma-qdrant-eval` first):
```bash
docker run --rm --network loomanet --memory 3g --memory-swap 3g -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "$PWD":/work:ro -v "$HOME/models":/models:ro -v "$PWD/data/eval-runs/2026-12-10_gemma-min-score":/out -w /work \
  --entrypoint /app/.venv/bin/python loomaai:latest -m appai.cli.eval_golden eval/golden/junk-v1.csv \
  --models embeddinggemma-2-int8 --models-dir /models --url http://looma-qdrant-eval:6333 --out /out \
  --cutoff embeddinggemma-2-int8=0.72
```
