# Embedding models: comparison of options

For: developers and reviewers choosing or revisiting the embedding model for Looma's semantic search.
Last verified: 2026-12-02, pre-label run only, no scored run yet (branch `test/p5-13-golden-eval`)

## 1. Bottom line
No pick yet. e5-small is the working default (`embedding_profiles.py`), not a decision. Five models are indexed on
corpus v1 (PDFs) and passed a pre-label, chapter-level run: none is clearly worse there, and none rejects off-topic
questions cleanly. The scored comparison waits for the reviewed labels
([2026-12-03-golden-eval-en-baseline](../experiments/2026-12-03-golden-eval-en-baseline.md), section 5).

## 2. Scorecard
Gates (fixed before running, proposed in the experiment record): license allows redistribution · runs on onnxruntime
without torch, arm64 wheel · Devanagari unknown-token rate below 1% · RSS at most 1 GiB (dev laptop) · 0 chunks over
the token limit. No weighted total in this round.

| Option | Gates | nDCG@10 EN (n) | vs e5-small, 95% interval | Top1 right, chapter level (n=30)† | Off-topic AUC (30 × 8)† | p95 ms* | Disk MB | License | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Baseline 0 (title search) | n/a | not run | not run | not scored | n/a | 44.6 | n/a | CC BY-NC-SA 4.0 | reference |
| e5-small `614241f6` | not checked | not run | reference | 27 | 0.908 | 31.6 | 470 | MIT | |
| mpnet `e8c3b32e` | fails runtime (torch) and Devanagari as configured | not run | not run | 26 at its 0.40 cutoff | 0.971 | 95.6 | 438 | Apache-2.0 | reference only |
| multilingual-e5-base `d1287505` | not checked | not run | not run | 27 | 0.896 | 46.1 | 1,110 | MIT (tag) | |
| paraphrase-multilingual-MiniLM-L12-v2 `e8f8c211` | not checked | not run | not run | 28 (100-token chunks) | 0.983 | 54.4 | 470 | Apache-2.0 (tag) | |
| bge-m3 `5617a9f6` | not checked; H4 at risk (2.27 GB fp32) | not run | not run | 27 | 0.971 | 119.6 | 2,268 | MIT (tag) | |
| embeddinggemma-300m | not tested | not run | not run | | | | | Gemma terms | not tested: gated download |

\* not Box numbers: dev laptop under WSL2, x86_64; PDFs only, n=38 searches.
† pre-label run, 2026-12-02: chapter match against `expect_ch`, not reviewed labels, so not a gate. The models differ
by at most 2 of 30; AUC uses each question's best score.

## 3. Options
### Baseline 0: Looma's title search
- **What:** `looma-database-utilities.php:1022-1121` (Looma-II), ported in `appai/common/regex_baseline.py`.
- **How:** same questions, read-only on the local looma-db, results in Looma's order (by title).
- **Why:** not scored yet. Seen read-only on 2026-12-02: 4 of 38 English golden questions return anything; it never
  returns a textbook chapter.

### e5-small
- **What:** `intfloat/multilingual-e5-small` at `614241f6`, fp32 ONNX, onnxruntime 1.31.1, 384 dimensions, 512 tokens.
- **How:** pre-label run on corpus v1, PDFs: top1 right 27/30, off-topic rejected 4/8 at 0.84, AUC 0.908. Earlier page-level pilot (48 AI-labelled questions, 3 items): hit@3 48/48,
  [2026-11-30-embedding-pilot](../experiments/2026-11-30-embedding-pilot.md).
- **Why:** not decided.

### mpnet
- **What:** `sentence-transformers/all-mpnet-base-v2` at `e8c3b32e`, 768 dimensions, 384 tokens, English only.
- **How:** pre-label run: top1 right 26/30 at 0.40 (4 shown nothing), off-topic rejected 7/8, AUC 0.971. Pilot: hit@3 46/48 on its own chunks ([2026-11-30-embedding-pilot](../experiments/2026-11-30-embedding-pilot.md)).
- **Why:** kept as the prototype's reference; as configured it needs torch and has no Nepali training.

### multilingual-e5-base
- **What:** `intfloat/multilingual-e5-base` at `d1287505`, fp32 ONNX, 768 dimensions, 512 tokens, mean pooling.
- **How:** chunks 200/50, 1,101 points; pre-label run: top1 right 27/30, AUC 0.896 (no cutoff yet).
- **Why:** not decided; no better than e5-small at chapter level in this run, at 2.4× the disk.

### paraphrase-multilingual-MiniLM-L12-v2
- **What:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` at `e8f8c211`, fp32 ONNX, 384 dimensions,
  128 tokens, mean pooling.
- **How:** chunks 100/25 (its 128-token training length), 2,225 points; pre-label run: top1 right 28/30, AUC 0.983.
- **Why:** not decided; best separation in this run, but on smaller chunks than the others, so not a like-for-like
  comparison.

### bge-m3
- **What:** `BAAI/bge-m3` at `5617a9f6`, fp32 ONNX, 1024 dimensions, CLS pooling (checked equal to the model's own
  `sentence_embedding` output), dense vectors only.
- **How:** chunks 200/50, 1,094 points; pre-label run: top1 right 27/30, AUC 0.971; slowest search (p95 119.6 ms).
- **Why:** not decided; 2.27 GB of weights puts the 1 GiB memory gate (H4) at risk on a 4 GB Box.

### embeddinggemma-300m
- **What:** `google/embeddinggemma-300m`.
- **How / Why:** not tested: the download is gated behind a Hugging Face login.

## 4. Open questions
- Labels: two reviewers (Ganesh, Ashok); kappa not measured yet.
- With 30 answerable English questions only large differences can be shown; more questions or chapters would narrow
  the intervals.
- Real Box numbers need an Odroid C4 or same-spec board (question for Skip).
- Nepali, page-level ranking and filters are not covered by this round.
- Videos are left out of this round for every model (scope decision 2026-12-02). Since 2026-12-03 the new models
  also have video collections, rebuilt from Ashok's video index for the Search page's manual comparison
  ([2026-12-03-golden-eval-en-baseline](../experiments/2026-12-03-golden-eval-en-baseline.md), Setup); they are not
  scored.
- Each model has its own chunk set (`chunk_embeddings.py:70-83`); MiniLM-L12's are half the size.

## 5. Links
| Experiment | Date | Commit | Raw outputs (sha256) |
|---|---|---|---|
| [2026-11-30-embedding-pilot](../experiments/2026-11-30-embedding-pilot.md) | 2026-11-30 | see record | see record |
| [2026-12-03-golden-eval-en-baseline](../experiments/2026-12-03-golden-eval-en-baseline.md) | 2026-12-02 (pre-label run) | `013b41a6` + uncommitted | run folder `checksums.sha256` `d164f113…` |

ADR: none yet
