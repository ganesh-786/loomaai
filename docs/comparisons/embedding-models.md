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

### int8 candidates on videos, English and Nepali (2026-12-07, pre-label)
Picked on paper against the Box gates (offline, at most 2 GB RAM, open license, arm64, multilingual preferred), then
run: 13 heredity videos, `heredity_10S04.csv` (38 English + 38 Nepali questions), `--kinds video`, Ashok's laptop
(WSL2, x86_64; not Box numbers). Run folder `eval-results/2026-12-07_074054_heredity_10S04`.

| Model | File (int8) | Dims | int8 vs fp32 cosine‡ | Peak RSS§ | Same top video, en and ne version (n=30) | Clean en/off-topic gap | ne overlap | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|
| e5-small (fp32, reference) | 470 MB | 384 | n/a | 1,238 MiB | 8 | no (0.017) | 0.046 | 24 / 50 |
| harrier-270m `d59c919d` | 344 MB | 640 | 0.96-1.00 | 541 MiB | 16 | yes | 0.026 | 176 / 249 |
| embeddinggemma-2 `daa72c51` | 314 MB | 768 | 1.00 | 535 MiB | 19 | yes | 0.019 | 238 / 369 |
| qwen3-0.6b `c25a394d` | 614 MB | 1024 | **0.53-0.88** | 1,114 MiB | 3 | yes | 0.134 | 104 / 188 |

‡ 6 texts (English and Nepali, query and passage): harrier against the original fp32 model (transformers), EmbeddingGemma
2 against the same export's fp32 ONNX, Qwen3 against the original fp32 model, which reproduces its model card's scores
exactly. The Qwen3 int8 file loses much of the model; even at fp32, Qwen3 scored a Nepali question against its English
answer at 0.27.
§ one process per model: load, one Nepali query, one passage of about 200 tokens (`ru_maxrss`, laptop).

- "top1 right" is not used here: 9 of 13 videos have no chapter, so it mostly counts unlabelled results. Qwen3's 23/30
  Nepali top1 right comes from one chapter-labelled video ("Evolution & Natural Selection") ranked first for 18 of 30
  Nepali questions, not from matching them.
- Embedding the video chunks took 83 s (harrier), 129 s (EmbeddingGemma 2) and 99 s (Qwen3) against about 10 s for
  e5-small (4 threads).
- No PDF collections: the PDF page input (`pages.jsonl`) is not on that machine.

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
