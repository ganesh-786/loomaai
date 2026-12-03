# Experiment: on the English heredity golden set, how do the embedding models rank resources compared with Looma's current search?

For developers and reviewers choosing Looma's embedding model. Covers English only; Nepali is a later round.

Last verified: 2026-12-02 at `013b41a6` + uncommitted changes (pre-label run only: section 5.1. Sections 1-4 were
written before any run; the gates are proposed and must be confirmed before the scored run)

| | |
|---|---|
| Date | record written 2026-12-02; pre-label run 2026-12-02; scored run waits for labels |
| Status | in progress: no scored result, no verdict |
| Owner | Ganesh |
| Informs | no decision yet; `docs/comparisons/embedding-models.md` |
| Code | `test/p5-13-golden-eval`, stacked on `feature/golden-eval` (`013b41a6`); commit recorded in `run.json` at run time |

- **What:** Looma's title search (Baseline 0), `multilingual-e5-small`, `all-mpnet-base-v2`, `multilingual-e5-base`,
  `paraphrase-multilingual-MiniLM-L12-v2` and `bge-m3`. `embeddinggemma-300m` is not tested: its files are gated
  behind a Hugging Face login.
- **How:** 38 English golden questions (30 answerable, 8 off-topic) on corpus v1, PDFs only (Grade 10 Science, 21
  items), labels by two reviewers, nDCG@10 with paired bootstrap intervals; dev laptop, not Box numbers
- **Why:** no verdict yet. The pre-label run (5.1) finds no clean separation of real and off-topic questions for any
  model, and 3 student questions that every model gets wrong at chapter level.

## 1. Question and hypothesis
Which embedding model ranks the right Looma resources highest for English questions about heredity, including
questions in a student's own words, and is the gain over today's title search real at this sample size?

We expect every model to beat Baseline 0 clearly, because today's search returns nothing for 30 of the 38 English
questions (read-only check on 2026-12-02, below). We make no prediction about which model wins. With 30 answerable
questions we expect most gaps between models to be reported as "no difference shown".

What was seen before this record (read-only, not scored, so not a result of this experiment):
- Baseline 0 on the local looma-db: 4 of 38 English questions return anything (K01 1, K02 7, K03 39, K05 13 results),
  none of the textbook or student questions, and "Gene" matches titles such as "General Pershing Zephyr".
- On the old 16-item index (all genetics), e5-small and mpnet put a genetics item first for all 30 answerable
  questions, which shows nothing about quality because every item was on topic. Their top-5 items overlapped 0.68.

## 2. Options under test
| Option | Exact id and version | License | Size on disk | Notes |
|---|---|---|---|---|
| Baseline 0 | Looma-II `looma-database-utilities.php:1022-1121` ported in `appai/common/regex_baseline.py` | CC BY-NC-SA 4.0 (Looma-II `LICENSE.txt`) | n/a | default search form; never returns a textbook chapter |
| e5-small | `intfloat/multilingual-e5-small` at `614241f6`, fp32 ONNX, onnxruntime 1.31.1 | MIT | 470 MB (`model.fp32.onnx`, 470,268,510 bytes) | incumbent; `query: ` / `passage: ` prefixes |
| mpnet | `sentence-transformers/all-mpnet-base-v2` at `e8c3b32e`, sentence-transformers 3.3.1, torch 2.14.1 CPU | Apache-2.0 | 438 MB (`model.safetensors`, 437,971,872 bytes) | English only; prototype baseline |
| e5-base | `intfloat/multilingual-e5-base` at `d1287505`, fp32 ONNX (`onnx/model.onnx`), onnxruntime 1.31.1 | MIT (Hub tag) | 1,110 MB (1,110,059,084 bytes) | `query: ` / `passage: ` prefixes; mean pooling |
| MiniLM-L12 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` at `e8f8c211`, fp32 ONNX, onnxruntime 1.31.1 | Apache-2.0 (Hub tag) | 470 MB (470,301,610 bytes) | trained on 128 tokens (`sentence_bert_config.json` `max_seq_length`); mean pooling |
| bge-m3 | `BAAI/bge-m3` at `5617a9f6`, fp32 ONNX (`onnx/model.onnx` + `model.onnx_data`), onnxruntime 1.31.1 | MIT (Hub tag) | 2,268 MB (2,267,545,531 bytes) | CLS pooling (`1_Pooling/config.json`); dense vectors only; Box RAM risk |
| embeddinggemma | `google/embeddinggemma-300m` | Gemma terms | not tested | gated download (needs the user's Hugging Face login) |

File sha256 of every model are pinned in `appai/common/embedding_profiles.py` and were checked against the Hub's LFS
hashes at download (2026-12-02). Licenses are the Hub repo tags; H1 still needs each model card read in full.

## 3. Setup
- Hardware: dev laptop under WSL2, x86_64, 12 threads, 6.6 GiB RAM. Not Box numbers.
- Software: `loomaai:latest` (`/app/.venv`, Python 3.12.16), onnxruntime 1.31.1 added through `PYTHONPATH`,
  qdrant-client 1.12.1, Qdrant `qdrant/qdrant:v1.12.6-unprivileged`, pymongo 4.10.1. Image digest in `run.json`.
- Questions: `eval/golden/heredity-10S04-en-v1.csv`, sha256 `4f51655962b5c339726ed345a6c483d1b13f6bc95a03a7f0dc7f0631ec93a713`,
  made from `docs/golden-sets.md` (sha256 `db8f3f8b…`). That file's header says 57 questions per language and 10
  off-topic; it holds 38 and 8.
- Labels: written separately by Ganesh and Ashok, then reconciled and frozen; sha256 recorded here before the run.
  Every item of corpus v1 is judged for every question (34 items × 38 questions), plus every item Baseline 0 returns.
  Off-topic questions N02, N03, N04 and N07 are expected to be `out_of_pilot_scope` (answered elsewhere in Looma);
  N08 (keyboard) may be answered by 10S13 Information and Communication Technology: the reviewers decide.
- Corpus v1 (built 2026-12-02): `data/ingest/catalog-all-en` (21 items: chapters 10S01-10S19 and two PhET guides,
  467 pages, PDF text layer, unreviewed) and the 13 heredity videos (Ashok's snapshots, sha256 checked). It is held
  in a separate Qdrant, `looma-qdrant-eval` (same image, `127.0.0.1:46334`, storage `data/qdrant-eval`), because the
  collection name is fixed per kind and model (`chunk_index.py:46-48`) and indexing into `looma-qdrant` would replace
  the pilot collections. Run ids and sha256 of every input: `data/qdrant-eval.MANIFEST.json`.

  | Collection | Points | Chunk run | Tokens per chunk (max / median) |
  |---|---|---|---|
  | `chunks-pdf-e5-small-614241f6` | 1,104 | `2026-12-02_chunks_g10-science-en-v1_text-layer_e5-small_langchain-v2` | 199 / 179 (limit 512) |
  | `chunks-pdf-mpnet-e8c3b32e` | 1,002 | `2026-12-02_chunks_g10-science-en-v1_text-layer_mpnet_langchain-v2` | 200 / 180 (limit 384) |
  | `chunks-video-e5-small-614241f6` | 235 | Ashok's, restored from snapshot | |
  | `chunks-video-mpnet-e8c3b32e` | 216 | Ashok's, restored from snapshot | |
  | `chunks-pdf-e5-base-d1287505` | 1,101 | `2026-12-02_chunks_g10-science-en-v1_text-layer_e5-base_langchain-v2` | 200 / 180 (limit 512) |
  | `chunks-pdf-bge-m3-5617a9f6` | 1,094 | `2026-12-02_chunks_g10-science-en-v1_text-layer_bge-m3_langchain-v2` | 200 / 180 (limit 8,192) |
  | `chunks-pdf-minilm-l12-e8f8c211` | 2,225 | `2026-12-02_chunks_g10-science-en-v1_text-layer_minilm-l12_langchain-v2` | 100 / 85 (limit 128) |

  0 chunks rejected; every chunk is within its model's limit (B2). Embedding time on this laptop (not Box numbers):
  e5-small 48 s for 1,104 chunks, mpnet 209 s for 1,002, e5-base 155 s for 1,101, MiniLM-L12 49 s for 2,225 (all 4
  threads); bge-m3 436 s for 1,094 with **8** threads, so its time is not comparable with the others.
- **Scope decision (user, 2026-12-02): PDFs only for every model.** The video input is not on this machine (the two
  video collections are Ashok's snapshots), so the three new models have no video collections. Every run of this
  round uses `--kinds pdf`; the video collections stay in the store but are not searched.
- **Update 2026-12-03: video collections for the three candidates now exist** in `looma-qdrant-eval`
  (`chunks-video-e5-base-d1287505` 234, `chunks-video-minilm-l12-e8f8c211` 478, `chunks-video-bge-m3-5617a9f6` 230
  points). They were made for the Search page's manual comparison from a rebuilt copy of Ashok's video input, proven
  by re-chunking (235/235 e5-small and 216/216 mpnet payloads identical; `docs/search-ui.md`, "Candidate videos").
  **This round's scored run stays PDFs only** (`--kinds pdf`), as decided above. Adding videos to it would be a new
  decision.
- **MiniLM-L12 handicap (user decision, 2026-12-02):** chunks of target 100, overlap 25, because the model was trained
  on 128 tokens. It searches twice as many, shorter chunks as the others; a difference may come from that.
- Checks of the new code before the run: re-embedding e5-small's 1,104 chunks after the pooling change gave a
  byte-identical `vectors.npy` (sha256 `d0154574…`); bge-m3's CLS vectors match the model's own `sentence_embedding`
  output (lowest cosine 1.0 over 12 chunks spread across the run); test suite 369 passed, 0 failed, 36 skipped.
- **Known limitation: each model has its own chunk set.** The plan was one chunk set for all models, but the embed
  step accepts only chunks made for the same model (`chunk_embeddings.py:70-83` checks the model name and recounts
  tokens with that model's tokenizer). Each model is chunked with the same settings (target 200, overlap 50), so a
  difference between models can come partly from different chunk edges. Removing this needs a code change, not made.
- Labelling pack: `data/labels/heredity-10S04-en-v1/` (sheets for both reviewers, 1,312 rows each: 38 questions × 34
  items, plus 20 items only Baseline 0 returns in its top 10; no model scores shown).
- Dev questions (for any tuning, such as the cutoff): the 48 page-labelled pilot questions (`queries.jsonl`,
  sha256 `e28a3d23…`). The golden set is run once per frozen configuration.
- To reproduce the pre-label run (5.1), inside `loomaai:latest` on the `loomanet` network:
```bash
python -m appai.cli.eval_golden eval/golden/heredity-10S04-en-v1.csv --models-dir <models folder> --out <results> \
  --models e5-small mpnet e5-base minilm-l12 bge-m3 --kinds pdf --url http://looma-qdrant-eval:6333 \
  --regex-baseline --mongo-uri mongodb://looma-db:27017
```
  The scored run adds `--labels <labels.jsonl> --labels-sha256 <frozen hash> --reference e5-small`.

## 4. Metrics and gate (fixed before running; PROPOSED, to be confirmed)
Hard gates for a model, checked before ranking (a model that fails gets "rejected: <gate>" and no rank):
| Gate | Pass when |
|---|---|
| H1 license | allows redistribution on Looma Boxes |
| H2 runtime | runs on onnxruntime without torch, with an arm64 wheel available |
| H3 Devanagari | tokenizer unknown-token rate below 1% on the 38 Nepali golden questions |
| H4 memory | process RSS at most 1 GiB with the model loaded and one query embedded (dev laptop) |
| B2 chunks | 0 chunks over the model's token limit, prefix included |

mpnet fails H2 and H3 as configured; it is scored as a reference, not as a candidate.

Measurement gates:
| Gate | Test | Pass when |
|---|---|---|
| L1 | reviewer agreement on item grades | Cohen's kappa at least 0.6, or disagreements reconciled and logged |
| L2 | labels complete | every question has an answer row; `load_labels` accepts the file with the frozen hash |
| Q1 | each candidate against Baseline 0, nDCG@10, 30 answerable questions | 95% interval of the mean difference above 0 |
| Q2 | each candidate against e5-small, nDCG@10 | reported as higher, lower or "no difference shown" from the interval; no winner is named on a "no difference" |

Reported, not gated: Recall@5, Recall@10, MRR@10, Success@1 per question type (keyword, textbook, student; n=10
each), unjudged results, the ten worst questions per system, off-topic rejection at each model's own cutoff (n=8: too
few to gate), search p50/p95 (not Box numbers), model disk size.

No weighted total is used in this round.

Not covered: Nepali, page-level ranking, grade and subject filters, Box hardware, ARM, approximate search.

## 5. Results
### 5.1 Pre-label run (2026-12-02): chapter level only, not the gated result
No reviewed labels exist yet, so this run judges only whether a result comes from the expected chapter (`expect_ch`
10S04), not whether it answers the question. Gates Q1 and Q2 are **not** evaluated. 38 English questions (30
answerable: keyword, textbook, student, n=10 each; 8 off-topic), PDFs only, top 10.

At each model's cutoff (e5-small 0.84, mpnet 0.40; the three candidates have none, so they show every result):

| Model | found | top1 right | top1 wrong | top3 right | off-topic rejected |
|---|---|---|---|---|---|
| e5-small | 29/30 | 27/30 | 2/30 | 28/30 | 4/8 |
| mpnet | 26/30 | 26/30 | 0/30 | 26/30 | 7/8 |
| e5-base | 30/30 | 27/30 | 3/30 | 30/30 | 0/8 (no cutoff) |
| MiniLM-L12 | 30/30 | 28/30 | 2/30 | 30/30 | 0/8 (no cutoff) |
| bge-m3 | 30/30 | 27/30 | 3/30 | 30/30 | 0/8 (no cutoff) |

Keyword and textbook questions: every model puts 10S04 first for 10 of 10, except mpnet, which shows nothing above
0.40 for 1 keyword question. All misses are student questions (n=10).

Separation of real and off-topic questions, by each question's best score (no cutoff involved). AUC is the chance
that a random answerable question scores above a random off-topic one; it does not depend on a model's score scale.

| Model | AUC (30 × 8) | off-topic above the lowest answerable | lowest answerable | highest off-topic |
|---|---|---|---|---|
| e5-small | 0.908 | 5/8 | 0.828 | 0.861 |
| mpnet | 0.971 | 1/8 | 0.337 | 0.433 |
| e5-base | 0.896 | 5/8 | 0.801 | 0.842 |
| MiniLM-L12 | 0.983 | 1/8 | 0.457 | 0.539 |
| bge-m3 | 0.971 | 5/8 | 0.472 | 0.545 |

Questions whose first result is from another chapter (before any cutoff):

| Question | e5-small | mpnet | e5-base | MiniLM-L12 | bge-m3 |
|---|---|---|---|---|---|
| S03 "Why do some children have their father's eyes?" | Wave | Wave | Wave | Wave | Wave |
| S05 "Why are brothers and sisters not exactly alike?" | Scientific Learning | 10S04 | Classification of Living Beings | 10S04 | Classification of Living Beings |
| S07 "...curly hair while others have straight hair?" | 10S04 | 10S04 | Wave | Classification of Living Beings | Classification of Living Beings |

Search time per query, PDFs only (this laptop: not Box numbers), p50 / p95 ms: Baseline 0 36.8 / 44.6, e5-small
23.7 / 31.6, mpnet 63.3 / 95.6, e5-base 34.4 / 46.1, MiniLM-L12 33.2 / 54.4, bge-m3 74.1 / 119.6 (n=38 each).

### 5.2 Scored run
Not run: waits for the labels of both reviewers (gates L1, L2).

## 6. Analysis
Pre-label run only:
- On this corpus, chapter-level ranking is close to saturated for keyword and textbook questions. The models differ
  only on the 10 student questions, where 1 or 2 questions separate them. That is too few to rank them; the labelled
  nDCG@10 with intervals is needed.
- No model separates every off-topic question from every answerable one, so a single cutoff will either hide real
  answers or show results for nonsense. The candidates' cutoffs would have to be chosen on the dev questions; the
  "best" values in the run's summary are chosen on these same questions and are optimistic (n=8 off-topic).
- S03 goes to the Wave chapter for every model (which pages was not checked; unverified guess: the eye and light
  pages). Every model tested gets it wrong, so it is not one model's weakness.
- MiniLM-L12's numbers come from smaller chunks (see Setup), and bge-m3's 2.27 GB model makes H4 (RSS at most 1 GiB)
  likely to fail; H1-H4 are not measured yet.

## 7. Conclusion
No verdict. The pre-label run shows no model is clearly worse at chapter level, and none rejects off-topic questions
cleanly. The choice waits for the labelled run and the hard gates.

## 8. Artifacts
| What | Where | sha256 |
|---|---|---|
| Pre-label run folder | session scratchpad `eval-runs/2026-12-02_163832_heredity-10S04-en-v1/` (not in Git) | `checksums.sha256`: `d164f113f3acf259f1573e205915d969be28703cd054abc5d80b4dfcfe8ce399` |
| `summary.md` | same folder | `e2042368850973f9…` |
| `per_question.csv` | same folder | `799009eb9a3cb9fa…` |
| Corpus, chunk and vector runs | `data/qdrant-eval.MANIFEST.json` (gitignored) | per file in the manifest |
