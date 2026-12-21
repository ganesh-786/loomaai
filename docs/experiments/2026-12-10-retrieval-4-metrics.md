# Experiment: Which embedding model ranks Looma's resources best on Hit, Precision, MRR and nDCG within Box limits, and how much does contextual retrieval add?

For: developers and reviewers choosing Looma's search embedding model. Covers eight models on corpus v2 (Grade 10
Heredity 10S04 in English and Nepali, Grade 5 Social Studies 5SS07.03 in Nepali, unrelated distractors), scored on
four ranking metrics only, with and without contextual retrieval.
Last verified: 2026-12-10 at `36856ad6` (sections 1-4 written before any run; results follow in section 5).

| | |
|---|---|
| Date | 2026-12-10 |
| Status | planned |
| Owner | Ganesh (TEJ) |
| Informs | no decision yet (a production choice needs an ADR) |
| Code | `36856ad6` + this change on `feat/p5-21-retrieval-eval` |

- **What:** 8 embedding models (section 2) × 2 chunk texts: raw chunks, and chunks with a metadata header (CR-meta).
  LLM-written context (CR-LLM) for the 2 best models is planned, and waits for Claude API access.
- **How:** golden-v2 (120 answerable questions, 60 English and 60 Nepali), item-level labels reviewed by a person,
  local eval Qdrant, dev laptop. Latency is measured in a container capped like the Box. ARM64 is checked under QEMU.
- **Why:** filled in after the run.

## 1. Question and hypothesis
Which model puts the right Looma resources (textbook chapters, videos, PDF guides) at the top of the results, in
English and Nepali, while fitting the Box? Does adding context to each chunk before it is embedded improve that?

This record narrows the 2026-12-09 six-checks record ([2026-12-09-six-checks-corpus-v2.md](2026-12-09-six-checks-corpus-v2.md))
to ranking quality. No-answer handling, query-variation robustness and consistency are **not** part of this verdict.
They move to "Optimization (later)" (section 4.5), and their code (`appai/common/trust_checks.py`) is kept.

Expected, from the 2026-12-09 run on stand-in labels: EmbeddingGemma 2 int8 and harrier int8 rank better than
e5-small in English. In Nepali, the three were not shown to differ. Those labels came from DB chapter tags, and the
English top 5 was 37-41% unjudged, so the expectation is weak. CR-meta is expected to help English questions about
Nepali-only content (5SS07.03), because the header carries the chapter title in both languages.

## 2. Options under test

### 2.1 Models
| Option | Exact id and version | License | Size on disk | Notes |
|---|---|---|---|---|
| e5-small fp32 | `intfloat/multilingual-e5-small` @ `614241f622f5`, `model.fp32.onnx` | MIT | 470 MB | reference. Already "rejected: memory" in search's load order (2026-12-09), kept as the yardstick |
| harrier int8 | `onnx-community/harrier-oss-v1-270m-ONNX` @ `d59c919d0159`, `onnx/model_quantized.onnx` | MIT | 344 MB | |
| EmbeddingGemma 2 int8 | `onnx-community/embeddinggemma-2-ONNX` @ `daa72c51243`, `onnx/model_quantized.onnx` | Apache-2.0 | 314 MB | |
| e5-small int8 | int8 of the e5-small revision above, `int8/model.int8.onnx` (sha256 in its `.sha256` file) | MIT | 118 MB | its vectors change with batch size (cosine down to 0.9961, 2026-11-30). ARM gate failed on 2026-12-03 **without** `QEMU_CPU`, so it is undecided |
| MiniLM-L12 int8 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `int8/model.int8.onnx` | Apache-2.0 | 118 MB | same ARM note as e5-small int8 |
| granite-97m int8 | granite-embedding-97m-multilingual-r2, `onnx/model_quint8_avx2.onnx` | Apache-2.0 | 118 MB | revision not recorded at download: pinned by file sha256, revision **unverified**. The file is an x86 AVX2 quantization, so the ARM gate may fail |
| Horizon int8 | `Horizon-Labs/multilingual-embedding-small` (base `jhu-clsp/mmBERT-small`), `onnx/model_quantized.onnx` + `2_Dense` | Apache-2.0 | 292 MB | revision **unverified**, pinned by `SHA256SUMS`. Needs a Dense head (384 → 1024) after mean pooling |
| potion-128M int8 | `minishlab/potion-multilingual-128M` (model2vec), `model.safetensors` | MIT | 140 MB | revision **unverified**. A static model: token-vector lookup and mean, no transformer |

Rejected earlier by a Box gate and not run: mpnet (ARM, memory, Nepali), e5-base, bge-m3 and Qwen3-0.6B int8 (memory),
and EmbeddingGemma-300m int8 (memory, license). Evidence: [2026-12-04-box-fit-gates.md](2026-12-04-box-fit-gates.md)
and `data/eval-runs/2026-12-08_int8-round/`.

### 2.2 Chunk text (contextual retrieval)
The chunks themselves never change: same boundaries, same 200-token limit, same ids. Only the text given to the
embedding model changes, so a difference comes from the context alone.

| Variant | Text embedded | Where the context comes from |
|---|---|---|
| raw | the chunk | - |
| CR-meta | header + chunk | Looma metadata and the page text. Deterministic, offline, re-runnable |
| CR-LLM (planned) | LLM context + chunk | Claude, one short context per page or video segment, written at build time. Needs API access, not run yet |

CR-meta header, fixed now:
- **Textbook chunk:** `<subject> · Grade <g> · Chapter: <English title> / <Nepali title> · Section: <heading>`.
  Subject and grade come from the chapter id (`10S` = Grade 10 Science, `5SS` = Grade 5 Social Studies). The section
  is the nearest numbered heading at or before the chunk on its pages. When none is found, the `Section` part is left
  out, and the share of chunks with a section is reported per language.
- **Video or other activity:** `<kind>: <title> · Topic: <key1 > key2 > key3 > key4> · Chapter: <title of each linked
  chapter>`. Empty keys are left out.
- At most 60 tokens for each model's tokenizer, cut at a word boundary. It goes on top of the chunk (the chunk fit check
  allows chunk + 60), and never past the model's own limit.
- Both titles go in every header, so an English question can match a Nepali-only chapter.
- Each variant has its own Qdrant storage folder (compose `eval` profile, `QDRANT_EVAL_STORAGE`). Collections never
  mix.

## 3. Setup
- Hardware: dev laptop (WSL2, x86-64). The Box is an Odroid C4 (4× Cortex-A55, 2 GHz, 4 GB RAM): no Box was used.
  All timing is "not Box numbers".
- Software: `loomaai:latest` image (digest recorded in each run's `run.json`), onnxruntime as pinned in
  `requirements.txt`, Qdrant as pinned in `docker-compose.yml`.
- Data: corpus v2 as indexed on 2026-12-09 (ingest run `2026-12-09_pdf-ingest_corpus-v2`, 75 items: 55 textbook
  chapters, each holding its English and Nepali editions, 16 videos and 4 PDF guides). Golden set
  `eval/golden/golden-v2.csv`, 160 questions: 120 answerable (10S04 en 30, ne 30; 5SS07.03 en 30, ne 30) and 40 off-topic.
- Labels: `eval/golden/item-topics-v2.csv`, one row per item with a grade per topic (2 = teaches the chapter's own
  content, 1 = related, 0 = not relevant). The draft is by Claude. A person reviews every row before any score is
  final. Every item has a grade, so no result is unjudged. Labels don't depend on DB chapter tags, because CR-meta
  uses those tags: tag-based labels would grade CR-meta with its own input. An item with no text in the question's
  language (for example an English-only video for a Nepali question) is capped at grade 1. It still counts as
  relevant, but as "related" (the user's decision, 2026-12-10). Bilingual items keep their grade. The labels are
  built by `appai/cli/build_item_labels.py` and frozen by sha256 before scoring.
- To reproduce: the exact commands are added here when the code lands, before the first scored run.

## 4. Metrics and gate (fixed before running)

### 4.1 Box gates (pass/fail; a failing model gets "rejected: <gate>" and no rank)
| Gate | Pass when |
|---|---|
| G1 offline | the search step runs with `--network none` and `HF_HUB_OFFLINE=1` |
| G2 memory | peak VmHWM ≤ 1,024 MiB with search's load order (tokenizer, then session) and the model's corpus-v2 vectors in memory, under a 1 GiB cap with no swap |
| G3 ARM64 | under QEMU as Cortex-A55: top-10 items identical to x86 for 160/160 questions, and query-vector min cosine ≥ 0.999 |
| G4 Nepali | ≤ 1% unknown tokens on the Nepali chunks |
| G5 license | allows redistribution on the Box (MIT, Apache-2.0) |

### 4.2 Ranking metrics (the only four)
Item level: each item is ranked by its best chunk, with videos and PDFs in one list. Relevant = grade 1 or 2.
| Metric | Definition |
|---|---|
| Hit@5 | 1 if any relevant item is in the top 5, else 0 |
| P@5 | relevant items in the top 5 ÷ 5. Shown with its ceiling, the mean of min(relevant items, 5) ÷ 5 |
| MRR@10 | 1 ÷ rank of the first relevant item in the top 10, else 0 |
| nDCG@10 | gain 2^grade − 1 (grade 2 = 3, grade 1 = 1), log2 rank discount, ideal order from every labelled item (`appai/common/rank_metrics.py` `ndcg_at_k`) |

Reported per model × language (n = 60 each) and per chapter × language (n = 30), as the mean with a 95% bootstrap
interval (10,000 resamples, seed 0). The 40 off-topic questions have no relevant item, so they are left out of these four.

### 4.3 Verdict rule (raw chunks)
1. Only models that pass G1-G5 are ranked.
2. The leader has the highest nDCG@10, averaged over English and Nepali with equal weight.
3. **Clear winner** if, against the runner-up, the paired 95% interval of the nDCG@10 difference is above 0 in at
   least one language and not below 0 in the other. Otherwise it is a **tie** among the models not shown to differ,
   and the lowest x86 p95 latency breaks the tie. The verdict says "tie-break".
4. Hit@5, P@5 and MRR@10 are shown next to nDCG@10. They are never averaged into one number.

### 4.4 Contextual retrieval: before and after
For each model and language: CR-meta − raw for each of the four metrics, with a paired 95% bootstrap interval and a
sign test, on the same questions and labels. CR-meta "helps" a model if the nDCG@10 interval is above 0 in at least
one language and not below 0 in the other. "Hurts" is the reverse. Anything else is "no difference shown". The winner
of 4.3 is then re-ranked with CR-meta, using the same rule.

Cost of CR-meta, reported per model: build time, chunk text tokens added, and vectors on disk.

### 4.5 Cost (reported, not gated) and what is out of scope
- Latency per question = query embedding + cosine top-10 over the model's corpus-v2 vectors in memory (NumPy), 160
  questions after 1 warm-up, p50/p95, plus cold start (model load). Container on x86: `--cpus 4 --memory 1g
  --memory-swap 1g --network none`. **Not Box numbers.** The same run under QEMU Cortex-A55 checks G3 and G2 on arm64.
  Its wall time is recorded as "emulated, not a timing result" (Box rule C3: timing only on Box-class hardware).
- Optimization (later), not in this verdict: no-answer handling (all 3 models failed on 2026-12-09), query-variation
  robustness, consistency (passed on 2026-12-09), and CR-LLM until API access exists.

## 5. Results
Not run yet.

## 6. Analysis
Not run yet.

## 7. Conclusion
Not run yet.

## 8. Artifacts
Not run yet.
