# Experiment: Do e5-small, harrier int8 and EmbeddingGemma 2 int8 rank well, stay silent off-topic, survive real typing and give the same answer every time?

For: developers and reviewers choosing Looma's search embedding model. Covers six checks on corpus v2 (Grade 10
Heredity 10S04 in English and Nepali, Grade 5 Social Studies 5SS07.03 in Nepali, distractors), with their gates.
Last verified: 2026-12-09 at `12391b29` (sections 1-4 written before any run; results follow in section 5).

| | |
|---|---|
| Date | 2026-12-09 |
| Status | planned |
| Owner | Ganesh (TEJ) |
| Informs | no decision yet (a production choice needs an ADR) |
| Code | `12391b29` + this change on `feat/p5-19-corpus-v2-nepali-ss` |

- **What:** e5-small fp32, harrier-270m int8, EmbeddingGemma 2 int8 (exact ids in section 2); five more models
  are listed with the Box gate that rejected them and are not run.
- **How:** golden-v2 (160 questions) plus 360 reviewed query variants, eval Qdrant with corpus v2, dev laptop;
  ARM leg under QEMU as Cortex-A55.
- **Why:** filled in after the run.

## 1. Question and hypothesis
Ranking quality alone does not make search usable in a classroom. A student also needs silence when nothing in the
library answers, results that survive typos and informal wording, and the same answer every time. Each check gets a
pass or fail per model and language, with numbers, so no failure hides in an average.

Expected, from earlier runs: no model separates off-topic from on-topic questions with one score (overlaps of
0.05-0.18 in `2026-12-09_074450_golden-v2/summary.md` section 3), so the no-answer check is likely to fail for all
three. Consistency is expected to pass: fp32 and these int8 models gave identical query vectors on ARM and x86
(min cosine 1.0000, `data/eval-runs/2026-12-08_int8-round/score-en-ne.txt`).

## 2. Options under test

| Option | Exact id and version | License | Size on disk | Notes |
|---|---|---|---|---|
| e5-small fp32 | `intfloat/multilingual-e5-small` @ `614241f622f5` | MIT | 470 MB | reference model |
| harrier int8 | `onnx-community/harrier-oss-v1-270m-ONNX` @ `d59c919d0159`, `onnx/model_quantized.onnx` | MIT | 344 MB | web-search query instruction |
| EmbeddingGemma 2 int8 | `onnx-community/embeddinggemma-2-ONNX` @ `daa72c51243`, `onnx/model_quantized.onnx` | Apache-2.0 | 314 MB | "task: search result" prompts |

Not run, rejected by a Box gate (1,024 MiB memory cap, arm64, license):

| Model | Verdict | Evidence |
|---|---|---|
| all-mpnet-base-v2 | rejected: memory, arm64 | peak 1,315.9 MiB; ARM vectors differ; 4.4% unknown Nepali tokens ([2026-12-04-box-fit-gates](2026-12-04-box-fit-gates.md), Memory and ARM64 tables) |
| multilingual-e5-base | rejected: memory | killed at 1 GiB; needs 2,060.3 MiB (same record) |
| bge-m3 | rejected: memory | killed at 1 GiB; needs 1,791.2 MiB (same record) |
| Qwen3-Embedding-0.6B int8 | rejected: memory | killed at 1 GiB (exit 137); 1,189.0 MiB uncapped (`2026-12-08_int8-round/run/qwen3-int8_*`) |
| EmbeddingGemma-300m int8 | rejected: memory, license | killed at its first inference under 1 GiB; license "gemma". Run files were lost when the session scratchpad was cleared on 2026-12-08: notes only |

MiniLM-L12 passed the Box gates but is not in corpus v2, so it is not part of this round.

## 3. Setup
- Hardware: dev laptop, x86_64, WSL2, Docker Desktop. ARM leg: `looma-search:dev-arm64` under QEMU with
  `QEMU_CPU=cortex-a55`. Every time and memory figure is "not Box numbers".
- Software: `loomaai:latest` (`sha256:c35508e2e64a`) for x86 searches; `looma-search:dev` (`sha256:4794cd11f0d4`)
  and `looma-search:dev-arm64` (`sha256:0f2c33dcf338`), onnxruntime 1.31.1, for the query-vector parity leg;
  Qdrant `qdrant/qdrant:v1.12.6-unprivileged`.
- Data:
  - golden-v2 (`eval/golden/golden-v2.csv`, sha256 `a5f4b309…`): 160 questions, 80 per language, 60 answerable and
    20 off-topic per language.
  - Variants: `eval/golden/golden-v2-variants.csv`, 3 per answerable question (typo, keywords, casual) = 360, each
    reviewed before scoring and frozen by sha256. The typo rule is seeded and fixed (section 4.5). A Nepali speaker
    reviews the Nepali rows.
  - Labels: `chapter-proxy-labels-v2.jsonl` (sha256 `b3bdedd3…`). **These are chapter-level stand-ins, not reviewed
    relevance labels**: an item linked to the expected chapter is grade 1, one linked to another chapter grade 0, an
    unlinked item unjudged. No item has grade 2. Every ranking and robustness number carries this tag.
  - Index: eval Qdrant (`looma-qdrant-eval`), PDF runs `2026-12-09_vectors_corpus-v2-pdf-c6_<model>`, video runs
    `2026-12-09_vectors_corpus-v2-video_<model>`.
- To reproduce: section 8 lists every command as run.

## 4. Metrics and gate (fixed before running)

### 4.1 Hard gates (Box fit; already decided, re-measured where they were not comparable)
License in apache-2.0, bsd-2-clause, bsd-3-clause or mit · runs offline · peak process memory (VmHWM) at most
1,024 MiB with the 71,000-chunk synthetic index of the int8-round harness · ARM query vectors with cosine at least
0.999 against x86. e5-small was measured by a different harness (2026-12-04), so it is re-run once at 1 GiB in the
int8-round harness. A model that fails a hard gate is "rejected: <gate>" and gets no ranking.

### 4.2 Ranking: MRR@10, nDCG@10, Precision@5
- Rankings: videos and PDFs together (the "all" ranking of `golden_eval.run_queries`), top 10 items, no cutoff.
- Scored on all 60 answerable questions per language. Relevant = grade 1 or 2. Gain 2^grade − 1.
- 95% bootstrap interval (10,000 resamples, seed 0) for each mean.
- **Gate (nDCG@10, primary), per language:** paired 95% interval of (model − e5-small). Above 0: "better"; below 0:
  "worse"; containing 0: "no difference shown". MRR@10 and Precision@5: reported, no gate.
- A row is marked "unreliable" when more than 20% of its top-5 results are unjudged.

### 4.3 No-answer handling
- Per question, on the "all" ranking:
  - an off-topic question is a **false show** at cutoff t when its best score is at least t;
  - an answerable question with at least one relevant item in its top 10 is a **false silence** at t when every
    relevant item in its top 10 scores below t. An answerable question with no relevant item in its top 10 is a
    ranking miss, counted separately, not a silence.
- Split, fixed before running: question ids are grouped (an id's English and Nepali versions stay together), then
  split half and half within each stratum (type × expected chapter; off-topic is one stratum) with seed 0. Dev: 30
  answerable and 10 off-topic per language; test: the same.
- Cutoff per model and language: on dev, the t in 0.000-1.000 (step 0.001) with the lowest false-show rate plus
  false-silence rate; ties go to the middle of the tied range, rounded down to 0.001.
- **Gate, on test, per language:** false-show at most 20% and false-silence at most 20%. Rates come with a 95%
  Wilson interval; with 10 off-topic questions the interval is wide, and that is reported, not hidden.

### 4.4 Query-variation robustness
- Groups: each of the 120 answerable questions (60 per language) is an original. Its variants: typo, keywords,
  casual (from the variants file), and other language (its golden-v2 twin with the same id). A variant is scored
  with its original's labels (same intent; the stand-in labels of an id are identical in both languages).
- Per original language and variant type: mean nDCG@10 drop = original − variant, with a paired 95% bootstrap
  interval; worst type = the largest mean drop.
- **Gate, per language:** mean drop at most 0.10 for every variant type, and at least 70% of the 60 groups with a
  relevant item in the top 5 for the original and all four variants.

### 4.5 Typo rule (seeded, fixed)
Seed = the question id. English: in the longest word (the first of equal length; at least 3 letters), swap two
adjacent, different letters at a seeded position that keeps the first and last letter; with none (such as "DNA"),
swap the last two letters, then the first two. Nepali: swap one seeded short and long vowel sign pair (ि↔ी, ु↔ू); with none, drop one seeded
vowel sign (ा े ै ो ौ). A reviewer can mark a row "fix" or "drop"; dropped rows are counted in the results.

### 4.6 Consistency
"Identical" = the same item ids in the same order in the top 10. Ties (scores within 1e-6) are reported
separately but still count as different.

| Check | How | Queries | Gate |
|---|---|---|---|
| C1 repeat | the same run twice against the same index | 520 per model | 100% identical |
| C2 rebuild | the same vectors indexed into a fresh, temporary Qdrant (same image), then searched | 520 | 100% identical with C1 |
| C3 Qdrant vs exact | exact cosine search over the run's vectors, items scored by their best chunk | 520 | at least 95% identical |
| C4 ARM vs x86 | query vectors from the ARM and x86 search images, then exact search | 160 | 100% identical; min cosine reported for the hard gate |
| C5 re-embed | 200 seeded PDF chunks per model re-embedded and compared with the stored vectors | 200 | reported, no gate |

The search images have no LangChain, which the repository's embedder module needs. For C4, `eval_trust
embed-queries` uses `QueryEmbedder`, a step-for-step copy of `OnnxEmbeddings._embed` for queries that needs only
numpy, tokenizers and onnxruntime. Before the ARM run, `--check-repo` runs both on x86 for every question of every
model and stops unless all vectors are bit-identical; a unit test checks the same with a fake model. The ARM and x86
legs then run the same code in the same image build, so the only difference is the CPU architecture.

### 4.7 Verdict per model
"rejected: <hard gate>", else one line per check (pass or fail, with the deciding number) and the nDCG verdict
against e5-small per language. No weighted total. Ranking and robustness verdicts carry "labels: chapter stand-ins,
not reviewed".

## 5. Results

### 5.1 Hard gates (measured 2026-12-09, dev laptop, not Box numbers)

| Model | License | Offline | Memory, int8-round harness (1 GiB, 71,000-chunk index) | Memory, search's load order (1 GiB, no index) | ARM64 | Verdict |
|---|---|---|---|---|---|---|
| e5-small fp32 | pass (MIT) | pass | **FAIL**: killed out of memory in 3 of 3 runs; uncapped peak 1,154.0 MiB | **FAIL**: killed out of memory | pass (cosine 1.000000000, 38 vectors) | **rejected: memory** |
| harrier int8 | pass (MIT) | pass | pass: peak 697.8 MiB | pass: all 160 questions embedded | pass (cosine 1.0000, 76 vectors) | fits |
| EmbeddingGemma 2 int8 | pass (Apache-2.0) | pass | pass: peak 753.8 MiB | pass: all 160 questions embedded | pass (cosine 1.0000, 76 vectors) | fits |

Why e5-small passed before and fails now: the box-fit probe opens the ONNX session first and loads the tokenizer
after it (`appai/common/box_fit_probe.py`, feat/p5-16), and passes (980.1 MiB on 2026-12-04, 986.8 MiB on
2026-12-09, run `2026-12-09_082957_box-fit`, 37 MiB under the cap). Search loads the tokenizer first and then the
session (`appai/common/chunk_embeddings.py:200-201`), like the int8-round harness, and the 470 MB fp32 model's
loading peak then crosses 1 GiB. The gate is decided on the order search uses. The probe's order is a finding for the
box-fit tool, and loading the session first in search is a possible fix that would leave about 37 MiB of headroom
(not tested here).

e5-small stays in the runs below as the reference the others are compared with, marked "rejected: memory"; its
numbers show what a candidate must match, not a model that can ship at this budget.

Evidence: `data/eval-runs/2026-12-08_int8-round/run/e5-small-fp32_x86_1g_2026-12-09{,_r2,_r3}`,
`.../e5-small-fp32_x86_1g_noindex_2026-12-09`, `.../e5-small-fp32_x86_nocap`, `.../harrier-int8_x86_1g`,
`.../egemma2-int8_x86_1g`, `.../*_arm64`; `data/eval-runs/2026-12-09_corpus-v2/six-checks/memory-load-order/`;
`data/eval-runs/2026-12-09_082957_box-fit`.

## 6. Analysis
Not run yet.

## 7. Conclusion
Not run yet.

## 8. Artifacts
Not run yet.
