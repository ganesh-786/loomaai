# Experiment: does the Qdrant indexer store e5-small PDF vectors correctly, and does search over them find the page?

For developers and reviewers of Looma's search index. Covers `appai/common/chunk_index.py` and
`appai/cli/index_chunks.py` with e5-small vectors, which [qdrant.md](../qdrant.md) lists as not tried.

Last verified: 2026-12-01 at be4c839c (sections 1-4 were written before the first run)

| | |
|---|---|
| Date | 2026-12-01 |
| Status | done |
| Informs | no decision yet; the embedding model and vector store stay proposed |
| Code | `be4c839c` on `test/p5-11-qdrant-index-tests` |

## 1. Question and hypothesis
Does the indexer store every chunk and vector unchanged, refuse bad input without writing, and give the same search
ranking as an exact comparison of all vectors? We expect yes, and the page results of the
[embedding pilot](2026-11-30-embedding-pilot.md) (hit@1 38, hit@3 48 of 48) through Qdrant.

## 2. Options under test
| Option | Exact id | License | Role |
|---|---|---|---|
| e5-small fp32, ONNX | `intfloat/multilingual-e5-small` at 614241f6 | MIT | the only model tested |
| Qdrant | image `qdrant/qdrant:v1.12.6-unprivileged`, client 1.12.1 | Apache-2.0 | store under test |
| Exact NumPy cosine | over the same vectors | | reference ranking |

## 3. Setup
- Hardware: dev laptop under WSL2, x86_64, 4 threads. Not Box numbers.
- Software: `loomaai:latest`, with onnxruntime 1.31.1 copied from `looma-pipeline:dev`.
- Data: chunk run `...10S04-and-phet..._langchain-v2` (109 English PDF chunks, unreviewed transcripts).
- Queries: 48 labelled and 5 out-of-corpus, `queries.jsonl` sha256 `e28a3d23...`. Labels were read by an AI from the
  page images and have not been reviewed by a person.
- Gates I1-I8, R1 and R2 run on a throwaway Qdrant on a network with no internet access. The local `looma-qdrant` is
  written only after they pass.

## 4. Metrics and gates (fixed before running)
| Gate | Test | Pass when |
|---|---|---|
| T0 | existing unit tests on this code | no failures; skips counted |
| T1 | embed the chunk run again | `vectors.npy` sha256 equals the stored run's `212ff075...` |
| I1 | dry run | reports `new=109`; no collection is created |
| I2 | write, then an independent read-back | 109 points, 384 dimensions, cosine, same ids and payloads, vector difference at most 1e-5 |
| I3 | write again | 109 points, `replaced=109`, `new=0` |
| I4 | one chunk replaced | old point reported stale; deleted only with `--write --delete-stale`; other items unchanged |
| I5 | tampered vectors, wrong revision, repeated chunk id, wrong collection size | exit 1; Qdrant unchanged |
| I6 | Qdrant unreachable, missing run folder | exit 2 with a message |
| I7 | restart Qdrant | same 109 points |
| I8 | filters | `ch_id` 10S04: 109, 8S03: 8, 9S04: 8; `lang` ne: 0 |
| R1 | Qdrant against NumPy, 53 queries | same top 10 (order may differ only between scores within 1e-5) |
| R2 | expected page among the first 3 pages, through Qdrant | at least 44 of 48 |

Reported, not gated: hit@1 and MRR@10, top scores of the out-of-corpus queries, indexing time, p50 and p95 query
latency, Qdrant memory.

Not covered: Nepali (no Nepali chunks or queries), approximate-index behavior (too few points), Box speed and memory,
parity between the ONNX file and the PyTorch model.

## 5. Results
All gates passed on the first run.

| Gate | Result | Measured |
|---|---|---|
| T0 | pass | 255 existing tests: 0 failed, 20 skipped (integration settings not set) |
| unit | pass | 23 of 23 new indexer tests (`tests/common/test_chunk_index.py`) |
| T1 | pass | `vectors.npy` sha256 `212ff075...`, equal to the stored run |
| I1 | pass | `new=109`, no collection created |
| I2 | pass | 109 points, 384, cosine, ids and payloads equal, largest vector difference 7.4e-9 |
| I3 | pass | `new=0 replaced=109`, 109 points |
| I4 | pass | stale reported; without `--delete-stale` 110 points, with it 109; the other points unchanged |
| I5 | pass | four bad inputs: exit 1, stored data unchanged, one error line each |
| I6 | pass | exit 2: connection refused; manifest not found |
| I7 | pass | same 109 points, payloads, vectors and filter counts after a restart |
| I8 | pass | 109, 8, 8 and 0 as expected |
| R1 | pass | 53 queries: same top 10 in the same order; largest score difference 1.5e-7 |
| R2 | pass | hit@3 48 of 48 |

After the gates, the run was written to the local `looma-qdrant` (collection `chunks-pdf-e5-small-614241f6`). A
separate read-back found 109 points with equal ids and payloads, and each stored vector returned a score of 1.

### Search through Qdrant (labelled queries)
| Category | n | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|---|
| all | 48 | 38 | 48 | 0.882 |
| body | 33 | 25 | 33 | 0.864 |
| image | 7 | 7 | 7 | 1.000 |
| PhET | 8 | 6 | 8 | 0.854 |

The totals equal the embedding pilot's exact search (38, 48, 0.882).

Top scores: labelled queries 0.838 to 0.942. Out-of-corpus queries: N01 0.825, N02 0.809, N03 0.811, N04 0.795,
N05 0.796.

### Cost (dev laptop, not Box numbers)
| Measure | Value |
|---|---|
| Index, check and read back 109 chunks | 0.32 s |
| Embed one query, p50 / p95 | 6.5 / 9.5 ms |
| Qdrant top 10, p50 / p95 | 3.1 / 3.8 ms |
| Qdrant memory, throwaway server before / after restart | 97 / 159 MiB (single readings) |
| `data/qdrant` on disk after the real write | 2.1 MB |

## 6. Analysis
- **The index is faithful at this size.** Qdrant returned the exact NumPy ranking, so the page results come from the
  model and the chunks, not from the store.
- **`indexed_vectors_count` is 0.** Qdrant compared every vector. Its approximate index was not exercised, so R1 says
  nothing about ranking at full size.
- **A 0.80 score cutoff would not reject most off-topic questions.** 3 of 5 out-of-corpus queries score above it. That
  value is used by the search code on `feature/qdrant-chunk-index`, which is not on this branch and was not run. The
  gap between the highest off-topic (0.825) and lowest labelled score (0.838) is too small, on 5 queries, to set a
  threshold.
- **Known limit confirmed:** points of an item that is removed from the dataset are not reported as stale.
- **Not tested:** `load_run` compares the model name and revision but not the manifest's file hashes.
- **Threats to validity:** 44 pages and 3 items; one subject; English only; unreviewed transcripts; labels AI-read and
  used in earlier runs; 48 of 48 is at the ceiling. The new tests passed on their first run and were not
  mutation-tested.

## 7. Conclusion
The indexer stores and replaces the e5-small PDF run correctly, refuses the bad inputs tried and keeps the data over a
restart. This supports using it for the next search tests. It does not show search quality for Nepali, for the full
library or on the Looma Box, and it does not choose a model, a store or a score cutoff.

## 8. Artifacts
Run with `loomaai:latest`, onnxruntime 1.31.1 added through `PYTHONPATH`, repository mounted read-only:
`python -m unittest tests.integration.test_index_pilot` once with `PHASE=main` and once, after restarting Qdrant, with
`PHASE=after-restart`. The tests are local and not in the repository. Raw outputs are kept outside the repository.

| Artifact | sha256 |
|---|---|
| gate results, main phase (`main.json`) | `c18ec11ad8ba65c931701e883b17db2e8ef777d84b5280afb4b05ca285772066` |
| gate results, after restart (`after-restart.json`) | `c73f1e6072b7e49ce4a0cebed25405ee45da26d23d1dc0bb8f74dda1fcbf4f8f` |
| existing tests log (`t0.log`) | `1f137b28066eaf51d0964bb7d679386eb1669de00b83892467a9693e533bfbe7` |
