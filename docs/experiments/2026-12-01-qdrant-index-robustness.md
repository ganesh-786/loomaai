# Experiment: does the Qdrant indexer survive failures and a full-size load?

For developers and reviewers of Looma's search index. Follows
[2026-12-01-qdrant-index-e5.md](2026-12-01-qdrant-index-e5.md), which tested correct behavior on 109 chunks.

Last verified: 2026-12-01 at be4c839c (sections 1-4 were written before the first run)

| | |
|---|---|
| Date | 2026-12-01 |
| Status | done |
| Informs | no decision yet |
| Code | `be4c839c` on `test/p5-11-qdrant-index-tests` |

## 1. Question and hypothesis
Does the index stay correct when a write is interrupted, run twice at once or short of disk, does it hold a full-size
load, and would the tests notice broken code? We expect P7 to fail: `load_run` compares the model name and revision
only.

## 2. Options under test
The indexer at `be4c839c` with `qdrant/qdrant:v1.12.6-unprivileged` and qdrant-client 1.12.1.

## 3. Setup
- Dev laptop under WSL2, x86_64, 6.6 GiB RAM. Not Box numbers.
- Throwaway Qdrant servers on a Docker network with no internet access. The local `looma-qdrant` is not touched.
- Synthetic runs: unit vectors near the 109 pilot e5-small vectors (seeded noise), payloads copied from pilot chunks
  with new ids. They test capacity and failure handling, not search quality.
- P2 interrupts between two write requests: after a set batch the writer pauses, then the writer or Qdrant is killed
  with SIGKILL. A kill inside one request is not tested.

## 4. Gates (fixed before running)
| Gate | Test | Pass when |
|---|---|---|
| P1 | 31 deliberate breaks of `chunk_index.py` and `index_chunks.py`, one at a time, against the unit tests | every break is caught, or each survivor is explained |
| P2 | 3,000-chunk update with half the ids new and `--delete-stale`; kill the writer, and separately Qdrant, after batch 15 of 30 | no old point is missing while interrupted, and a rerun leaves exactly the new run |
| P3 | two writers start together on an empty server, same 3,000-chunk run, 10 rounds | exactly the expected points every round (exit codes reported) |
| P4 | Qdrant storage limited to 200 MB, 109 pilot chunks stored, then a 71,000-chunk run | the writer exits non-zero and all 109 earlier points still read back unchanged |
| P5 | 71,000 chunks in 2,000 items, no memory limit | write and verify exit 0; mean overlap of approximate and exact top 10 at least 0.95, for 200 synthetic and for 53 real query vectors; approximate index in use |
| P6 | the P5 load with Qdrant limited to 1 GiB, no swap | write and verify exit 0, no out-of-memory kill, server still answering |
| P7 | a run whose manifest lists other model file hashes | exit 1 and nothing written |
| P8 | snapshot the pilot collection, delete it, restore it | identical ids, payloads and vectors |

Reported, not gated: write time, memory peaks, query latency.

Not covered: Nepali, search quality, Box hardware, ARM, network faults, upgrades of Qdrant.

## 5. Results
Six gates passed (P1 with real test gaps), two failed.

| Gate | Result | Measured |
|---|---|---|
| P1 | pass by its wording | 26 of 31 breaks caught; the 5 survivors are explained below and are all gaps in the tests |
| P2 | pass | writer or Qdrant killed after batch 15: 3,750 points (3,000 old, 750 new), no old point missing; rerun left exactly the 3,000 new-run points. With Qdrant killed the writer exited 2 |
| P3 | pass | 10 of 10 rounds ended with exactly 3,000 correct points; in all 10, one writer failed with exit 2, `409 (Conflict)` |
| P4 | pass | writer exit 2, `No space left on device`; the 109 earlier points unchanged; 23,300 points of the failed run stayed stored; Qdrant kept running |
| P5 | **fail** | write and verify exit 0, 71,000 points, overlap 1.00, but `indexed_vectors_count` 0 after 240 s: no approximate index |
| P6 | pass | at 1 GiB, no swap: write and verify exit 0, no out-of-memory event, server answered all queries. Its test also ended in failure, only on P5's index check |
| P7 | **fail** | a run listing other model file hashes was accepted: exit 0, collection created, 109 points written |
| P8 | pass | ids, payloads, vectors and collection settings identical after restore (snapshot 1.1 MB) |

### P1 survivors
| Break | Why the unit tests missed it | Effect if it happened |
|---|---|---|
| verify not called | no test shows that the command calls `verify` | bad writes reported as success |
| only the first batch verified | no test changes a point after the first 100 | later bad points pass |
| only the first page of the stale check | no test has more than 1,000 stored points of the items | old points stay in search |
| write does not wait | the in-memory client writes at once | read-back could run before the server applied the write |
| named-vector check removed | no test uses a collection with named vectors | a crash in place of a clear error |

### Load (P5 without a limit, P6 with 1 GiB; dev laptop, not Box numbers)
| Measure | P5 | P6 |
|---|---|---|
| Write and verify 71,000 chunks, s | 55.3 | 52.0 |
| Dry run again (stale check over 2,000 items), s | 7.1 | 5.4 |
| Writer peak memory, MiB | 1,899 | 1,913 |
| Qdrant cgroup peak memory, MiB | 490 | 554 |
| Qdrant storage, MiB | 207 | 207 |
| 53 real queries: overlap with exact top 10 | 1.00 | 1.00 |
| 53 real queries: p50 / p95, ms | 9.6 / 17.0 | 9.7 / 13.4 |
| 200 synthetic queries: p50 / p95, ms | 10.8 / 16.0 | 8.6 / 18.7 |

## 6. Analysis
- **Why P5 failed.** The server had 8 segments of 8,800 or 8,900 points, all `plain`. At 1,536 bytes a vector that is
  about 13,000 KB of vectors per segment, under `indexing_threshold` 20,000 KB. So Qdrant compared every vector, which
  explains the overlap of 1.00. This is an inference from the settings read in the P6 run. The overlap therefore says
  nothing about approximate search, which remains untested. The segment count depends on the machine, so the Box may
  differ.
- **P7 confirms the gap.** `load_run` compares the model name and revision only (`chunk_index.py:63-64`).
- **P3's failure is a race.** `ensure_collection` checks and then creates (`chunk_index.py:92-93`), so the second
  writer gets 409. Only a server without the collection was tested. Exit 2 is documented as a wrong setting or an
  unreachable server, which would mislead here.
- **Interrupted writes leave a mix.** In P2 and P4 the collection held part of the new run until a rerun, and search
  would see it.
- **Harness fault.** In the first run of P2, P3, P4, P7 and P8, skipped tests overwrote the result files. One line was
  fixed and those gates were run again; both runs gave the same pass or fail. No gate was changed.
- **Limits.** Interrupts were between requests, not inside one. Synthetic vectors lie near 109 real ones. Load gates
  ran once each. No Box, ARM, Nepali, network fault or Qdrant upgrade.

## 7. Conclusion
The indexer kept earlier data through the interruptions, concurrent starts and full disk tried here, and a rerun
repaired a partial update. It held 71,000 chunks under a 1 GiB cap. It is not shown to be production ready: a run from
other model files is accepted, the approximate index was never built or tested, one of two simultaneous first writers
fails, partial writes are visible to search, and five deliberate breaks passed the unit tests.

## 8. Artifacts
Unit and gate tests: `tests/common/test_chunk_index.py` and `tests/integration/test_index_robustness.py`, local and not
in the repository, run with `loomaai:latest` plus onnxruntime 1.31.1. A host script started one throwaway Qdrant per
gate. All tests together after the runs: 294 ran, 0 failed, 36 skipped (integration settings not set). The scripts and
raw outputs are kept outside the repository.

| Artifact | sha256 |
|---|---|
| `p1.json` | `934adf196005e9211a4ab57d06b3608088edb18020d1e542906879287bc3d30a` |
| `p2-writer-recover.json` and `p2-qdrant-recover.json` (identical) | `a023f95470603b1865379923e266e95351b41619f37af999aa8f9f4d49db3c41` |
| `p3.json` | `16f001ed0b3b51fe8896227f8af940fa9ef025d4296c89b39ef85b2bff961678` |
| `p4.json` | `3cdab31611428e9dad5e41a44fb751d54b53d50c62b360f83bc7eb0eb1624508` |
| `p5.json` | `649576210f59af5a867f83c73242e136124c6acf5a5aaae57022f42357020aa1` |
| `p6.json` | `63e4b4e8e6726bc7ff995c16836f24d00be94dc91369cb3b201c7e8ffc8927c2` |
| `p7.json` | `a2ab0bcdfaa4e92667ffd61bd814cc1f4b531c1451b32715fc6ea730db6d867e` |
| `p8.json` | `1dcb4f6133c0ec474d80f75ffc52505bffe2331ed5593df360c006aba0bcae57` |
