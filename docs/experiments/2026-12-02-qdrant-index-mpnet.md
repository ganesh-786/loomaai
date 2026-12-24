# Experiment: does the Qdrant indexer store all-mpnet-base-v2 PDF vectors correctly, and how does search compare with e5-small?

For developers and reviewers of Looma's search index. Repeats [2026-12-01-qdrant-index-e5.md](2026-12-01-qdrant-index-e5.md)
with `sentence-transformers/all-mpnet-base-v2` on the same source pages and queries, so the two models can be
compared.

Last verified: not run yet (sections 1-4 were written before the first run)

| | |
|---|---|
| Date | 2026-12-02 |
| Status | planned |
| Informs | no decision yet; the embedding model and vector store stay proposed |
| Code | `be4c839c` on `test/p5-11-qdrant-index-tests` |

## 1. Question and hypothesis
Does the indexer store every mpnet chunk and vector unchanged, refuse bad input without writing, and give the same
ranking as an exact comparison of all vectors? And how do mpnet's page results compare with e5-small's
(hit@1 38, hit@3 48 of 48, MRR@10 0.882)? We expect the indexer gates to pass as they did for e5. We make no
prediction about which model finds more pages.

## 2. Options under test
| Option | Exact id | License | Role |
|---|---|---|---|
| all-mpnet-base-v2, PyTorch | `sentence-transformers/all-mpnet-base-v2` at e8c3b32e, profile `mpnet` | Apache-2.0 | model under test |
| e5-small fp32, ONNX | `intfloat/multilingual-e5-small` at 614241f6 | MIT | earlier result, not re-run |
| Qdrant | image `qdrant/qdrant:v1.12.6-unprivileged`, client from `loomaai:latest` | Apache-2.0 | store under test |
| Exact NumPy cosine | over the same vectors | | reference ranking |

## 3. Setup
- Hardware: dev laptop under WSL2, x86_64. Not Box numbers.
- Software: `loomaai:latest` (`sha256:432febe9...`), `/app/.venv` Python with torch 2.14.1 (CUDA build, run on CPU),
  sentence-transformers 3.3.1, transformers 4.57.6.
- Model files: the 8 files pinned in `appai/common/embedding_profiles.py`, downloaded from the Hugging Face repo at
  revision `e8c3b32edf5434bc2275fc9bab85f82640a19130` and checked against their sha256 before use.
- Data: the same three ingest runs as the e5 chunks (10S04 heredity, PhET gene expression guide, PhET natural
  selection guide; transcript D, unreviewed), chunked again for mpnet with the default target 200 and overlap 50.
  A new chunk run is needed: chunks record the model they were made for, and mpnet's limit (384 tokens, no prefix)
  and tokenizer differ from e5's.
  - Chunk run: `2026-12-02_chunks_10S04-and-phet_transcript-D_unreviewed_mpnet_langchain-v2`
  - Vector run: `2026-12-02_vectors_10S04-and-phet_mpnet`
  - Collection: `chunks-pdf-mpnet-e8c3b32e`
- Queries: the same 48 labelled and 5 out-of-corpus, `queries.jsonl` sha256 `e28a3d23...`. Labels were read by an AI
  from the page images and have not been reviewed by a person.
- Gates I1-I8, R1 and R2 run on a throwaway Qdrant on a network with no internet access. The local `looma-qdrant` is
  written only after they pass.

## 4. Metrics and gates (fixed before running)
N is the number of chunks in the mpnet chunk run. It is read from that run, not assumed to be 109.

| Gate | Test | Pass when |
|---|---|---|
| T0 | existing unit tests | no failures; skips counted |
| M1 | model files | all 8 sha256 equal the pinned values |
| C1 | chunk the three ingest runs for mpnet | input sha256 equal the e5 chunk run's inputs; 3 items; 0 rejected; every chunk at most 384 mpnet tokens |
| T1 | embed the chunk run again | largest vector difference from the stored run at most 1e-6 (sha256 equality reported) |
| I1 | dry run | reports `new=N`; no collection is created |
| I2 | write, then an independent read-back | N points, 768 dimensions, cosine, same ids and payloads, vector difference at most 1e-5 |
| I3 | write again | N points, `replaced=N`, `new=0` |
| I4 | one chunk replaced | old point reported stale; deleted only with `--write --delete-stale`; other items unchanged |
| I5 | tampered vectors, wrong revision, repeated chunk id, wrong collection size | exit 1; Qdrant unchanged |
| I6 | Qdrant unreachable, missing run folder | exit 2 with a message |
| I7 | restart Qdrant | same N points |
| I8 | filters | counts for `ch_id` 10S04, 8S03 and 9S04 equal the counts in the chunk run's `chunks.jsonl`; `lang` ne: 0 |
| R1 | Qdrant against NumPy, 53 queries | same top 10 (order may differ only between scores within 1e-5) |
| R2 | expected page among the first 3 pages, through Qdrant | at least 44 of 48 (the same bar as e5) |

Reported, not gated: hit@1 and MRR@10 overall and per category (body, image, PhET), next to e5's; top scores of the
out-of-corpus queries; chunk count and token statistics; embedding time; indexing time; p50 and p95 query latency;
Qdrant memory; disk.

Not covered: Nepali (mpnet is trained on English only, audit B2, and there are no Nepali chunks or queries here),
approximate-index behavior (too few points), Box speed and memory. A difference between the two models can come
from the model or from the different chunk boundaries; this run cannot separate the two.

## 5. Results
Not run yet.

## 6. Analysis
Not run yet.

## 7. Conclusion
Not run yet.

## 8. Artifacts
Not run yet.
