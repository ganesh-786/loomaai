# Testing

For developers changing loomaai: how to run the tests and the golden-set evaluation, and the latest results.

Last verified: 2026-12-27: tests run on `213ef222` (see "Latest results")

## Unit tests
The tests use Python's `unittest` (no extra package) and need no MongoDB, Qdrant or network. They live in `tests/`.
The PDF ingest and chunk tests are in the repository; the other test files named on this page are still only in fork
PR #28.

From the Looma-AI folder:
```bash
env/bin/python -m unittest discover -s tests -t .
```
One file only, such as the golden-set evaluation tests:
```bash
env/bin/python -m unittest tests.common.test_rank_metrics tests.common.test_golden_labels \
  tests.common.test_regex_baseline tests.common.test_golden_eval
```
Integration tests under `tests/integration` are skipped unless their settings are given (see each file's docstring).

The tests have only been run inside the app image, because there is no local `env/` on the dev machine. The Search
page tests (`tests/pages/`) need Streamlit, which is in that image:
```bash
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD":/work -w /work \
  --entrypoint /app/.venv/bin/python loomaai:latest -m unittest discover -s tests -t .
```

The Search page integration test runs the real page and models against the evaluation Qdrant, read-only and
offline, under a 3 GB memory cap (start Qdrant first with `docker start looma-qdrant-eval`):
```bash
docker run --rm --network loomanet --memory 3g --memory-swap 3g -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e INTEGRATION=1 \
  -e SEARCH_IT_QDRANT_URL=http://looma-qdrant-eval:6333 -e SEARCH_MODELS_DIR=/models \
  -v "$PWD":/work:ro -v "$HOME/models":/models:ro -w /work --entrypoint /app/.venv/bin/python loomaai:latest \
  -u -m unittest -v tests.integration.test_search_page_eval
```
`SEARCH_IT_MODELS="e5-small e5-base"` picks the models and their order.

The public demo's checks against Qdrant Cloud (`tests.integration.test_cloud_search`: Q0, Q1, Q3, Q4) need the
cloud keys and qdrant-client 1.20.0. How to run them: [deploy-public-demo.md](deploy-public-demo.md#3-check-the-cloud-index).

## Golden-set evaluation
How to run it and read the output: [golden-eval.md](golden-eval.md). Experiment records: [experiments/](experiments/).
Model scorecard: [comparisons/embedding-models.md](comparisons/embedding-models.md).

## Box-fit gates
What the gates check and how to read a verdict: [box-fit.md](box-fit.md). The unit tests use only Python's standard
library, so they also run with the host's `python3`:
```bash
python3 -m unittest tests.common.test_box_fit tests.cli.test_box_fit
```
The integration controls show that each gate can fail. They start real containers, so they run on the host, not in
the app image. They need Docker with arm64 emulation, the images and the model folders listed in
[box-fit.md](box-fit.md#what-you-need), and about 3 minutes:
```bash
INTEGRATION=1 BOX_FIT_MODELS_DIR=<models folder> python3 -m unittest -v tests.integration.test_box_fit_controls
```

## Latest results
In rows before 2026-12-07, "Passed" is unittest's "Ran" count, which includes skipped tests.

| Date | Commit | Command | Passed | Failed | Skipped | Notes |
|---|---|---|---|---|---|---|
| 2026-12-27 | `213ef222`: resources per topic, Find, Check, one review page for resources, topics and questions, two looks (`feat/p5-28-chapter-match`) | `python -m unittest discover -s tests/<folder> -t .` for `common`, `cli`, `web_chapters`, `integration` (image command above, `--network none`) | 410 (ran 429) | 0 | 19 | 84 new tests. New files: `common/test_chapter_outline.py` 14, `common/test_chapter_questions.py` 21, `common/test_review_log.py` 8, `cli/test_chapter_outline.py` 7. Grown: `test_chapter_match.py` 20 to 27, `test_match_chapters.py` 7 to 11, `web_chapters/test_server.py` 22 to 38, `web_chapters/test_static.py` 12 to 19. Same 19 skips as below. Browser checks by hand (Edge, not in the repository): 261 on a lesson and the review page and about 10,400 screens measured for cut text, 0 faults left. They found faults that the unit tests can't see, all fixed, such as PDFs that stayed empty because browsers block a PDF in a sandbox. Details: [chapter-matching.md](chapter-matching.md#how-it-was-checked). Matching results: [experiment record](experiments/2026-12-27-topic-match.md) |
| 2026-12-26 | `96e2052d` + uncommitted changes: class view redesigned for a projector (`feat/p5-28-chapter-match`) | `python -m unittest discover -s tests/<folder> -t .` for `common`, `cli`, `web_chapters`, `integration` (image command above, `--network none`, repo read-only) | 326 (ran 345) | 0 | 19 | 5 new tests in `web_chapters/test_static.py` (now 12): words on the right-hand buttons, number keys in the help text, a verb and icon for every kind, letter sizes, contrast. Each was seen to fail with its fault put in. Same 19 skips as below. Browser checks by hand (not in the repository): 104, 0 failed; they found cut titles on 4:3 pictures and a book that moved off-centre when the window grew, both fixed. Details: [chapter-matching.md](chapter-matching.md#how-it-was-checked) |
| 2026-12-26 | `96e2052d` + uncommitted changes: chapter resources (`feat/p5-28-chapter-match`) | `python -m unittest discover -s tests -t .` (image command above, `--network none`, repo read-only) | 321 (ran 340) | 0 | 19 | 70 new tests: `test_chapter_match.py` 20, `test_chapter_links.py` 14, `test_match_chapters.py` 7, `web_chapters/test_server.py` 22, `web_chapters/test_static.py` 7. Same 19 skips as below. Browser checks by hand (Edge, not in the repository): class view 38, review 13, video 8, no approved resources 5, 0 failed. They found a bug that the unit tests can't see, fixed: Resources, Home or Back pressed while the book still scrolled was lost. Details: [chapter-matching.md](chapter-matching.md#how-it-was-checked) |
| 2026-12-24 | `f1b2b3a4` (`feat/p5-25-ocr-fallback`): OCR fallback, text checks and their validation flags | same two commands as the rows below | 235 (ran 254); integration 17 | 0; 0 | 19; 0 | 28 new tests: `test_ocr_text.py` 19, `test_ocr_pages.py` 8 (Tesseract stubbed), `test_ingest_pdfs.py` 1; `test_page_metadata.py` and the integration test's field list now also cover `text_check` and the OCR flags. Written test-first: before the code, 6 test modules failed to import and 2 chunk tests errored; the first run after it had 3 failures, all fixed (2 existing tests pin the C5/C6 report lists, so a field added to them was taken out again; 1 new test wrongly expected no `subject_keys_empty` for a fixture without key1-key4). A rerun of the experiment's run B on this commit gave the same `content_sha256`. Same 19 skips. Results: [experiment record](experiments/2026-12-24-ocr-fallback-nepali-textbooks.md) |
| 2026-12-24 | `2f79602c` (`feat/p5-24-ingest-derived-metadata`): grade set, subjects, detected language, curation issues, validation flags, duplicate groups | same two commands as the row below | 207 (ran 226); integration 17 | 0; 0 | 19; 0 | 36 new tests: `test_near_duplicates.py` 9, `test_page_metadata.py` 18, `test_ingest_pdfs.py` 4, `test_text_cleaning.py` 3, `test_chunking.py` 2. The integration test's C1 field list now includes the derived `looma` fields and `duplicate_group` and `validation`; 17 of 17 passed. Same 19 skips as below. |
| 2026-12-24 | `e8b167ef` (`chore/p5-23-ingest-tests`): the 14 PDF ingest and chunk test files from fork PR #28 (`27709f15`), unchanged | `python -m unittest discover -s tests -t .` (image command above, `--network none`, repo read-only); then `tests.integration.test_ingest_pilot` with the command in its docstring (`INTEGRATION=1`, local looma-db, read only) | 171 (ran 190); integration 17 | 0; 0 | 19; 0 | the 19 skips are the integration tests without `INTEGRATION=1` (17 ingest pilot, 2 chunk pilot, which also need `TOKENIZERS`). The ingest pilot then ran on its own and passed 17 of 17. The chunk pilot was not run (it needs the e5-small and mpnet pilot setup). |
| 2026-12-10 | `fa2f3115` + uncommitted changes: word check and EmbeddingGemma 2 cutoff 0.72 (`feat/p5-21-retrieval-eval`) | `python -m unittest discover -s tests -t .` (image command above, `--network none`, repo read-only) | 756 (ran 803) | 1 | 46 | **1 failure, known cause:** `tests/common/test_chunk_embeddings.py` `test_candidates_have_no_cutoff_so_search_does_not_offer_them` still lists EmbeddingGemma 2 as a model without a cutoff; it now has 0.72 on purpose. Fix (drop it from that list) awaits approval. 5 new tests (`test_search_page.py` 4, `test_streamlit_app_gemma.py` 1) and 2 updated for the measured model; before the code, 13 checks failed. Integration: `test_search_page_eval` with `SEARCH_IT_MODELS=embeddinggemma-2-int8` passed (772 MiB, not Box numbers). Results: [experiment record](experiments/2026-12-10-gemma-min-score.md) |
| 2026-12-08 | `11cb3f30` + uncommitted changes: HitRate, Precision, Recall and F1 at 5 and 10 with 95% intervals (`test/p5-18-retrieval-metrics`) | `python -m unittest discover -s tests -t .` (image command above, `--network none`, repo mounted read-only) | 449 | 0 | 37 | baseline on `11cb3f30` before the change: 434 / 0 / 37 (the 3 box-fit test files left out: their code is not on this branch). 15 new tests (`test_rank_metrics.py` 12, `test_eval_golden.py` 3) and 4 new checks in the whole-run test. Before the code, the 2 modules gave 52 run, 16 errors: `precision_at_k`, `f1_at_k`, `mean_ci` missing; `hitrate@5` / `precision@5` keys and the new table missing. No labelled run: labels not graded yet |
| 2026-12-07 | `11cb3f30` + uncommitted changes: public demo, cloud mode (`feat/p5-17-public-search-demo`) | `tests.integration.test_cloud_search` against Qdrant Cloud with the read-only key, qdrant-client 1.20.0 | 4 | 0 | 0 | after `publish_index --write` (run `publish-2026-12-07-e5-small-1`, 1,339 points read back the same). Q0 10S04 first; Q1 76 of 76 rankings identical; Q3 p95 0.753 s; Q4 write refused. Q2 (176 MiB) and Q5 (16/16 links): [experiment record](experiments/2026-12-07-public-demo-hosting.md) |
| 2026-12-07 | same | `python -m unittest discover -s tests -t .` (image command above, read-only), on qdrant-client 1.12.1 and again with 1.20.0 installed in a throwaway container | 497 | 0 | 41 | baseline on `11cb3f30`: 434 / 0 / 37. 59 new tests run (`test_retrieval_cloud.py` 17, `test_search_page.py` 8, `test_streamlit_app.py` 13, `test_publish_index.py` 21) + 4 cloud integration tests, skipped without their settings. The new page tests failed before the page code (6 failures, 1 error), the entry tests before the entry existed. The `publish_index` tests were written before the module but first run after it; 5 deliberate faults in a copy of the module (write into a used collection, no run-id index, no read-back, source problems ignored, undo deleting a shared collection) each made them fail. `test_retrieval.py` fixture: skips an empty upsert, which qdrant-client 1.20 refuses |
| 2026-12-07 | `65fee2c3` + uncommitted Box-fit code (`feat/p5-16-box-fit-gates`) | `python -m unittest discover -s tests -t .` (image command above, read-only) | 465 (ran 507) | 0 | 42 | 73 new tests: 68 unit (`tests/common/test_box_fit.py` 40, `tests/cli/test_box_fit.py` 28) and the 5 Box-fit integration controls, skipped here without their settings. Baseline before the change: ran 434, skipped 37 (434 + 73 = 507) |
| 2026-12-07 | same | Box-fit integration controls (host command above) | 5 | 0 | 0 | offline fails a Hub download (switch on and off); 512 MiB cap is an OOM kill; 1 GiB passes with the cap read back; qemu default CPU is refused, Cortex-A55 passes; probe = production embedding bit for bit (mean, CLS, sentence-transformers). 178 s |
| 2026-12-04 | same; tool fingerprint `a3f2efce` | Box-fit runs, one per model ([box-fit.md](box-fit.md)), combined with `--from-runs` | n/a | n/a | n/a | e5-small and MiniLM-L12 fit; mpnet rejected (memory, ARM64); e5-base and bge-m3 rejected (memory). Record: [experiments/2026-12-04-box-fit-gates.md](experiments/2026-12-04-box-fit-gates.md), re-rendered 2026-12-07 after a display-only fix ("n/a" without a unit). Bugs the runs caught and fixed first, each with a test: a relative output folder made Docker refuse to start (exit 125); a shared-file page charged to another container let mpnet pass at 1,315.9 MiB under a 1 GiB cap; the qemu entry is named `aarch64`, not `qemu-aarch64`, on this machine |
| 2026-12-03 | `b0b433ae` + uncommitted changes: grade filter removed (index is Grade 10 only; the user's decision) | `python -m unittest discover -s tests -t .` (image command above, read-only), then the Search page integration test with `SEARCH_IT_MODELS="e5-small mpnet"`, 3 GB cap | 434 + 1 | 0 | 37 | 442 − 7 grade-filter tests (`test_retrieval.py`) − 2 grade page tests + 1 test that the page has no grade control and searches unfiltered. Integration unchanged: e5-small 1 / 1, mpnet 8 / 1, Heredity chapter first (not Box numbers) |
| 2026-12-03 | `b0b433ae` + uncommitted changes: tester settings moved to a right column (1/4) | `python -m unittest discover -s tests -t .` (image command above, read-only), then the Search page integration test with `SEARCH_IT_MODELS="e5-small mpnet"`, 3 GB cap | 442 + 1 | 0 | 37 | 1 new layout test. First run: 2 failures, because AppTest 1.41 takes an expander with `icon=` for `st.status`; the icon is now in the label. Integration: e5-small 1 / 1, mpnet 8 / 1, Heredity chapter first (not Box numbers: 5.6 s and 12.0 s load) |
| 2026-12-03 | `b0b433ae` + uncommitted changes: Search page demo view (`feat/p5-15-search-demo-ux`) | read-only measurement with the page's default settings (e5-small, 0.84, Max results 10, one ranked list) on the evaluation Qdrant, 38 golden questions | n/a | n/a | n/a | a check, not a gate: expected chapter shown 30/30 (rank 1: keyword 7, textbook 7, student 2); off-topic 4/8 empty; grade filter as designed; p50 80 ms, p95 134 ms (not Box numbers). Details: [search-ui.md](search-ui.md#what-the-demo-shows-today-measured) |
| 2026-12-03 | same | Search page integration test (above), `SEARCH_IT_MODELS="e5-small mpnet"`, 3 GB cap; now counts kinds in the one ranked list with Max results 100 | 1 | 0 | 0 | e5-small 1 video / 1 PDF, mpnet 8 / 1; first card the Heredity chapter for both |
| 2026-12-03 | same | `python -m unittest discover -s tests -t .` (image command above, repo mounted read-only) | 441 | 0 | 37 | baseline before the change on the same branch: 391 / 0 / 37. 50 new tests (`test_search_cards.py` 22, `test_retrieval.py` 10 on Qdrant's in-process mode, `test_search_page.py` 18). Before the code, the changed modules gave 32 run, 4 failures, 23 errors (imports and widgets missing). The first run after the code had 27 errors: AppTest 1.41 can't drive single-choice pills; the page now uses buttons and a radio |
| 2026-12-03 | `013b41a6` + uncommitted changes, after the candidates' video collections were indexed | Search page integration test (above), now requiring videos and PDFs; `SEARCH_IT_MODELS="e5-small e5-base minilm-l12 bge-m3 mpnet e5-small"`, 3 GB cap | 1 | 0 | 0 | every model shows videos (candidates 10 / 10, e5-small 1 / 1, mpnet 8 / 1 at their cutoffs); rebuild gate R1 235/235 and 216/216: [search-ui.md](search-ui.md#candidate-videos-rebuilt-input) |
| 2026-12-03 | `013b41a6` + uncommitted changes: Search page candidate models, one model in memory | Search page integration test (above), `SEARCH_IT_MODELS="e5-small e5-base minilm-l12 bge-m3 mpnet e5-small"`, 3 GB cap | 1 | 0 | 0 | not the gate: all 5 models load and find PDFs in this order; memory per model in [search-ui.md](search-ui.md#memory-one-model-at-a-time) (not Box numbers) |
| 2026-12-03 | same | Search page integration test (above), all 5 models in PROFILES order, 3 GB cap | 0 | 1 | 0 | **gate failed** (fixed before the run): OOM-killed loading e5-base after mpnet. Cause measured: torch import keeps about 730 MiB; an ONNX load peaks at about 2x its file size. Safe behavior and workaround: [search-ui.md](search-ui.md#memory-one-model-at-a-time) |
| 2026-12-03 | same | `python -m unittest discover -s tests -t .` (image command above) | 391 | 0 | 37 | 21 new unit tests (`tests/common/test_retrieval.py` 8, `tests/pages/test_search_page.py` 13). Before the code they test, the new tests failed (the old-model-released test with `[True, True]`). The `malloc_trim` tests were written after the code, and removing the call makes them fail (checked on a copy of the page). The extra skip is the new integration test, which skips without its settings |
| 2026-12-02 | `013b41a6` + uncommitted changes: `--kinds` option in `eval_golden.py` | `python -m unittest discover -s tests -t .` | 369 | 0 | 36 | same setup; the 2 new `--kinds` tests failed before the code change |
| 2026-12-02 | `013b41a6` + uncommitted changes: 3 candidate profiles, CLS pooling, evaluation of models without a cutoff | `python -m unittest discover -s tests -t .` | 367 | 0 | 36 | same setup; the CLS-pooling test failed before the code change. Re-embedding the 1,104 e5-small corpus chunks gave a byte-identical `vectors.npy` (sha256 `d0154574…`), so mean pooling is unchanged |
| 2026-12-02 | `013b41a6` + uncommitted changes, after the `ch_id` fix in `regex_baseline.py` | `python -m unittest discover -s tests -t .` | 360 | 0 | 36 | same setup; the added test failed before the fix |
| 2026-12-02 | `013b41a6` + uncommitted changes | `python -m unittest discover -s tests -t .` | 359 | 0 | 36 | `loomaai:latest`, `--network none`, onnxruntime 1.31.1 on `PYTHONPATH`; skips are integration tests without their settings; 65 of the 359 are the new golden-eval tests |
