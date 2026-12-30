# Experiment: Does embedding a chunk's title and metadata with its text make Looma's search better?

For developers and reviewers choosing what Looma's search embeds. Covers three texts per chunk, for EmbeddingGemma 2 and
Horizon, on the Grade 10 Science, Grade 5 Social Studies, Maths distractor and PDF chunks of 2026-12-28.
Last verified: 2026-12-30 at `3964ce5d` plus the change that added `--text-variant`. Sections 1-4 were written before
the full runs. The vectors are made and checked; search quality is not scored yet.

| | |
|---|---|
| Date | 2026-12-28 (plan and small checks), 2026-12-30 (full runs) |
| Status | running: vectors done, search quality not scored |
| Owner | Ganesh (TEJ) |
| Informs | no decision yet |
| Code | `3964ce5d` + this change on `feat/p5-32-embed-metadata` |

- **What:** `text`, `title` and `full` (section 2) × EmbeddingGemma 2 int8 and Horizon int8 = 6 runs.
- **How:** the same 4,270 shared chunks for every run, on a dev laptop. This step makes and checks the vectors. Search
  quality is scored later, when the labels are complete.
- **Why:** filled in after scoring.

## 1. Question and hypothesis
About half of the textbook chunks never name their chapter (803 of 1,556 English, 1,258 of 2,433 Nepali), so a model
can't know that a passage on dominant traits belongs to "Heredity". A header can tell it. It can also drown a short
passage in words that every chunk of the chapter shares.

On 2026-12-10 a similar header (chapter title, subject and grade) changed nDCG@10 by +0.048 in English and +0.038 in
Nepali for Horizon, and by -0.095 in Nepali for MiniLM (60 questions per language, corpus v2; the record is in fork
PR #28). EmbeddingGemma 2 has no such result. We expect a gain for Horizon and have no expectation for EmbeddingGemma 2.

## 2. Options under test

| Variant | Text embedded |
|---|---|
| `text` | the chunk (baseline) |
| `title` | title in English and Nepali, column names of a split table, chunk |
| `full` | as `title`, plus main subject, grade and topics |

EmbeddingGemma 2 gets the title in its own slot (`title: ... | text: ...`), as its
[model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2?hl=hi) advises (read as a search summary).
Horizon has no such slot and gets the title as the first line. The words and their order are the same.

Left out on purpose: titles of linked chapters, and any grade (78 chunks) or subject (13 chunks) known only from a PDF's
chapter links. Links have been used as relevance labels, so a model could find its own answer key.

| Model | Exact id and version | License | Vector size | Limit |
|---|---|---|---|---|
| EmbeddingGemma 2 int8 | `onnx-community/embeddinggemma-2-ONNX` @ `daa72c51` | Apache-2.0 | 768 | 8,192 tokens |
| Horizon int8 | `Horizon-Labs/multilingual-embedding-small` @ `4537dda1` | Apache-2.0 | 1,024 | 512 tokens |

## 3. Setup
- Hardware: dev laptop (WSL2, x86-64, 6 GB RAM), 4 threads. All times are "not Box numbers".
- Software: image `loomaai:latest`, id `c35508e2e64a`; library versions are in each run's `manifest.json`.
- Data: `2026-12-28_chunks_corpus-v6_shared_200-50`, chunk set `corpus6-200`, `chunks.jsonl` sha256 `f8ec1b0e7cc6`.
- The 300/75 chunk set waits until a variant is chosen. The best variant could differ at that size.
- To reproduce, once per model and variant:
```bash
docker run --rm --network none --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
  -e CODE_COMMIT="$(git rev-parse --short HEAD)" \
  -v "$PWD":/repo:ro -v "$PWD/data/chunks":/chunks:ro -v "$PWD/data/vectors":/vectors -v "$HOME/models":/models:ro \
  -w /repo loomaai:latest /app/.venv/bin/python -m appai.cli.embed_chunks \
  --chunks /chunks/2026-12-28_chunks_corpus-v6_shared_200-50 --profile <model> --model-dir /models/<model> \
  --text-variant <variant> --write --out /vectors --run-id 2026-12-28_vectors_corpus-v6-200_<model>_<variant>
```

## 4. Metrics and gate (fixed before running)

Checks on the vectors, all pass/fail:

| # | Check |
|---|---|
| 1 | All 4,270 chunks are embedded in all 6 runs, and none is over the model's limit |
| 2 | Every vector has the right size, finite values and length 1 |
| 3 | `text` gives the same vectors as the code before this change, bit for bit (a sample of 40 chunks) |
| 4 | The same input run twice gives the same vectors, bit for bit (a small sample) |
| 5 | A changed chunk, another tokenizer, a wrong measurement or a text over the limit stops the run |
| 6 | The chunk files and MongoDB are the same afterwards |

Search quality, scored later per language, with the labels frozen first:
- Metric: nDCG@10, with Hit@5, P@5 and MRR@10 shown next to it.
- A header is **adopted for a model** if its paired 95% interval against `text` is above 0 in one language and not below
  0 in the other. If `title` and `full` both pass and don't differ, `title` is taken, because it is simpler.
- Each model is judged on its own: the two may end with different variants.

## 5. Results
All six checks pass for both models. The full runs were made on 2026-12-30.

| # | EmbeddingGemma 2 | Horizon |
|---|---|---|
| 1, chunks embedded in each run | 4,270 of 4,270 | 4,270 of 4,270 |
| 1, largest `text` / `title` / `full`, in tokens | 200 / 324 / 338 of 8,192 | 302 / 429 / 443 of 512 |
| 2, size; non-finite values; largest error in length | 768; 0; 1.2e-07 | 1,024; 0; 1.2e-07 |
| 3, `text` against the code before this change | identical, 40 chunks | identical, 40 chunks |
| 4, a sample of the full runs embedded again | identical, 40 chunks × 3 texts | identical, 80 chunks × 3 texts |
| 5, bad input stops the run | unit tests pass | unit tests pass |
| 6, chunk file afterwards | same sha256 | same sha256 |

- **Check 4** also shows that each vector is stored with its own chunk. The sample has textbook and PDF chunks, English
  and Nepali, and chunks of split tables.
- **Check 6, MongoDB:** the containers had no network, so they could not reach it. It still has 24,045 activities and
  1,844 chapters. Only these counts were compared, not the documents.
- **Embedded text:** a second, separately written version of the header rules gave the same text for all 4,270 chunks in
  all 6 runs.

Time and size (dev laptop, 4 threads, **not Box numbers**):

| Run | Seconds | Tokens | `vectors.npy` |
|---|---|---|---|
| EmbeddingGemma 2 `text` | 1,623.5 | 701,551 | 13.1 MB |
| EmbeddingGemma 2 `title` | 1,593.9 | 733,205 | 13.1 MB |
| EmbeddingGemma 2 `full` | 1,748.8 | 777,370 | 13.1 MB |
| Horizon `text` | 384.9 | 791,164 | 17.5 MB |
| Horizon `title` | 382.1 | 834,776 | 17.5 MB |
| Horizon `full` | 441.6 | 878,415 | 17.5 MB |

## 6. Analysis
- **The header reaches the model.** No `title` or `full` vector equals its `text` vector. `title` and `full` are equal
  for exactly the 13 chunks that have no subject, grade or topics to add.
- **The header makes chunks more alike.** The mean cosine between two chunks rises from 0.607 (`text`) to 0.662
  (`full`) for EmbeddingGemma 2, and from 0.454 to 0.502 for Horizon. This is the risk named in
  section 1. Whether it hurts search is not known until scoring.
- **Seven questions tried by hand, no labels, not a score.** Most first results were in the expected chapter, in both
  languages. For "How do acids react with metals?" Horizon's first three were in "Chemical Reaction"; none of
  EmbeddingGemma 2's were, with any of the three texts.

Limits:
- 13 chunks repeat the text of another chunk, so a search can show the same passage twice.
- Of the 4,270 chunks, 359 are marked approved, 3,679 unreviewed and 232 unchecked.

## 7. Conclusion
The six runs can be indexed. No text and no model is chosen: that needs the labels and the rule in section 4.

EmbeddingGemma 2's search cutoff (0.72) was measured on vectors without a header. If a header is adopted, it has to be
measured again.

## 8. Artifacts
Not in Git: `data/vectors/2026-12-28_vectors_corpus-v6-200_<model>_<variant>/`, each with `chunks.jsonl`, `vectors.npy`
and `manifest.json`.

| Run | sha256 of `vectors.npy` |
|---|---|
| `embeddinggemma-2-int8_text` | `527cf7ff5161` |
| `embeddinggemma-2-int8_title` | `fe37cd428e71` |
| `embeddinggemma-2-int8_full` | `1467e29004c8` |
| `horizon-mml-small-int8_text` | `b88e69b41a78` |
| `horizon-mml-small-int8_title` | `7b83d355212c` |
| `horizon-mml-small-int8_full` | `5240e73e6f9b` |
