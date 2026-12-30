# Chunking and embedding PDF pages, video captions and other resources

For developers who build Looma's search index. After reading this, you can chunk the output of the PDF and video
extraction steps, embed the chunks, read the results, and tell why a row was rejected. Storing the
vectors is in [qdrant.md](qdrant.md). Snapshots come in a later change.

Last verified: chunking on 2026-12-28 at 05f99fd5 plus the change that added `table_header`; the
embedding part on 2026-12-28 at 3964ce5d plus the change that added `--text-variant` (small samples; e5-small and mpnet
last on 2026-11-30)

## What it does

```text
pages.jsonl (PDF pages)   dataset.jsonl (videos)
        └─────────┬───────────────┘
          load and validate ──► bad row: rejected, with a reason
                  │ one item = one PDF item or one video
          route by kind (LangChain RunnableBranch)
         pdf ┌────┴────┐ video
     join pages when    │
   a sentence goes on   │
               │        │
   LangChain RecursiveCharacterTextSplitter (tokens, overlap)
               │        │
      find the pages    │
             └────┬─────┘
       check the token limit
   data/chunks/<run_id>/chunks.jsonl + report.json   (only with --write)
```

- The kind comes from the row itself: schema `looma.pdf_page/1` is a PDF page; a row with `video_id`, `source_file`
  and `text`, and no schema or `looma.video_caption/1`, is a video; a row with `item_id`, `resource_type`,
  `source_file` and `text`, and no schema, is a resource: a Wikipedia article, lesson, worksheet, quiz or game (see
  [Other resources](#other-resources)). Anything else is rejected.
- It reads and writes local files only: no MongoDB, no Qdrant, no network. LangSmith tracing is switched off.
- It runs on the build plane only; the Looma Box never runs it.
- Unreviewed text is chunked too. Every chunk carries `review_status` and `checked`.

## Run it

Dry run (prints a summary, writes nothing):

```bash
python -m appai.cli.chunk --input data/ingest/<run>/pages.jsonl --input <folder>/dataset.jsonl \
  --profile e5-small --tokenizer <model folder>/tokenizer.json
```

Add `--write` to write the output. In the `loomaai` image:

```bash
docker run --rm --network none -v "$PWD:/repo:ro" -v "$PWD/data/chunks:/out" -v "<model folder>:/model:ro" -w /repo \
  loomaai:latest /app/.venv/bin/python -m appai.cli.chunk --input data/ingest/<run>/pages.jsonl \
  --profile e5-small --tokenizer /model/tokenizer.json --out /out --write
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | required | `pages.jsonl` or `dataset.jsonl`. Repeatable. |
| `--kind` | every kind | Chunk only `pdf`, `video` or `resource`. Needed for a `dataset.jsonl` that holds videos and resources, because the embed step takes one kind per run. The report counts what was left out. |
| `--profile` | required | `e5-small` (512 tokens, `passage: ` prefix) or `mpnet` (384 tokens). |
| `--tokenizer` | required | That model's `tokenizer.json`. |
| `--target`, `--overlap` | 200, 50 | Sizes in tokens, counted with prefix and special tokens. |
| `--chunk-set` | none | Name of this set of chunks, such as `corpus5-200`. Recorded in the report. |
| `--also-fits` | none | `<profile>=<tokenizer.json>` of another model that will embed these chunks. Repeatable. See [One set for two models](#one-set-for-two-models). |
| `--write`, `--out`, `--run-id` | off, `data/chunks`, generated | Output. An existing run is never overwritten. |

`CODE_COMMIT` (environment variable, default `unknown`) is recorded in the report. Exit codes: `0` done; `1` some rows
or items were rejected, or there was nothing to chunk; `2` a setting is wrong.

## How text is split

LangChain's `RecursiveCharacterTextSplitter` does the splitting and the overlap, measured in the embedding model's
tokens. Looma's code joins the pages, works out each chunk's pages and checks the token limit.

| | PDF | Video |
|---|---|---|
| Item | all pages of one item, in page order | one video |
| Cut at | paragraph, list item or sentence, then line, word, character | caption line, then word, character |
| Page end | a clean end is never crossed; a sentence that goes on is joined with the next page | n/a |
| Missing page | always a boundary | n/a |
| Provenance | `pdf_pages`, `printed_pages`, `file_sha256` | `source_file`, `fn`; `start_s` and `end_s` are empty |

- A page is joined to the next when it has no end mark (`. ! ? । :`) and the next page starts with a lowercase or
  Devanagari letter.
- A smaller cut is used only for a piece over the target, so a joined sentence over the target may be cut at the
  page line.
- `Dr.`, `Fig.`, `2.` at a line start and similar are not sentence ends (`PDF_BREAK` in `appai/common/chunking.py`).
- The overlap repeats whole pieces up to the overlap size. There is none across a clean page end or a missing page,
  or when the last piece is larger than the overlap.
- A text that fits the target is kept whole. A short page gives a short chunk.
- A chunk over the model's limit is an error, because the model would drop the rest silently.

**Pages.** A chunk of a one-page text has that page. In joined text each chunk is found by its position: it starts after
the chunk before it starts, no later than where that one ends, and reaches further. A chunk that fits nowhere or in
two places fails the whole item (`chunking_failed`); a page is never guessed.

LangChain's `add_start_index` isn't used for this. It subtracts an overlap in tokens from a position in characters, so
with langchain-text-splitters 0.3.8 it returned -1 for 25%, 38% and 39% of chunks (pilot transcripts, pilot text
layer, catalog; LangChain's default separators, 200/50, e5-small tokenizer).

`chunk_id` is a UUIDv5 of kind, item, language, chunker and sizes, chunk number and text, so the same input always
gives the same ids. Changing how text is split means changing `pdf-v2`, `video-v2` or
`resource-v1` in `appai/common/chunking.py`.

## Other resources

All five types are one kind, `resource`, so they share one embed run and one collection. Each chunk keeps its type in
`resource_type`. The type decides where the text is cut (`RESOURCE_SEPARATORS` in `appai/common/chunking.py`):

| Type | Cut at | Why |
|---|---|---|
| `wiki`, `lesson`, `worksheet` | paragraph, list item or sentence, as for a PDF | running text |
| `quiz`, `game` | line, as for a video | each line is a question with its answer, and they must stay together |

```bash
python -m appai.cli.chunk --input <run folder>/dataset.jsonl --kind resource \
  --profile e5-small --tokenizer <model folder>/tokenizer.json --write
```

Phase 2 sample on 2026-12-28, EmbeddingGemma 2 tokenizer, 200/50: 244 rows gave 5,000 chunks, none rejected.

| Type | Rows | Chunks |
|---|---|---|
| `wiki` | 96 | 4,595 |
| `lesson` | 47 | 287 |
| `game` | 64 | 77 |
| `quiz` | 28 | 32 |
| `worksheet` | 9 | 9 |

## Metadata on a PDF chunk

Each PDF chunk carries its page's tidied metadata (the `derived` block of [pdf-ingest.md](pdf-ingest.md#derived-block)),
next to the stored values:

| Chunk field | Meaning |
|---|---|
| `title`, `title_np` | The tidied titles. A page record from before 2026-12-28 gives its stored titles. |
| `main_subject`, `main_subject_source` | The one subject for a filter. `subjects` still lists every linked chapter's subject. |
| `topics` | Topic path, broad to narrow. |
| `book_title`, `book_title_np`, `chapter_no`, `lesson_no` | A textbook chapter's place in its book. |
| `content_source` | Where a PDF comes from, such as `PhET`. |
| `sample_passed` | `true` when every page of the chunk comes from a transcript run that passed a person's sample check. `checked` still means that the pages themselves were approved. |

| `table_header`, `table_header_source` | Column names that the chunk's table rows lack, and why. See [Tables](#tables). |

The report counts `main_subject`, `sample_passed` and `table_header_source`, counts PDF chunks without a needed field
(`missing_metadata`), and lists chunks under 30 tokens (`short_chunks`).

## Tables

A table over the target is split, and its later chunks hold rows without column names. Such a chunk carries the names in
`table_header`:

```text
page 373   Atomic Number; Elements; Symbol; ...      the header
page 374   10; Neon; Ne; 2; 8; ; ; 1s², 2s²2p⁶       this chunk's text, an exact quote of the page
           table_header        = "Atomic Number; Elements; Symbol; ..."
           table_header_source = "previous_page"
```

The header is a separate field, not part of `text`, so chunk texts and ids are the same with and without it. The ingest
finds the tables and headers ([pdf-ingest.md](pdf-ingest.md#tables)). The embedding step doesn't use the field yet.

| `table_header_source` | Meaning | `table_header` |
|---|---|---|
| `first_row` | The table's first row. | the header |
| `previous_page` | The table started on the page before. | the header |
| `no_header` | The table has no column names, such as the periodic table. | `null` |
| `too_long` | Chunk and header don't fit every model with 50 tokens to spare. | `null` |
| `position_unknown` | Rows repeat, so the chunk's place in the page is unclear. It is never guessed. | `null` |
| `null` | The chunk has no table rows, or already has their header. | `null` |

Checked on 2026-12-28 with 1,479 pages and 228 tables:

| Target / overlap | Tables with rows cut off from their column names | Chunks given a header | Left out as too long | Largest chunk with header, for Horizon |
|---|---|---|---|---|
| 200 / 50 | 53 | 63 | 0 | 415 of 512 tokens |
| 300 / 75 | 30 | 30 | 1 | 417 of 512 tokens |

One reader compared the 59 headers behind these numbers with their rows and found none wrong. A second person's check is
still open. Whether the header improves search is not measured yet.

## One set for two models

Each model counts tokens differently. Cut separately, only 1,565 passages were the same for EmbeddingGemma 2 (4,270
chunks) and Horizon (4,764), so a comparison would mix the model with the splitting. One shared set avoids that:

```text
pages ──► cut with --profile's counter ──► does every chunk fit each --also-fits model, with 50 tokens to spare?
                                             yes ──► one chunk set, measured in report.json "also_fits"
                                             no  ──► stop, exit code 2, nothing written
```

The 50 tokens are kept for a title, subject and topics header (at most 33 tokens on this content). The embedding step
accepts the set for a model named in "also_fits", after counting every chunk again with that model's tokenizer.

Sizes tried on 2026-12-28 with 1,479 pages (130 item editions), cut with EmbeddingGemma 2's counter. Horizon's limit is
512 tokens, so 462 are available:

| Target / overlap | Chunks | Largest for Horizon | Result |
|---|---|---|---|
| 200 / 50 | 4,270 | 302 | fits |
| 300 / 75 | 2,858 | 458 | fits |
| 400 / 100 | 2,156 | 591 | refused: 553 chunks over 462 tokens, 154 of them over 512 |

On both sets that fit: no text lost, all 1,479 pages used, no item rejected, no needed field missing, and two runs gave
the same hash. Which size finds better results is not measured yet.

## Why a row was rejected

| Reason | Meaning |
|---|---|
| `bad_json` | Not valid UTF-8 JSON. |
| `unknown_schema`, `ambiguous_kind` | No kind matches, or more than one. |
| `invalid_row` | A needed field is missing or has the wrong type. |
| `video_not_matched` | `video_id` is null: no Looma video was found. |
| `empty_text` | A video or resource without text. (An empty PDF page is kept and listed in `empty_pages`.) |
| `duplicate_page`, `duplicate_video`, `duplicate_resource` | The same page, video or resource twice in one language; neither copy is picked. |
| `mixed_sources` | One item's pages come from different files or file versions. |
| `chunking_failed` | The item could not be split safely, or its resource type has no splitting rule. |

## Checked results (2026-11-30, offline, dev machine)

Default sizes (200/50). "Two or more pages" is the share of chunks that list more than one page.

| Input | Model | Chunks | Median | Largest | Limit | Two or more pages | Under 60 tokens |
|---|---|---|---|---|---|---|---|
| 44 pilot pages, transcripts | e5-small | 109 | 184 | 199 | 512 | 12% | 3 |
| 44 pilot pages, text layer | e5-small | 102 | 182 | 199 | 512 | 12% | 2 |
| 467 catalog pages | e5-small | 1,104 | 179 | 199 | 512 | 11% | 19 |
| 44 pilot pages, transcripts | mpnet | 94 | 185 | 200 | 384 | 14% | 5 |
| 44 pilot pages, text layer | mpnet | 89 | 185 | 200 | 384 | 15% | 4 |
| 467 catalog pages | mpnet | 1,002 | 180 | 200 | 384 | 12% | 31 |

On every row: no text lost, every listed page exact, no gap bridged, no item rejected, and two runs gave the same
hash. Between 15% and 27% of chunks end without a sentence end (headings and table text count too).

## Known limits

- The video path was tested with made-up rows only; no real `dataset.jsonl` was available.
- Retrieval quality is not measured here. The target and overlap are starting values.
- Short pages give short chunks (see the table); whether that hurts search is not measured.
- Text that repeats itself across joined pages (the same words in a row) can't be placed, so the item is rejected.
  This happened on none of the pages above.
- A word hyphenated across two pages keeps its hyphen (1 case in the pilot transcripts).
- A caption or figure text at a page end can sit inside the sentence it interrupts.
- A Nepali passage takes more tokens than an English one, so a Nepali chunk holds less text: a median of 79 words
  against 124 at 200/50 (EmbeddingGemma 2, 2026-12-28).
- A long table row can be cut in the middle: 12 chunks at 200/50 and 7 at 300/75 start inside a row (2026-12-28).
- Only transcripts mark their tables. The 103 PDF pages read from the text layer can hold tables without a
  `table_header`.

# Embedding

## What it does

```text
data/chunks/<run_id>/  (one kind: PDF, video or resource)
      │ check the model files (pinned SHA-256) ─► differs: stop
      │ check the chunks ─► changed, incomplete, mixed, old chunker, not cut or measured for this model: stop
      │ build the text (--text-variant) ─► over the model's limit: stop
      ▼
LangChain Embeddings: the model of --profile
      │ check the vectors: count, size, finite, length 1 ─► bad: stop
      ▼
data/vectors/<run_id>/  chunks.jsonl (exact copy) + vectors.npy + manifest.json   (only with --write)
```

- Row i of `vectors.npy` belongs to line i of `chunks.jsonl`. The chunks are copied unchanged, whatever text was embedded.
- Each kind is embedded in its own run. A run that holds more than one stops.
- The run is written to `<run_id>.partial`, read back, and then renamed. A finished folder is a whole one.
- Local files only: no MongoDB, no Qdrant, no network, no downloads.
- Search must embed its queries with the same `load_embeddings()`. The e5 query and passage prefixes differ.

## Run it

```bash
python -m appai.cli.embed_chunks --chunks data/chunks/<run> --profile e5-small --model-dir <folder>
```

Add `--write` to write the output. `--text-variant` (`text`), `--threads` (4), `--out` (`data/vectors`) and `--run-id`
are optional. `CODE_COMMIT` is recorded in the manifest. Exit codes: `0` done; `1` the chunks or the vectors failed a check; `2` a setting is wrong.

| Profile | Model folder must hold | Needs |
|---|---|---|
| `e5-small` | `model.fp32.onnx` (`onnx/model.onnx` of the pinned revision) and `tokenizer.json` | `onnxruntime` |
| `mpnet` | the Hugging Face snapshot folder | `sentence-transformers` |

The pinned revisions and hashes are in `appai/common/embedding_profiles.py`, with the int8 and other candidate models.

## What is embedded

`--text-variant` chooses the text. The words come from the chunk's metadata (`appai/common/embedding_inputs.py`):

```text
text    Genes carry traits ...                                      the chunk alone (default)

title   Heredity / वंशानुक्रम                                          title, English / Nepali
        Trait; Ratio                                                column names, only on a split table
        Genes carry traits ...

full    Heredity / वंशानुक्रम
        science · Grade 10 · Life Sciences · Genetics               main subject, grade, topics
        Trait; Ratio
        Genes carry traits ...
```

- EmbeddingGemma 2 gets the title in its own slot (`title: ... | text: ...`). Other models get it as the first line.
- A missing value is left out. So is a grade or subject known only from a PDF's chapter links, because links have been
  used as relevance labels. Linked chapters are never named.
- `chunk_id`, `text` and the hash stay the same, so search shows the same passage for every variant.
- Chunks that already carry a `context` header (`contextualize_chunks.py`) are embedded with it, as `text` only.
- Which variant finds better results is not measured yet:
  [experiment](experiments/2026-12-28-embedding-metadata.md).

The manifest records the variant and the chunk set, and both become part of the index name, so two texts or two chunk
sizes can't end up in one collection:

```text
chunks-pdf-embeddinggemma-2-int8-daa72c51-corpus6-200-full
       kind model                revision  chunk set   variant
```

A run without a chunk set that embeds `text` keeps the shorter name used before. Search still looks only for that
shorter name, so it can't find the new collections until the indexing step changes it.

## Why it is built this way

- **Full-size e5-small, one text at a time.** Its vectors are bit-identical across reruns, order and 1 or 4 threads.
  The int8 file's vectors changed with the batch (cosine down to 0.9961; 109 pilot chunks, dev machine).
- **Checks before and after.** Blank text, a wrong prefix or text over the limit gives a valid-looking vector.

## Known limits

- e5-small and mpnet were tested on PDF chunks of 44 English pilot pages. EmbeddingGemma 2 and Horizon were tested on
  40 English and Nepali chunks, and on a few whole items. Video was tested with made-up rows only.
- Video chunks have no `main_subject`, `topics` or `table_header` yet, so `full` gives them only a title and a grade.
- `onnxruntime` is pinned in `requirements.txt` but no image was rebuilt with it; the tests used a copied package.
- The ONNX model was not compared with the original PyTorch model.
- Bit-identical vectors were checked on x86 only.
- An mpnet query over 384 tokens is cut silently (mpnet is the baseline); e5-small refuses it.
- Search quality: [embedding pilot](experiments/2026-11-30-embedding-pilot.md). The simple per-page splitter did better
  at hit@1.
