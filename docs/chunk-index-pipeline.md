# Chunking and embedding PDF pages, video captions and other resources

For developers who build Looma's search index. After reading this, you can chunk the output of the PDF and video
extraction steps, embed the chunks, read the results, and tell why a row was rejected. Storing the
vectors is in [qdrant.md](qdrant.md). Snapshots come in a later change.

Last verified: 2026-11-30 on branch `feat/p5-10-chunk-embeddings` (based on 0771c3bd)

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
- Input is English today; the Devanagari danda ends a sentence, but no real Nepali pages were chunked.

# Embedding

## What it does

```text
data/chunks/<run_id>/  (one kind: PDF, video or resource)
      │ check the model files (pinned SHA-256) ─► differs: stop
      │ check the chunks ─► changed, incomplete, mixed, old chunker, wrong model: stop
      ▼
LangChain Embeddings: e5-small (ONNX, full size) or mpnet (baseline)
      │ check the vectors: count, size, finite, length 1 ─► bad: stop
      ▼
data/vectors/<run_id>/  chunks.jsonl (exact copy) + vectors.npy + manifest.json   (only with --write)
```

- Row i of `vectors.npy` belongs to line i of `chunks.jsonl`. Only the text is embedded; the metadata is copied unchanged.
- Each kind is embedded in its own run. A run that holds more than one stops.
- The run is written to `<run_id>.partial`, read back, and then renamed. A finished folder is a whole one.
- Local files only: no MongoDB, no Qdrant, no network, no downloads.
- Search must embed its queries with the same `load_embeddings()`. The e5 query and passage prefixes differ.

## Run it

```bash
python -m appai.cli.embed_chunks --chunks data/chunks/<run> --profile e5-small --model-dir <folder>
```

Add `--write` to write the output. `--threads` (4), `--out` (`data/vectors`) and `--run-id` are optional. `CODE_COMMIT`
is recorded in the manifest. Exit codes: `0` done; `1` the chunks or the vectors failed a check; `2` a setting is wrong.

| Profile | Model folder must hold | Needs |
|---|---|---|
| `e5-small` | `model.fp32.onnx` (`onnx/model.onnx` of the pinned revision) and `tokenizer.json` | `onnxruntime` |
| `mpnet` | the Hugging Face snapshot folder | `sentence-transformers` |

The pinned revisions and hashes are in `appai/common/embedding_profiles.py`.

## Why it is built this way

- **Full-size e5-small, one text at a time.** Its vectors are bit-identical across reruns, order and 1 or 4 threads.
  The int8 file's vectors changed with the batch (cosine down to 0.9961; 109 pilot chunks, dev machine).
- **Checks before and after.** Blank text, a wrong prefix or text over the limit gives a valid-looking vector.

## Known limits

- Tested on PDF chunks of 44 English pilot pages. Video was tested with made-up rows only. Nepali was not tested.
- `onnxruntime` is pinned in `requirements.txt` but no image was rebuilt with it; the tests used a copied package.
- The ONNX model was not compared with the original PyTorch model.
- Bit-identical vectors were checked on x86 only.
- An mpnet query over 384 tokens is cut silently (mpnet is the baseline); e5-small refuses it.
- Search quality: [embedding pilot](experiments/2026-11-30-embedding-pilot.md). The simple per-page splitter did better
  at hit@1.
