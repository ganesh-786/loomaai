# Resource pipeline: from a list of Looma resources to clean text

For developers who add Looma resources to the search data. After reading this, you can rebuild the Phase 2 sample and
add a new resource type. Textbooks and other PDFs are not here; [pdf-ingest.md](pdf-ingest.md) covers them.

## Flow

```text
resource list (CSV of Looma ids)
      │  step 1: appai.cli.fetch_resources
      ▼
manifest.jsonl + the downloaded files, one folder per type
      │  step 2: appai.cli.manifest_to_dataset
      │  the resource's type picks the module: clean() and metadata()
      ▼
dataset.jsonl (clean text + metadata) ──► chunk step (chunk-index-pipeline.md)
```

Cleaning rules can change without downloading again: run only step 2.

## Run it

Both steps are dry runs until you add `--write`. Step 1 needs the Looma database: put `MONGO_URI`
in `.env` (there is no default) and load it with `set -a; . ./.env; set +a`. It downloads from looma.website
(`--content-url` changes that).

```bash
python -m appai.cli.fetch_resources --list eval/samples/phase2-resources.csv --out <sample folder> --write
python -m appai.cli.manifest_to_dataset --manifest <sample folder>/manifest.jsonl --out <output folder> \
    --run-id <run id> --write
```

A file that can't be used never becomes a row. It is in `fetch-report.json` or `report.json` with a reason.
Keep the sample folder outside git: only the list belongs in the repository.

## Types

| Type | Text used | Rows |
|---|---|---|
| `video` | the words of its captions (.srt or .vtt), without times and tags | one per caption language |
| `wiki` | the article: headings, paragraphs, lists, tables, picture captions, formulas. Not the site notice, menus or fact boxes | one (English) |
| `game` | each question with its right answer, or each matching pair. Not the wrong answers | one (language read from the text) |
| `quiz` | each question with its right answer. Not the wrong answers | one (language read from the text) |
| `lesson` | the text of its own slides. Not credits, notes for the teacher or the videos and pages it shows | one per language (Nepali is mostly an AI translation, see `translator`) |
| `worksheet` | the printed text of the PDF, with broken Nepali letters repaired. A sheet that is only a picture fails with `needs_ocr` | one (language read from the text) |

A type in the list without a module is counted as left out.

## Add a type

1. Write `appai/common/resource_types/<type>.py` with four functions, as in `video.py`:

   | Function | Job |
   |---|---|
   | `accepts(record)` | is this Looma record of this type? |
   | `sources(record)` | which files to download, or which database document (`document_source()`) |
   | `clean(data, path)` | clean text, one item per language in the file |
   | `metadata(record)` | the metadata columns; `item_metadata()` gives the shared ones |

2. Add it to `RESOURCE_TYPES` in `appai/common/resource_types/__init__.py`.
3. Add its splitting rule to `RESOURCE_SEPARATORS` in `appai/common/chunking.py`.
4. Add its row to the table above.
