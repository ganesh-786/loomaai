# Page-level PDF ingest

For developers who build Looma's search index. After reading this, you can run the page-level PDF ingest, read its
output, and tell why a page or an item was skipped.

Last verified: 2026-12-28 at 05f99fd5 plus the change that added `tables`, by running the unit
tests, the 10S04 pilot integration test, the six maths chapters (299 pages with their 2 linked PDFs) and the Phase 2
items of [experiments/2026-12-24-ocr-fallback-nepali-textbooks.md](experiments/2026-12-24-ocr-fallback-nepali-textbooks.md)
(1,180 pages). The text of all 1,479 pages was the same as in the runs of 2026-12-26.

## What it does

`python -m appai.cli.ingest_pdfs` reads Looma PDFs page by page and writes one JSON record per page. It covers
textbook chapters (the page range of each requested language edition), `pdf` activities and `worksheet`
activities. It runs on the build
plane only; the Looma Box never runs it.

```text
looma-db (read only)                 content folder (local copy)        output (only with --write)
activities ─┐                        <fp><fn>  the PDF                  data/ingest/<run_id>/
textbooks  ─┼─ which file, which ──► │                                    pages.jsonl   one record per page
chapters   ─┘   pages (pn, len)      ├─ transcript for this page? ──►     report.json   counts, reasons, versions
                                     │    yes, passes the gate → transcript text → marker cleaning (M1-M9)
                                     │    no                   → PDF text layer   → text-layer cleaning (C1-C4)
```

- It reads MongoDB with `find`, `find_one` and `ping` only. It writes nothing to MongoDB or Qdrant.
- It downloads nothing. Every PDF comes from the local content folder.
- `appai/common/embed.py` is unchanged; this is a separate path.
- Every page is cleaned before it is written, and every line the cleaning removes is listed in the report
  ([Cleaning](#cleaning)).
- Every record carries Looma's metadata as stored in MongoDB, plus a grade range and a printed page number that
  each record where they came from ([Looma metadata](#looma-metadata)). Curated fields are only read.

## Run it

You need the Looma-II stack running (it provides `looma-db`) and a local copy of Looma's content folder. The
examples use `data/content`.

Dry run (prints a summary, writes nothing):

```bash
python -m appai.cli.ingest_pdfs --content-dir data/content --ch-id 10S04 --linked
```

Write the output:

```bash
python -m appai.cli.ingest_pdfs --content-dir data/content --ch-id 10S04 --linked --write \
  --transcripts <transcript run folder>
```

The same run in the `loomaai` image, with the repository and content folder mounted read-only:

```bash
docker run --rm --network loomanet -e MONGO_URI=mongodb://looma-db:27017 \
  -v "$PWD:/repo:ro" -v "$PWD/data/content:/content:ro" -w /repo \
  loomaai:latest /app/.venv/bin/python -m appai.cli.ingest_pdfs --content-dir /content --ch-id 10S04 --linked
```

Expected last line of a dry run:

```text
run_id=pdfingest-<time>-<hash> items={'ok': 3} pages=44 methods={'text_layer': 44} duration_s=<s> output=dry-run (nothing written)
```

Checked on 2026-11-27 against the local `looma-db`: chapter 10S04 and its 2 linked PDFs gave 3 items, 44 pages.
With unreviewed transcripts and the default gate, all 44 pages used the text layer (`transcript_unreviewed`).
With `--allow-unreviewed`, all 44 used the transcript. On the text layer, the cleaning removed the running footer
from 44 pages and 1 page number, joined 1 line-break hyphen and kept 4. PDF page 93 of 10S04 is a concept-map image
whose text layer holds only the footer, so it is listed in `empty_pages`. Timings were dev-machine numbers, not
Box numbers.

## Options and settings

| Option | Environment variable | Default | Meaning |
|---|---|---|---|
| `--ch-id` | n/a | none | Chapter id such as `10S04`. Repeatable. |
| `--linked` | n/a | off | With `--ch-id`, also take the `pdf` and `worksheet` items whose `ch_id` holds it. |
| `--activity-id` | n/a | none | An `activities._id`. Repeatable. |
| `--all` | n/a | off | Every chapter, `pdf` and `worksheet` activity. |
| `--content-dir` | `CONTENT_DIR` | none (required) | Local copy of Looma's content folder. |
| `--lang` | n/a | `en` | Editions to read: `en`, `np` or both. See below. |
| `--transcripts` | n/a | none | A transcript run folder. Repeatable. |
| `--ocr` | n/a | none | An OCR run folder from `appai.cli.ocr_pages`. Repeatable. Used only where the text layer fails: see [OCR fallback](#ocr-fallback). |
| `--allow-unreviewed` | `TRANSCRIPTS_ALLOW_UNREVIEWED=1` | off | Also use unreviewed transcripts. Rejected ones are never used. |
| `--sample-check` | n/a | none | `<transcript run>=<answer sheet>`. Repeatable. Records a person's sample check on that run's pages: see [Sample checks](#sample-checks). |
| `--write` | n/a | off | Write `pages.jsonl` and `report.json`. Without it, nothing is written. |
| `--out` | `INGEST_OUT_DIR` | `data/ingest` | Output root. |
| `--run-id` | n/a | generated | Name of the run folder. An existing run is never overwritten. |
| `--mongo-uri` | `MONGO_URI` | `mongodb://localhost:47017` | MongoDB address. |
| `--mongo-db` | `MONGO_DB` | `looma` | Database name. |
| n/a | `CODE_COMMIT` | `unknown` | Commit recorded in the report. |

You must choose items with `--ch-id`, `--activity-id` or `--all`. A chapter is read once per requested edition
(English: `textbooks.fn`, `chapters.pn`/`len`; Nepali: `textbooks.nfn`, `chapters.npn`/`nlen`). A `pdf` or
`worksheet` is read when its own `lang` is requested; `both` and an unset `lang` count as English. An item with an
unset `lang` gets the language of its script (`looma.lang_source` = `detected_script`); if that language was not
requested, it is skipped with `language_not_in_scope` and detail `detected np`.

Exit codes: `0` done; `1` done, but some items failed (see `report.json` `items`); `2` a setting is wrong or MongoDB
can't be reached.

## Where the pages come from

| Item | File | Pages |
|---|---|---|
| Chapter, English | `textbooks.fp` + `textbooks.fn` | `chapters.pn` to `chapters.pn + chapters.len - 1` |
| Chapter, Nepali | `textbooks.fp` + `textbooks.nfn` | `chapters.npn` to `chapters.npn + chapters.nlen - 1` |
| `pdf`, `worksheet` | `activities.fp` + `activities.fn` (default folder `../content/pdfs/`) | every page |

When the textbook file isn't in the content folder, the chapter's own PDF is read instead, all pages. Its path follows
from `textbooks.fp`: `textbooks/Class10/Math/` gives `chapters/Class10/Math/en/10M02.pdf` and
`chapters/Class10/Math/np/10M02-nepali.pdf`. This lets you ingest a chapter without downloading its whole book.
Looma serves these files under `https://looma.website/content/` plus the same path.

- The textbook always comes first. A chapter file is ignored when the book is there.
- The chapter file must have exactly `chapters.len` (`nlen`) pages. Otherwise the item fails with
  `chapter_file_page_count`, because an older or wrongly split copy would lose pages or add foreign ones.
- `source.file` names the chapter file and `source.pdf_page` counts from its first page, so a link still opens the
  right page. `source.printed_page` is still the number printed in the book.
- For Nepali, the neighbouring pages that help rule C2 find the footer don't exist in a chapter file. On the maths
  chapters the footer was still found in all six, but the printed page number only in two.

Paths that point outside the content folder are refused (`path_outside_content_dir`).

## Transcripts and the review gate

A transcript run folder holds `report.json` (the run, its method and the sha256 of each input PDF) and
`pages.jsonl` (one row per page: `file`, `page`, `text`, optional `printed_page` and `review_status`). A row's
`review_status` overrides the run's.

A transcript replaces a page's text layer only when all of these hold:

1. It was made from the same PDF bytes (same sha256). Otherwise: `transcript_stale_sha256`.
2. Its status is `approved`, or `unreviewed` with `--allow-unreviewed`. A `rejected` row is never used.
3. Usable transcripts of the page agree. Otherwise: `transcript_conflict`.

When no transcript is used, the record says why in `fallback_reason`: `no_transcript`, `transcript_stale_sha256`,
`transcript_unreviewed`, `transcript_rejected` or `transcript_conflict`. Rows that can't be used at all are listed in
`report.json` `transcript_problems` (`transcript_header_invalid`, `transcript_malformed`).

### Sample checks

A person often checks a random sample of a transcript run, not every page. `--sample-check` records that result without
calling each page checked:

```text
answer sheet: "24 of 24 marked: 23 correct, 1 wrong" ──► every page of that run: sample_check.passed = true
                                                         a page's own review_status and checked: unchanged
```

- The sheet is a text file with a line `N correct, M wrong`. `passed` means at least 90% were correct, which matches the
  pass marks fixed before the checks of 2026-12-26 (22 of 24 and 12 of 13).
- The record keeps the sheet's file name and sha256, so a reviewer can find the evidence.
- The run stops with exit code `2` when the sheet can't be read, has no result or is unfinished (`20 of 24 marked`), or
  when the transcript run isn't loaded.
- The sheet doesn't name its run, so the command must pair them correctly.

## Page record (`pages.jsonl`, schema `looma.pdf_page/1`)

| Field | Meaning |
|---|---|
| `schema`, `run_id` | Record format and the run that made it. |
| `record_id` | `<item id>:<lang>:p<PDF page>`. |
| `source` | `collection`, `item_id`, `ft`, `file` (relative to the content folder), `file_sha256`, `pdf_page` (1-based), `printed_page` and `printed_page_source`. |
| `looma` | `ch_id` (list), `dn`, `ndn`, `lang`, `subject` (`key1`-`key4`) and `grade` (`lo`, `hi`, `source`, `raw`, `conflict`), as stored; then the derived `linked_chapter_grades`, `grades`, `grades_source`, `subjects`, `subject_source`, `lang_source`, `lang_raw` and `issues`. See [Looma metadata](#looma-metadata). |
| `derived` | Tidied copies for embedding, filters and display: titles, `main_subject`, `topics`, the book and chapter number, `content_source`. See [Derived block](#derived-block). |
| `text` | The cleaned page text. |
| `text_method` | `transcript`, `text_layer` or `ocr` (OCR text used because the text layer failed). |
| `fallback_reason` | Why the text layer was used, or `null`. |
| `transcript` | `run`, `model`, `review_status`, `line` of the transcript used, or `null`. |
| `review_status` | `approved`, `unreviewed` or `unchecked` (text layer). |
| `checked` | `true` only for an approved transcript. |
| `sample_check` | The [sample check](#sample-checks) of the page's transcript run (`run`, `pages_checked`, `pages_correct`, `passed`, `evidence`, `evidence_sha256`), or `null`. |
| `cleaning` | Text layer: `lines_removed`, `hyphens_joined`, `hyphens_kept`, and `ocr_fragments` (C5) or `low_devanagari` (C6) when a rule emptied the layer. `short_lines_kept` marks a digital page that looks like C5 scraps but keeps its text. OCR text: also `ocr` (`lines_removed`, `garbage_lines_dropped`). Transcript: `markers`, a count per marker type. |
| `quality` | `chars` and `words` of `text`. |
| `tables` | The tables of a transcript page, in page order: see [Tables](#tables). `[]` when it has none, `null` for a text-layer or OCR page, where tables aren't marked. |
| `text_check` | For a text-layer or OCR page in `en`/`np`: the [OCR fallback](#ocr-fallback) decision (`trigger`, `reason`, `used`, `variant`, the known-word stats of the layer and of each OCR variant, and `ocr_source` when OCR was used). `null` for a transcript page. |
| `duplicate_group` | `dup:<lang>:<item id>` shared by items of one language with nearly the same text, or `null`. Nothing is dropped; search can collapse a group. |
| `validation` | Machine checks: `status` (`passed` or `flagged`) and `flags` (`empty_text`, `ocr_fragments`, `low_devanagari`, `ocr_text`, `text_layer_garbage`, `text_layer_cut_off`, and the `looma.issues` codes). Not a person's review: that is `checked`. |

The schema stays `looma.pdf_page/1`: the fields added on 2026-12-24 and 2026-12-28 are additive, and the chunker reads
rows with and without them.

## Run report (`report.json`)

It holds the run id, schema, whether it was a dry run, the time, `code_commit`, Python and PyMuPDF versions, the
configuration, the transcript runs loaded and their problems, a hash of the records (`content_sha256`, equal for two
runs over the same input), one entry per item with its status, reason, grade source and printed-page offset vote,
counts of grade and printed-page sources, every removed line (`removed_lines`:
item, PDF page, line, rule), every line-break hyphen decision (`hyphens`), counts of markers, removed lines and
hyphens, the pages left with no text (`empty_pages`), duration and peak memory (dev-machine numbers, not Box
numbers). `ocr_fragment_pages` lists the pages rule C5 emptied, and `short_line_pages_kept` the digital pages it
left alone. Since 2026-12-24 it also holds the OCR runs loaded and their problems (`ocr_runs`, `ocr_problems`), the
fallback thresholds (`text_check_rules`), each lexicon's size and sha256 (`lexicons`), the duplicate thresholds and
pairs (`duplicate_rules`, `duplicate_pairs`), one entry per item and language with curation issues
(`metadata_issues`), textbook prefixes left out of the subject map (`subject_map_problems`), and counts of
`text_check` reasons and triggers, `validation` status and flags, `item_issues` (per item), `lang_source`,
`subject_source` and `duplicate_groups`. Since 2026-12-28 it also holds the `sample_checks` used and counts of
`sample_check`, `main_subject`, `main_subject_source` and `tables` (per `header_source`).

## OCR fallback

The text layer stays the source of every page. OCR text replaces it only for a page whose layer fails, and only when
the OCR text passes its own gates (`appai/common/ocr_text.py`; thresholds fixed before the first full run):

```
text layer --(empty | garbage | cut off?)--no--> keep the text layer        (reason text_layer_ok)
     | yes
     v
OCR variants of the same file sha256 and page, cleaned like the layer (C1-C4, C2a/C2b for Nepali)
     | drop OCR lines of 3+ words under 40% known; accept a variant with 20+ known words,
     | known share >= 0.70, passing C5 (and C6 for Nepali)
     v
none accepted --> keep the layer (ocr_rejected)    no OCR --> keep the layer (no_ocr)
accepted, but not more known words than a non-empty layer --> keep the layer (ocr_not_better)
otherwise --> use the accepted variant with the most known words (ocr_used, text_method "ocr")
```

- **Known word:** 2+ letters and found on 2+ text-layer or transcript pages of the same language in the same run.
  The lexicon is per language, so adding Nepali never changes an English decision.
- **Triggers:** `empty` (no words), `garbage` (20+ words, known share under 0.60), `cut_off` (known words under
  0.60x the best accepted OCR variant's).
- **Known limit:** tables of proper names (10S06 p159, protected animals) score as `garbage`; their layer is kept, but
  the page is flagged `text_layer_garbage` wrongly. Grey halftone print is not read by Tesseract at 150 dpi and
  reads as noise at 300 dpi, so OCR text of such pages is incomplete (results in the experiment record).

OCR runs come from `python -m appai.cli.ocr_pages` (needs the `tesseract` binary and its language data, for example in
the `looma-pipeline:dev` image). It renders each chosen page in grayscale at each `--dpi` (default 300 and 150) and
saves Tesseract's raw text, one row per page and resolution, with the engine version and traineddata sha256 in
`report.json`. It is a dry run unless `--write`, refuses paths outside the content folder, never overwrites a run, and
exits `0` done, `1` some pages failed (listed in the report), `2` bad request or Tesseract missing. Example and
timings: [the experiment record](experiments/2026-12-24-ocr-fallback-nepali-textbooks.md).

## Cleaning

The rules were fixed before any results were seen. C2 was changed once after the pilot (the first version left
the footer on all 6 PhET pages); the comment in `appai/common/text_cleaning.py` records why.

Text layer (all pages of one item together):

| Rule | What it does |
|---|---|
| C1 | Unicode NFC; ligatures U+FB00-FB06 become letters; soft hyphen, zero-width space and BOM are removed. ZWJ and ZWNJ stay, because Devanagari needs them. |
| C2 | Removes running lines (footers and headers) in items with 3 or more pages. The running line is the line found on the most pages (3 or more), at a page edge on at least one page, and on at least half the pages. Matching lines go wherever they sit, because PyMuPDF's text order puts the footer mid-page on some pages. Lines that are only a number at a page edge go too. |
| C3 | Joins `word-` + line break + `word` only if the joined word appears elsewhere in the item; otherwise it keeps `word-word`. |
| C4 | Turns non-breaking and other spaces into one space, strips lines, keeps at most one blank line in a row. |
| C5 | Empties a **scanned** page whose text is scraps of a picture: 20 or more lines, at least half of them of 4 characters or fewer. A page is scanned when it uses Tesseract's invisible font (`GlyphLessFont`) or one picture covers 80% of it. |

C5 used to apply to digital pages too. It emptied 23 of the 148 English pages of the maths chapters, all with real
text, because maths has many short lines ("a)", "x = 5", angle names). Since 2026-12-26 a digital page keeps its
text and is only counted. No page of the Phase 2 ingest changed: all 20 of its C5 pages are scans.

Known limit: C2 also removes a line that is only a number at a page edge. On the English maths chapters it removed
all 148 page numbers and 8 other lines: 3 chapter numbers and 5 pieces of formulas or labels.

Known limit: a text layer can't hold a maths page exactly. Raised digits lose their position (`r²` becomes `r2`), and
large brackets and fraction bars are drawings, so they are missing. On 2026-12-26 a reader accepted 7 of 24 random
text-layer pages of the maths chapters. Transcripts written from the page pictures fix this (19 of 19 accepted); they
go in through `--transcripts`. They are content, so they are handed over with the PDFs and are not in Git.

Transcripts (one page at a time: C1, then M1-M9, then C4):

| Rule | Marker | Result |
|---|---|---|
| M1 | `[Figure N: caption]` | `Figure N caption` |
| M2 | `[Figure text: a; b]` | `a; b` |
| M3 | `[Callouts: ...]`, `[Screenshot text: ...]` | their words |
| M4 | `[Table]` rows `[End table]` | rows, cells joined by `; `; empty cells at the end of a row dropped, one before a filled cell kept as a gap (`L; 2s; ; 2 + 6 = 8`) |
| M5 | `[Concept map]` ... `[End concept map]` | the lines, arrows kept |
| M6 | `[blank]` | dropped |
| M7 | `x[cut off]` | `x` |
| M8 | `[illegible]` | dropped |
| M9 | any other `[Name: ...]` | its words, counted as `unknown_marker`; other brackets such as `[1]`, and a printed `[Answer: 50]`, stay as printed |

Markers are resolved innermost first, because cut-off labels sit inside figure text. Unpaired block tags and
unbalanced brackets are counted (`unpaired_block_tag`, `unbalanced_bracket`) so a reviewer can find them.

## Tables

Rule M4 turns a table into plain lines, so `tables` records what the text no longer shows. Each entry has `start` and
`end` (characters of `text`), `rows`, `columns`, `header` and `header_source`:

| `header_source` | When |
|---|---|
| `previous_page` | The table opens the page, only pictures follow the last table of the page before, and both have the same number of columns. The header is that table's. |
| `no_header` | The first row has a gap between filled cells or holds only numbers, the table continues one without a header, or a person found the first row to be data (`NOT_A_HEADER` in `appai/common/table_headers.py`). |
| `first_row` | Every other table. |
| `position_unknown` | The table wasn't found in the cleaned text. `start`, `end` and `header` are `null`. |

On the 1,479 pages of 2026-12-28: 228 tables, 209 `first_row`, 12 `previous_page`, 7 `no_header`, 0 `position_unknown`.
To correct a wrong header, add the table to `NOT_A_HEADER` with a comment that says who found it and when.

## Looma metadata

Fields copied as stored (read only):

| Record field | From | Note |
|---|---|---|
| `looma.ch_id` | chapter: its `ID`; other items: `activities.ch_id` | a string or an array in MongoDB; always a de-duplicated list here |
| `looma.dn`, `looma.ndn` | `activities.dn`, `activities.ndn` | English and Nepali titles |
| `looma.lang` | a chapter's edition; `activities.lang` otherwise | for a `pdf`/`worksheet` with no `lang`, the language of its script (see `lang_source`) |
| `looma.subject` | `activities.key1`-`key4` | as stored |

Grade (`looma.grade`), first rule that applies:

| `source` | Rule |
|---|---|
| `chapter_id` | A chapter's grade from its id (`10S04` is grade 10). |
| `activity_cl` | `cl_lo` and `cl_hi`, when both are grades 1-12 and `cl_lo <= cl_hi`. Some documents store these keys with a leading BOM (`﻿cl_lo`); both spellings are read, and `conflict` is `true` when they disagree. |
| `linked_chapters` | Otherwise the lowest and highest grade of the chapters in `ch_id`. This is inferred, not curated. |
| `none` | Nothing usable. `lo` and `hi` are `null`. |

`raw` keeps the stored grade fields unchanged, so a reviewer can see what the rule started from. `0` counts as "not
set", because documents such as the natural-selection guide below store `0`/`0`.

Printed page (`source.printed_page`), first that applies:

| `printed_page_source` | Rule |
|---|---|
| `transcript` | The page number written in the transcript row used for the page. |
| `footer_offset` | The PDF page minus an offset voted from the page numbers in removed footer lines. The vote needs 3 or more agreeing numbers and at least twice the runner-up's votes. A number on half the footer lines (the 10 of "Grade 10") or below half its PDF page (an OCR fragment) doesn't vote. |
| `none` | No reliable number. |

Links keep using `pdf_page`, because Looma's viewer opens a chapter at `chapters.pn`, a PDF page.

Derived fields (added 2026-12-24 for Phase 2 Requirement 1). Each sits next to the curated field it complements and
never replaces it; nothing is written to MongoDB:

| Record field | Rule | Why |
|---|---|---|
| `looma.linked_chapter_grades` | grades of the chapters in `ch_id` | evidence for the next row |
| `looma.grades`, `grades_source` | the `grade` range plus any linked chapter grade outside it (only the linked grades when `grade` came from `linked_chapters`) | 11 PhET guides linked to Grade 10 chapters store `cl_lo`/`cl_hi` such as 7-7 or 8-8; a grade-10 filter on the range alone would hide them |
| `looma.subjects`, `subject_source` | `textbooks.subject` of the chapter id's prefix (`10S` of `10S04`); for other items, of its linked chapters | `key1`-`key4` are empty on 182 chapter pages and say `Math` on 10S08 |
| `looma.lang_source`, `lang_raw` | `edition`, `activity` or `detected_script`, and the stored `lang` | a detected language is never mistaken for a curated one |
| `looma.issues` | `grade_key_conflict`, `grade_missing`, `curated_grade_excludes_linked_chapter`, `lang_missing`, `subject_keys_empty`, `subject_missing`, `chapter_key1_differs_from_textbook_subject`, `title_untidy`, `topic_misspelled` | curation problems to report to the content team, listed per item in `report.json` `metadata_issues` |

### Derived block

`derived` (added 2026-12-28) holds tidied copies. The stored values stay in `looma`, and nothing is written to MongoDB.
A value nobody stored is `null` or an empty list; it is never guessed.

| Record field | Rule | Example |
|---|---|---|
| `title_en`, `title_np` | `dn` and `ndn` with single spaces and no separator at the end | `विपत् पहिचान गरौं :` → `विपत् पहिचान गरौं` |
| `main_subject`, `main_subject_source` | chapter: its textbook's subject (`chapter_id`). Other items: their own `key1` (`key1`), else the linked chapters' subject if there is only one (`linked_chapters`), else `null` (`none`) | "Isotopes & Atomic Mass Guide" is linked to an English chapter: `looma.subjects` is `english, science`, `main_subject` is `science` |
| `topics` | `key2`-`key4` from broad to narrow: letter case and known typos corrected, `Other X` becomes `X`, repeats dropped | `Biology, Other Biology, Evolution` → `Biology, Evolution` |
| `book_title_en`, `book_title_np` | `textbooks.dn` and `ndn` of the chapter's book; chapters only | `Grade 10 Science` |
| `chapter_no`, `lesson_no` | from the chapter id; chapters only | `10S04` → 4; `5SS07.03` → 7 and 3 |
| `content_source` | `activities.src` | `PhET` |

`key1` = `Mathematics` means the textbook subject `math`, and `Language` means `english` or `nepali`. Before 2026-12-28
the first pair raised `chapter_key1_differs_from_textbook_subject` on 296 maths pages. The code now remains only on
10S08 "Pressure", a chapter of the science book whose `key1` is `Math`.

Known limits, on the 130 item editions of the 2026-12-28 runs: 43 PDFs have no Nepali title, 38 chapter editions and
1 PDF have no topics (their keys are empty), and the Grade 5 Social Studies book has no English title.

Checked on 2026-11-27 with chapter 10S04 and its 2 linked PDFs:

- 10S04 got grade 10 from its id. The gene-expression guide got 9-10 from `cl_lo`/`cl_hi`. The natural-selection
  guide stores `0`/`0`, so it got 9-11 from its linked chapters (`linked_chapters`).
- 10S04's footer numbers voted for offset 4 (4 votes against 1): PDF pages 77-114 are printed pages 73-110. On all
  38 pages this matches the page number in the transcript. The PhET guides have no page numbers and get `none`.

## Why an item was skipped or failed

| Reason | Status | Meaning |
|---|---|---|
| `no_page_range` | skipped | `chapters.pn` or `len` is empty or not a positive number. |
| `no_english_textbook` | skipped | The textbook has no English file (`fn`). |
| `language_not_in_scope` | skipped | The item isn't English. |
| `type_not_in_scope` | skipped | The item isn't a chapter, `pdf` or `worksheet`. |
| `chapter_activity_not_found` | failed | No chapter activity has that `--ch-id`. |
| `activity_not_found` | failed | No activity has that `--activity-id`. |
| `bad_chapter_id` | failed | The chapter id doesn't match Looma's pattern. |
| `textbook_not_found` | failed | No textbook record for the chapter. |
| `textbook_record_incomplete` | failed | The textbook record lacks a field it needs. |
| `chapter_not_found` | failed | No `chapters` document for the chapter. |
| `no_file_name` | failed | The activity has no `fn`. |
| `path_outside_content_dir` | failed | The stored path escapes the content folder. |
| `missing_file` | failed | The PDF isn't in the content folder. |
| `unreadable_file` | failed | The path is a folder or can't be read. |
| `unreadable_pdf` | failed | PyMuPDF can't open the file, or it has no pages. |
| `damaged_pdf` | failed | PyMuPDF had to repair the file, so its text may be incomplete. |
| `page_range_out_of_bounds` | failed | The chapter's page range is outside the file. |
| `chapter_file_page_count` | failed | The single-chapter PDF has another page count than `chapters.len`/`nlen`. |

Skipped reasons are facts about the data. Failed reasons need someone to fix the data or the content folder.
