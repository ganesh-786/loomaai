# Golden set evaluation

Runs a fixed list of questions through search with each model and writes a folder of scores. Use it to compare models
and to choose each model's minimum score (cutoff) from numbers. With reviewed labels it also ranks the models and
Looma's current title search (Baseline 0) by nDCG@10 and related metrics, with the uncertainty shown.

For developers and reviewers of Looma's semantic search.

Last verified: 2026-12-02 on `013b41a6` plus the changes of `test/p5-13-golden-eval`: pre-label run of 5 models with `--kinds pdf`; no labelled run yet

The English golden set for chapter 10S04 Heredity is `eval/golden/heredity-10S04-en-v1.csv` (38 questions: 10
keyword, 10 textbook, 10 student, 8 off-topic).

## Golden set file

A CSV, UTF-8, one row per question and language:

```csv
id,type,lang,query,expect_ch
K01,keyword,en,Heredity,10S04
K01,keyword,ne,वंशानुक्रम,10S04
N01,offtopic,en,How do planets cook rice?,
```

| Column | Meaning |
|---|---|
| `id` | question id; the same id in two languages is the same question |
| `type` | `keyword`, `textbook`, `student` or `offtopic` |
| `lang` | `en`, `ne`, ... |
| `query` | the question |
| `expect_ch` | chapter the answer should come from (such as `10S04`); empty for `offtopic` |

## Run it

From the Looma-AI folder, with Qdrant running and the chunks stored:

```bash
env/bin/python -m appai.cli.eval_golden <golden.csv> --models-dir <models folder> --out <results folder>
```

Options: `--models mpnet e5-small` (default: every model with its files in `--models-dir` and a collection in Qdrant;
unlike search, a model needs no cutoff to be scored), `--kinds pdf` (kinds searched, default `video pdf`; use it to
compare models when some have only PDF collections), `--top-k 10` (results kept per question and kind), `--url`
(Qdrant, default `QDRANT_URL` or `http://localhost:46333`), `--cutoff` (below). Keep results outside the repo.

Each question is searched once with no cutoff, so every cutoff can be scored from the saved scores.

### Testing other cutoffs

`--cutoff MODEL=SCORE` tests a cutoff for every language, `--cutoff MODEL:LANG=SCORE` for one language (the `lang`
column). Repeat it as needed. It changes this run's results only, not search or the profiles:

```bash
env/bin/python -m appai.cli.eval_golden <golden.csv> --models-dir <models folder> --out <results folder> \
  --cutoff e5-small=0.84 --cutoff e5-small:ne=0.82 --cutoff mpnet=0.35
```

The summary and `run.json` list the cutoffs used.

### Ranking against reviewed labels, and Baseline 0

```bash
env/bin/python -m appai.cli.eval_golden eval/golden/heredity-10S04-en-v1.csv --models-dir <models folder> \
  --out <results folder> --labels <labels.jsonl> --labels-sha256 <frozen hash> --regex-baseline --reference e5-small
```

| Option | Default | Meaning |
|---|---|---|
| `--labels` | none | reviewed relevance labels (format below); adds section 5 and `labelled_per_query.jsonl` |
| `--labels-sha256` | none | the hash recorded when the labels were frozen; a changed file is refused (exit 2) |
| `--reference` | first model | the model every other system is compared with |
| `--regex-baseline` | off | also run Looma's current title search on the same questions (read-only) |
| `--mongo-uri`, `--mongo-db` | `MONGO_URI` or `mongodb://localhost:47017`, `looma` | the database for `--regex-baseline` |

Use `--top-k 10` or more: the metrics look at the first 10 results.

## Labels file

JSONL, one object per line. Each question of the golden set has one answer row, and each judged item one grade row:

```json
{"id": "K01", "lang": "en", "answer": "answerable"}
{"id": "K01", "lang": "en", "item_id": "66cfa53deffa289e1ea97541", "grade": 2, "pages": [77, 78], "reviewer": "..."}
{"id": "N03", "lang": "en", "answer": "out_of_pilot_scope"}
```

| Field | Meaning |
|---|---|
| `answer` | `answerable`, `no_relevant_source` or `out_of_pilot_scope` (answered elsewhere in Looma, not in the indexed content) |
| `item_id` | Looma `_id` of the activity (the `item_id` stored with the chunks) |
| `grade` | 0 not relevant, 1 related, 2 answers the question |
| `pages` | optional: printed pages of a PDF that answer it |
| `reviewer`, `note`, `title` | optional; not scored |

The file is refused, naming the line, when a key is unknown, a grade is not 0-2, an item or answer appears twice, an
answerable question has no item graded 1 or 2, a not-answerable one has one, or the answer disagrees with the golden
set's `type` (an off-topic question found answerable must be fixed in the CSV first). Items are judged by each
reviewer separately; agreement is Cohen's kappa over the items both judged (`golden_labels.agreement`).

## Output

A new folder per run, `<results folder>/<date>_<time>_<golden set name>/`:

| File | What |
|---|---|
| `summary.md` | read first: rates at each model's default cutoff, by language, kind and question type; score separation; suggested cutoff |
| `per_question.csv` | one row per question and model: pass / fail and the top result |
| `results.csv` | every result kept, with score and chapter match |
| `sweep.csv` | rates at every cutoff from 0.00 to 1.00, per model, kind and language |
| `run.json` | golden set hash, models, Qdrant collections and sizes, code commit; labels hash, reference, regex settings, search times |
| `labelled_per_query.jsonl` | with `--labels`: per system and question, the first 10 results with their grades and the metrics |
| `regex_results.csv` | with `--regex-baseline` and no labels: Looma's title-search results per question |
| `chapter_metrics.csv` | HitRate, Precision, Recall and F1 at K=5 and 10, means per model, K and language (section 7) |
| `chapter_metrics_per_query.csv` | the same four values for every on-topic question |
| `checksums.sha256` | sha256 of every other file; check with `sha256sum -c checksums.sha256` |

The CSV files open in Excel (UTF-8 with BOM, so Nepali shows correctly).

## How results are judged

- On-topic question: a result is right when `expect_ch` is in its `ch_id`. A result with no `ch_id` is
  *unlabelled*: not counted right or wrong, and reported on its own (some videos have no chapter yet).
- Off-topic question: passes when nothing scores above the cutoff.
- *Default cutoff* is the model's own (`min_score` in `embedding_profiles.py`), unless `--cutoff` gives one. A
  candidate model with no cutoff yet shows "none" and every result counts as shown, so it rejects no off-topic
  question; compare candidates on score separation (section 3) or with `--cutoff`.
- The suggested cutoff has the most *top1 right + rejected*: a cutoff that shows a wrong chapter first does not
  score as well as one that shows the right one. It is chosen on the questions it is scored on, so its rates are
  optimistic. Choose it on development questions and report it on others. It is a starting point for a person, not a
  decision.
- With labels (section 5), rankings are taken before any cutoff, videos and PDFs together, and only answerable
  questions are scored. nDCG@10 uses gain 2^grade - 1; Recall@5/10, MRR@10 and Success@1 count grade 1 or 2 as
  relevant. Unlabelled results count as not relevant and are counted in *unjudged*.
- Each system is compared with the reference on the same questions: mean nDCG@10 difference, a 95% bootstrap
  interval (10,000 resamples, seed 0) and an exact sign test. An interval containing 0 is reported as *no difference
  shown*, not as a win.
- Baseline 0 reproduces `looma-database-utilities.php:1022-1121` for the default search form: the whole text as one
  case-insensitive regex on `dn` or `ndn`, chapters and quizzes left out, sorted by title. Looma's search never returns
  a textbook chapter (`ft` chapter), so a chapter labelled 2 is always missed by the baseline.
- Search times are from the machine the run was on: not Box numbers.
- Section 7 (HitRate@K, Precision@K, Recall@K, F1@K, K = 5 and 10, as the Retrieval Testing & Evaluation doc
  defines them) scores the ranking of videos and PDFs together before any cutoff, on-topic questions only. A result is
  relevant when it is from `expect_ch`; one with no chapter counts as not relevant. Recall's denominator is the number
  of indexed items (videos and PDFs searched) with that chapter, read from Qdrant and recorded in `run.json`
  (`relevant_items`). F1 is computed per question, then averaged. With few relevant items, Precision@K is capped:
  with 7, Precision@10 can't pass 0.70. Use `--top-k 10` or more for K = 10.

## Limits

- Chapter-level only: it checks the chapter, not the exact page or video.
- With one chapter in the index, no result can be from a wrong chapter; *top1 wrong* becomes useful once more chapters
  are indexed.
- Page-level scoring (`pages` in the labels) is stored but not scored yet: results carry no page numbers here.
- About 30 answerable questions per language: only large differences between models can be shown.
