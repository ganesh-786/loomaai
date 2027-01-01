# Golden set evaluation

Runs a fixed list of questions through search with each model and writes a folder of scores. Use it to compare models
and to choose each model's minimum score (cutoff) from numbers. With reviewed labels it also ranks the models and
Looma's current title search (Baseline 0) by nDCG@10 and related metrics, and reports HitRate, Precision, Recall
and F1 at 5 and 10, with the uncertainty shown.

For developers and reviewers of Looma's semantic search.

Last verified: 2026-12-08 on `11cb3f30` plus the changes of `test/p5-18-retrieval-metrics`: unit tests only (449
passed, 0 failed, 37 skipped); no labelled run yet. Earlier: 2026-12-02 pre-label run of 5 models with `--kinds pdf`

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
compare models when some have only PDF collections), `--top-k 10` (results kept per question and kind), `--store`
(vector database, default `qdrant`; others in [vector-stores.md](vector-stores.md)), `--url` (its address, default
`QDRANT_URL` or `http://localhost:46333`; a folder for the others), `--cutoff` (below). Keep results outside the repo.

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
| `run.json` | golden set hash, models, database (`store`: name, address without user name, password or query, collections and sizes), code commit; labels hash, reference, regex settings, search times |
| `labelled_per_query.jsonl` | with `--labels`: per system and question, the first 10 results with their grades and the metrics (`ndcg@10`, `recall@5/10`, `mrr@10`, `success@1`, `unjudged@10`, `hitrate@5/10`, `precision@5/10`, `f1@5/10`) |
| `regex_results.csv` | with `--regex-baseline` and no labels: Looma's title-search results per question |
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
- Retrieval metrics at K=5 and K=10 (section 5, "Retrieval metrics at K=5 and K=10"; definitions approved
  2026-12-08). Scored per resource, not per chunk; grade 1 or 2 is relevant; off-topic questions are left out (they
  have no relevant item; their rejection is in sections 1 and 3):

  | Metric | Per question | Code |
  |---|---|---|
  | HitRate@K | 1 if a relevant result is in the first K, else 0 | `rank_metrics.success_at_k` |
  | Precision@K | relevant results in the first K ÷ K | `rank_metrics.precision_at_k` |
  | Recall@K | relevant results in the first K ÷ all relevant items of the question | `rank_metrics.recall_at_k` |
  | F1@K | 2PR / (P + R), 0 when P and R are both 0 | `rank_metrics.f1_at_k` |

  Each cell is the mean over the questions of its row (model × language × question type, and "all"), with n and a
  95% bootstrap interval of the mean (10,000 resamples, seed 0, `rank_metrics.mean_ci`).
- Precision@K always divides by K, also when fewer than K results come back, so a short list is not rewarded. It is
  capped by the number of relevant items: a question with 2 relevant items scores at most 0.20 at K=10. With 34 items
  in the test index, read Precision@K next to Recall@K, never alone.
- Each system is compared with the reference on the same questions: mean nDCG@10 difference, a 95% bootstrap
  interval (10,000 resamples, seed 0) and an exact sign test. An interval containing 0 is reported as *no difference
  shown*, not as a win.
- Baseline 0 reproduces `looma-database-utilities.php:1022-1121` for the default search form: the whole text as one
  case-insensitive regex on `dn` or `ndn`, chapters and quizzes left out, sorted by title. Looma's search never returns
  a textbook chapter (`ft` chapter), so a chapter labelled 2 is always missed by the baseline.
- Search times are from the machine the run was on: not Box numbers.

## Limits

- Chapter-level only: it checks the chapter, not the exact page or video.
- With one chapter in the index, no result can be from a wrong chapter; *top1 wrong* becomes useful once more chapters
  are indexed.
- Page-level scoring (`pages` in the labels) is stored but not scored yet: results carry no page numbers here.
- About 30 answerable questions per language: only large differences between models can be shown.
- Every metric is split by the golden set's `lang` column, so Nepali is scored once a Nepali golden set and its
  reviewed labels exist. Neither exists yet: today only English is scored.
