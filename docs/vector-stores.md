# Comparing vector databases

For developers who want to test Zvec, LanceDB and SQLite against Qdrant. After reading this, you can load the same
chunks into each database and score them with the same questions.

**This is test code on the branch `experiment/vector-db-comparison`. Don't merge it into `main`.** After the
comparison, only the chosen database goes to `main`, in its own pull request.

Last verified: 2027-01-01

```text
                                            ┌─► qdrant      server
embedding run ─► index_chunks --store ... ──┼─► zvec        folder
golden set    ─► eval_golden  --store ... ──┼─► lancedb     folder
                                            └─► sqlite-vec  folder
```

So far the comparison is semantic search only. Hybrid search is the next step on this branch.

## Set up

From the Looma-AI folder, after `make setup-host`:

```bash
env/bin/pip install -r requirements-vector-stores.txt
```

Zvec, LanceDB and SQLite need no server. Each keeps its data in `.data/vector-stores/<store>` (gitignored); `--url` picks
another folder. Qdrant is set up as in [qdrant.md](qdrant.md).

You also need two things that are not in git. Ask the team for them, so that everybody compares the same data:

- the embedding runs (one folder per run, with `chunks.jsonl`, `vectors.npy` and `manifest.json`)
- the models folder (one folder per model)

## Run the comparison

1. Load every run into each database:

   ```bash
   env/bin/python -m appai.cli.index_chunks --vectors <run> --store zvec --write
   ```

2. Ask the golden questions:

   ```bash
   env/bin/python -m appai.cli.eval_golden eval/golden/golden-v2.csv --store zvec \
     --models-dir <models folder> --models e5-small mpnet --out <results folder>
   ```

3. Do the same with `--store lancedb`, `--store sqlite-vec` and `--store qdrant`, then compare the `summary.md` files.
   What the numbers mean is in [golden-eval.md](golden-eval.md).

To check the code itself: `env/bin/python -m unittest tests.common.test_stores`. A database whose package is missing is
skipped.

## Checked results (semantic search, dev machine)

E5-small and mpnet, 1,569 chunks (English videos, English and Nepali PDFs), 160 golden questions.

- **Golden questions:** the per-question results are the same in all four databases.
- **1,080 other searches** with filters, cutoffs and more chunks per item, checked against an exact calculation: Zvec,
  LanceDB and SQLite were right in all of them. In 4 of them, Qdrant left out the last one or two
  items (place 8 or lower).
- **10,000 chunks:** the three were still exact.

Speed and memory are not compared yet. That needs a Looma Box.

## Good to know

- **Zvec:** one program can write a collection, or several can read it, but not both at once. Stop a search before
  loading data. Its own grouping sometimes missed a closer chunk, so `folder.py` groups the results.
- **LanceDB:** keeps old versions of a table for 7 days, so the folder grows when the same run is loaded many times.
- **SQLite:** compares every vector, so its search time grows with the number of chunks.
- `text` can't be used as a filter in these three.
