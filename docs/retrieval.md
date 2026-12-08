# Searching the stored chunks

Finds the stored chunks closest in meaning to a question. It uses dense search, a minimum score and grouping by video.

## Before you start

- Qdrant is running and the chunks are stored: [qdrant.md](qdrant.md)
- You have the model folder the chunks were embedded with

## Run it

From the Looma-AI folder (replace `<model folder>`):

```bash
env/bin/python -m appai.cli.search_chunks "what is a Punnett square" --profile e5-small --model-dir <model folder>
```

For mpnet, use `--profile mpnet` and its folder.

| Option | Default | Meaning |
|---|---|---|
| `--min-score` | see below | Cutoff; `-1` turns it off |
| `--items` | 5 | Most videos or PDFs |
| `--chunks-per-item` | 2 | Most chunks of each |
| `--lang`, `--ch-id` | any | Only this language or chapter |
| `--kind` | `video` | `video` or `pdf` |

## Test it

Change the question in the command above:

| Question | Expected |
|---|---|
| `what is a Punnett square` | "Punnett Square Fun" first |
| `why are identical twins different` | "What Is Epigenetics" first |
| `capital city of Nepal` | `No result reached the minimum score.` |

Output (shortened):

```text
1. What Is Epigenetics (score 0.889, item 5840bcc0...)      video, best score, Looma id
   [0.889] chunk 1 of 7: Here's a conundrum. Identical...   chunk score, chunk number, start of the text
```

The score shows closeness in meaning. It is not a percentage.

## Starting cutoffs

| Model | Cutoff |
|---|---|
| `mpnet` | 0.40 |
| `e5-small` | 0.84 |
| `embeddinggemma-2` | 0.69 |

These are only starting values. We will test and adjust them, and document the final cutoffs later in a separate doc.
With e5-small, some off-topic questions still pass 0.84 (for example, `how do magnets work`), and a few heredity
questions get no result (for example, `what is Hardy Weinberg`).
