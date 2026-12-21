# Experiment: Does limiting the public Search demo to the Heredity resources stop off-topic questions from matching garbled text?

For: developers who publish or review the public Search demo. Covers the 2026-12-08 scope change (Heredity, chapter
10S04, resources only) and what was and was not measured.
Last verified: 2026-12-21 at `feat/p5-22-search-eval-consolidated` (written after the change, from the code and its
tests; no run was recorded on 2026-12-08).

| | |
|---|---|
| Date | 2026-12-08 |
| Status | done (scope change); no scored run recorded |
| Owner | Ganesh (TEJ) |
| Informs | no decision yet |
| Code | `appai/cli/publish_index.py` (`--items`), `appai/web/heredity-items.json` |

## 1. Question and hypothesis
Symbol-only questions such as "2+1" matched garbled OCR text from chapters outside Heredity. Hypothesis: if the demo's
Qdrant Cloud index holds only the Heredity resources, those questions stop matching that text.

## 2. Options under test
| Option | Exact id and version | License | Size on disk | Notes |
|---|---|---|---|---|
| Full index | every point of the model's collections | n/a | n/a | the 2026-12-07 publish |
| Heredity only | the 3 PDFs and 13 videos in `appai/web/heredity-items.json` | n/a | n/a | `--items` |

## 3. Setup
`python -m appai.cli.publish_index --source-url ... --items appai/web/heredity-items.json` copies only the listed
items. A listed id missing from the source, or a title that differs, stops the run before anything is written.

## 4. Metrics and gate (fixed before running)
Not fixed before the change. This is the gap this record admits.

## 5. Results
Not recorded. What is verified: the `--items` tests in `tests/cli/test_publish_index.py` (see `docs/testing.md`).
Not verified: whether the live demo was republished with `--items`, and how "2+1" and other off-topic questions rank
on it.

## 6. Analysis
None without a run.

## 7. Conclusion
The scope change is in the code. Its effect on off-topic questions is unmeasured. Next step: run the off-topic
questions of golden set v2 against the Heredity-only index and the full index, with the gate fixed first.

## 8. Artifacts
| Artifact | Location | sha256 | Size |
|---|---|---|---|
| Items file | `appai/web/heredity-items.json` | in Git | 1.4 KB |
