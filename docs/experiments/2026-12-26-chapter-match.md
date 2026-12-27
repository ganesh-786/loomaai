# Experiment: can Looma suggest 5 to 10 fitting resources per chapter, each at the right page?

For developers and reviewers of the chapter resources prototype: what was tried, what it gave, and what is not known.

Last verified: 2026-12-26 at `96e2052d` plus files that were not committed in that form. The set they made is in Git as
`eval/chapter-links/science-10-v1.csv`; the code in Git is the newer version ([topics, 2026-12-27](2026-12-27-topic-match.md)).

| | |
|---|---|
| Date | 2026-12-26 |
| Status | running: the suggestions are made, the review by people is still to come |
| Owner | TEJ team |
| Informs | no decision yet |
| Code | `appai/cli/match_chapters.py` on `feat/p5-28-chapter-match`, not committed yet |

- **What:** match the library's titles and subject keys to a textbook's chapters with two small language models.
- **How:** Grade 10 Science, 19 chapters, 4,448 library items of that subject, development machine, offline.
- **Why:** every chapter got 10 suggestions and 38 of 40 checked pages were right, but two of three pre-set targets
  failed and no person has reviewed the resources yet.

## 1. Question and hypothesis
1,630 of Looma's 1,844 chapters have fewer than five linked PDFs, videos and web pages, while the library holds about
12,000 usable ones. Can suggestions made from titles and subject keys alone give each chapter 5 to 10 resources that a
teacher would accept? Most library items have no other text in Looma.

## 2. Options under test
| Option | Exact id and version | License | Role |
|---|---|---|---|
| Horizon small int8 | `Horizon-Labs/multilingual-embedding-small` at `4537dda1` | Apache-2.0 | finds 25 candidates per chapter and view |
| EmbeddingGemma 2 int8 | `onnx-community/embeddinggemma-2-ONNX` at `daa72c51` | Apache-2.0 | puts the candidates in order, finds the page |
| Looma's key rule of 2020 | `looma-activities.php`, removed later | n/a | baseline |
| Strict grade filter | `cl_lo` equal to the chapter's grade, as in the old linker | n/a | baseline |

## 3. Setup
- Hardware: laptop, AMD Ryzen 5 7535HS, 6.6 GB memory for Docker. **All speed and memory figures are not Box numbers.**
- Software: image `loomaai:latest` (`sha256:c35508e2`), Python 3.12, PyMuPDF 1.24.13, tornado 6.6.1.
- Data: local `looma-db`, only read; chapter chunks and vectors of corpus v2 (`corpus-v2-pdf-c6`).
- To reproduce: the command in [chapter-matching.md](../chapter-matching.md#make-suggestions-for-a-book) with
  `--set <new file>.csv --write`, then compare the sha256 in section 8.

How a pair is scored:
```text
X = mean similarity of the 3 chapter chunks closest to the item      one passing mention is not enough
S = 2 X - mean X of the item's 5 best chapters                       an item close to every chapter loses
page = closest chunk that is not part of an exercise                 exercises name every topic
```

## 4. Metrics and gate
Set before the first run of the probe, on the 13 chapters with hand-made links, which were hidden from every method:
- **P1, titles are enough:** in at least 80% of the chapters a hidden link is among the first 10 (Hit@10), and capped
  recall@10 is at least twice that of Looma's key rule. Capped recall@10 = hidden links in the first 10, divided by
  the smaller of 10 and the number of links.
- **P2, Nepali books work:** capped recall@10 with the Nepali text is at least 0.80 of the English one.
- **P3, the text of the items is worth getting:** it puts the right chapter first at least 0.10 more often than titles.

Set before the review by people, on the 190 suggestions:
- At least 70% approved.
- At least 15 of 19 chapters with 5 or more approved resources.
- The right page in at least 80% of the answers on fitting resources.
- A person in the back row of a classroom can read the card titles.

## 5. Results

### Probe: finding hidden hand-made links (n = 13 chapters, 4,438 items)
| Method | Hit@10 | Capped recall@10 |
|---|---|---|
| Looma's key rule of 2020, with its grade check | 0.15 | 0.06 |
| Horizon, best variant | 0.62 | 0.19 to 0.21 |
| Horizon shortlist, then EmbeddingGemma 2 (used here) | 0.54 | 0.24 |

| Gate | Result |
|---|---|
| P1 | **failed**: Hit@10 0.54 to 0.62, target 0.80. The second half, twice the key rule's recall, was met (0.24 against 0.06) |
| P2 | met: Nepali 0.48, English 0.51, on a sample of 1,180 items |
| P3 | **failed**: title 0.77, text 0.74, both 0.79 (39 PDFs). So no files need to be downloaded to make suggestions |

P1 undercounts, because the hand-made links are incomplete: only 30 of the 190 suggestions are already linked in Looma,
and a good new one counts as wrong. That is a reason to ask people, not a reason to call P1 passed.

### Grades
| Measure | Result |
|---|---|
| library items with a grade | 18% |
| hand-made links a strict grade filter would hide | 596 of 3,209 (18.6%); Grade 10 Science 103 of 191 |
| hand-made links the old linker's rule would keep, Grade 10 Science | 4 of 191 |
| grade of the 190 suggestions | fits 53, unknown 90, up to 2 grades away 41, further away 6 |

So the grade is shown to the reviewer and not used as a filter.

### Suggestions (run `2026-12-26_chapter-match_10S`)
| Measure | Result |
|---|---|
| chapters with 10 suggestions | 19 of 19 |
| kinds | 124 videos, 55 web pages, 11 PDFs; 187 different items |
| languages | 182 English, 5 both, 3 Nepali |
| pages of the book with a resource | 95 of 461 |
| resources that fit | **not known.** An AI model read the titles of 180 of the 190: 118 fit, 32 partly, 30 don't. Not a person's judgment |
| page right | 38 of 40 random pairs, read by the developer, not by a teacher |
| time | 144 s; 2 s when the item vectors are cached |

### Page (serving)
| Measure | Result, not Box numbers |
|---|---|
| draw a page at 1600 px, n = 92 each | English p50 225 ms, p95 243 ms; Nepali p50 189 ms, p95 199 ms |
| the same page again | 1.7 ms |
| list of a chapter's resources | 3 to 4 ms |
| memory | 130 MB at start, 196 MB after 184 pages, highest 220 MB |

## 6. Analysis
- **Repeat problem found and fixed: exercises.** At first many resources landed on exercise pages, because an exercise
  names every topic of its section. Leaving exercise text out moved them to the page that teaches the topic.
- **The two wrong pages:** "What happens during a heart attack" (10S05, page 11) and "Methanol" (10S18, page 2). In 10S18
  the ten resources share only 2 pages.
- **Memory problem found and fixed:** the PDF library keeps everything it has drawn, 448 MB after 252 pages. Emptying it
  after every page keeps 252 pages at 128 MB in a test without the server, at the same speed.
- **Threats to validity:** 13 chapters are few, so the probe shows a direction only; one book and one subject; titles only; the AI reading and the page check were not done by
  teachers; the rules for exercises use this book's phrases.
- Nepali resources are rare. For Grade 5 Social Studies, 78 of 5,552 candidates are in Nepali or both languages
  and fit the grade, so 5 to 10 per chapter is not realistic there.

## 7. Conclusion
The results support a review by people of the 190 suggestions. They don't show yet that teachers accept them. If fewer
than 70% are approved, the next step is to look at the rejected ones by kind and grade before trying another book.
Who approves for a class, and whether grade should ever hide a resource, are open questions for Skip.

## 8. Artifacts
| Artifact | Location | sha256 |
|---|---|---|
| suggestions | `eval/chapter-links/science-10-v1.csv` | `c428073fdb4a3d28caae201493ac4aaa847bec8f07420605d72c91648fa2fe0d` |
| Horizon vectors | `data/vectors/2026-12-10_vectors_corpus-v2-pdf-c6_horizon-mml-small-int8` (not in Git) | `33831af8` |
| EmbeddingGemma 2 vectors | `data/vectors/2026-12-09_vectors_corpus-v2-pdf-c6_embeddinggemma-2-int8` (not in Git) | `7bf9f277` |
| probe scripts, AI reading of the titles | not kept, so the probe can't be run again from this repository | n/a |
