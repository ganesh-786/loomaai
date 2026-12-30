# Experiment: does every topic of a chapter get 1 to 4 fitting resources, on the topic's own pages?

For developers and reviewers of the chapter resources prototype: what was tried, what it gave, and what is not known.

Last verified: 2026-12-27 at `213ef222`.

| | |
|---|---|
| Date | 2026-12-27 |
| Status | done: all gates are met, two of them exactly at the limit. People have not reviewed anything yet |
| Owner | TEJ team |
| Informs | no decision yet |
| Code | `appai/cli/match_chapters.py` and `appai/cli/chapter_outline.py` on `feat/p5-28-chapter-match`, not committed yet |

- **What:** four ways to give the topics of a chapter their resources, with two small language models.
- **How:** Grade 10 Science, 19 chapters, 184 topics, 4,448 library items, development machine, offline.
- **Why:** comparing an item with a topic's pages **and** its name puts fitting cards on 15 of 48 test topics instead of
  10, and 80% of its cards fit instead of 47%. An AI model judged this from titles, not a teacher.

Sections 1 to 4 were written before the first run and have not changed since.

## 1. Question and hypothesis
The first set gives every chapter its 10 best resources ([record](2026-12-26-chapter-match.md)). They pile up: all 19
chapters have three or more on one page, and only 95 of 461 pages have one. In Heredity 4 of 12 topics have a resource,
while the library holds titles such as "Punnett Square Fun" that were not picked.

A class works on one topic at a time. So: does a choice **per topic** put fitting resources on more topics, without
more wrong ones? Expected: yes, because an item competes with others on the same topic instead of the whole chapter.

A second question, for the check question after a video: can code read the book's own multiple-choice questions in both
editions, and are an AI model's answers steady enough to offer to a reviewer?

## 2. Options under test
| Option | How a resource gets its topic |
|---|---|
| A, today's set | the 10 per chapter of `science-10-v1.csv`, each under the topic of its page, at most 4 per topic |
| B, deeper list | the same chapter score, but every candidate goes to the topic of its best page; best 4 per topic above a cutoff |
| C, topic score | the item is compared with the topic's own pages; best 4 per topic above a cutoff |
| D, topic score and name | as C, and the topic's name counts as much as its pages |

Models, both already used for set A: `Horizon-Labs/multilingual-embedding-small` at `4537dda1` (int8) for the candidates,
`onnx-community/embeddinggemma-2-ONNX` at `daa72c51` (int8) for the order. Both Apache-2.0.

```text
 X = mean similarity of the 3 closest chunks          A, B: chunks of the chapter    C, D: chunks of the topic
 H = mean X of the item's 5 best chapters             an item close to every chapter loses
 S = 2 X - H                                          an item is used once per chapter, in its best topic
```

## 3. Setup
- Hardware: laptop, AMD Ryzen 5 7535HS, 6.6 GB memory for Docker. **All speed and memory figures are not Box numbers.**
- Software: image `loomaai:latest` (`sha256:c35508e2`), Python 3.12.
- Data: local `looma-db`, only read; chunks and vectors of corpus v2 (`corpus-v2-pdf-c6`), as in set A; page text of
  `2026-12-26_pdf-ingest_corpus-v4-page-reading` for topics, page numbers and questions.
- Topic list: `eval/chapter-outlines/science-10-v1/topics.csv`. An AI model (`claude-opus-5-6`) wrote it from the
  headings of both editions. No person has checked it yet.
- Chapters: the cutoff is chosen on 10S03, 10S04 and 10S05 and then used unchanged on 10S02, 10S13, 10S15 and 10S19.
  10S04 was known from earlier work, so it is a tuning chapter; the other six were drawn with seed 20261227.

## 4. Metrics and gate
Judging: for every topic of the seven chapters, the cards of all options are put together, shuffled, and shown to the AI
model without the option or the score. It answers from the title, the kind and the subject path: **fits** (a teacher would
show it for this topic), **partly** (the chapter, but another topic), **no**. This is a reading of titles by an AI
model, not a person's judgment, so it can rank the options but not prove quality.

| Gate | Target, on the four test chapters unless it says otherwise |
|---|---|
| T1 right cards | at least 70% of the cards fit, and not fewer than with A |
| T2 useful topics | topics with at least one fitting card: at least 1.5 times as many as with A |
| T3 no pile-up | whole book: at most 4 cards per topic, no item twice in a chapter |
| T4 review load | whole book: at most 400 suggestions |
| T5 known gaps | 10S04: at least 4 of the 6 titles that A missed ("Punnett Square Fun", "Sex-Linked Traits", "Chromosomes, Chromatids", "Gregor Mendel", "What Is GMO?", "What Could GMO Do?") |
| Q1 questions read | whole book: at least 95% of the multiple-choice questions have four options in both editions |
| Q2 steady answers | whole book: the English and the Nepali questions are answered in two separate passes; at least 95% name the same option |
| L1 topic list | whole book: every topic name and key word is found by code on its start page, in both editions, or is listed here |

A gate that fails is reported as failed. Q2 shows that the model agrees with itself, not that it is right: a person
confirms every answer before a class can see it.

## 5. Results

### Cards that fit
419 pairs of topic and item were judged. The cutoffs (B 0.82, C 0.78, D 0.88) and the choice of D were fixed on the
tuning chapters. Then the test chapters were opened, once.

| Chapters | Option | Cards | Fit | Share (95% interval) | Topics with a fitting card |
|---|---|---|---|---|---|
| tuning, 31 topics | A | 28 | 18 | 64% (46 to 79) | 8 |
| | B | 45 | 32 | 71% (57 to 82) | 15 |
| | C | 55 | 40 | 73% (60 to 83) | 19 |
| | **D** | 53 | 46 | 87% (75 to 93) | 20 |
| test, 48 topics | A | 36 | 17 | 47% (32 to 63) | 10 |
| | B | 23 | 18 | 78% (58 to 90) | 12 |
| | C | 44 | 32 | 73% (58 to 84) | 16 |
| | **D** | 35 | 28 | 80% (64 to 90) | 15 |

### Gates, option D
| Gate | Result | Met |
|---|---|---|
| T1 right cards | 28 of 35 fit (80%); A has 17 | yes |
| T2 useful topics | 15 against 10 | yes, exactly at the limit |
| T3 no pile-up | at most 4 cards per topic, no item twice in a chapter | yes |
| T4 review load | 224 suggestions | yes |
| T5 known gaps | 4 of 6 found; "What Is GMO?" and "What Could GMO Do?" are still missing | yes, exactly at the limit |
| Q1 questions read | 139 of 139 | yes |
| Q2 steady answers | 135 of 139 (97.1%) | yes |
| L1 topic list | 184 topics, 20 exercises and 88 key words found in both editions, none open | yes |

B misses T2 (12 topics, 15 needed). C misses T5 (2 of 6).

### The new set and the old one
| Whole book | A: `science-10-v1` | D: `science-10-v2` |
|---|---|---|
| suggestions | 190 | 224, of which 105 are also in v1 |
| topics with a card, of 184 | 78 | 97 |
| Heredity: topics with a card, of 14 (the plan counted 12) | 4 | 9 |
| pages with a card, of 461 | 95 | 110 |
| most cards on one page | 9 | 4 |
| cards per chapter | 10 | 1 to 30. Fewer than 5 in 10S01 (1), 10S13 (1) and 10S19 (4) |
| kinds | 124 videos, 55 web pages, 11 PDFs | 126 videos, 88 web pages, 10 PDFs |
| languages | 182 English, 5 both, 3 Nepali | 218 English, 5 both, 1 Nepali |
| grade: fits / 1 or 2 away / further away / not set in Looma | 53 / 41 / 6 / 90 | 61 / 37 / 4 / 122 |

### Where the wrong cards are
| Option D, all seven chapters | Cards | Fits | Partly | No |
|---|---|---|---|---|
| web pages | 38 | 35 | 1 | 2 |
| videos | 46 | 35 | 8 | 3 |
| PDFs | 4 | 4 | 0 | 0 |

| Chapter | 10S02 | 10S03 | 10S04 | 10S05 | 10S13 | 10S15 | 10S19 |
|---|---|---|---|---|---|---|---|
| fit / cards | 18 / 18 | 4 / 5 | 15 / 18 | 27 / 30 | 1 / 1 | **5 / 12** | 4 / 4 |

### Questions of the book
| Measure | Result |
|---|---|
| multiple-choice questions, both editions | 139, 12 of them about a picture |
| the right option has another number in the other edition | 11 |
| one edition has no right option (a mistake in the book) | 4: English 10S05-135-6, 10S06-163-9, 10S17-424-3; Nepali 10S10-293-6 |
| page that explains the answer, found by code | right for 93 of 139 (67%). The AI model read the pages and corrected the others |
| that page has another number in the other edition | 13 of 136; for 3 questions no page explains the answer |

### Mistakes in the printed books
Found by the AI model while it read the pages. The pictures and tables (pages 136, 164, 220) were looked at a second
time; the other questions were compared in `questions.csv`, the page order in `pages.csv`. A person should check each one
in the printed book before it is reported. Reviewers see the notes about questions after they save (`answers.csv`, `note`).

| Page | English edition | Nepali edition |
|---|---|---|
| 135, question 4 | asks for the chambers of the heart | asks for its valves |
| 136, question 6 | blood table: antigen D "not seen", so no option fits | "seen", so AB positive fits |
| 164, question 9 | asks about "the given picture", but prints none | shows dry, cracked ground |
| 220, question 6 | option 2: the upthrust gets "lesser" | option 2: it increases |
| 220, question 8 | the balance goes from 4 N to 1 N, but the pan shows 4 N | the balance stays at 4 N, but the pan shows 3 N |
| 294, question 6 | option 4: endoscope, mirage, optical fibre | option 4 has spectacles instead of mirage, so no option fits |
| 424, question 3 | asks for the "primary step of purifying metal"; no option clearly fits | asks for the process that purifies the ore |
| 424, question 4 | asks about roasting | asks about calcination |
| 381 to 394, chapter 15 | the PDF has pages 390 to 394 before 382 to 389 | in order |

### Speed, not Box numbers
| Measure | Result |
|---|---|
| suggestions for the book | 7 s with stored item vectors; before that, 131 s once for 716 new items (8 threads) |
| page numbers and questions | 3 s; 25 s with the step that finds the explaining pages |
| class view: list of chapters / one chapter | p50 2 ms / 6 to 9 ms (17 to 33 KB) |
| class view: draw a page at 1600 px, n = 18 | p50 240 ms, highest 319 ms |
| review page: everything to review | 51 ms (343 KB) |
| server memory | 108 MiB at start, 155 MiB after use |

## 6. Analysis
- **D is not proven better than C.** On the test chapters the intervals overlap, and C has 4 more fitting cards and one
  more topic. D was kept because it was chosen before those chapters were opened, and because it finds "Punnett Square
  Fun" and "Gregor Mendel", which C misses.
- **Chemical Reaction (10S15) is weak: 5 of 12.** Titles from a higher level share words with this book: "Hess's Law and
  Reaction Enthalpy" lands on "Heat and pressure". A title doesn't tell the level, and most items have no grade.
- **The cutoff has a price.** D has 45 fitting cards that A doesn't show, but 9 of A's 35 fitting cards are missing in
  D. 10S13 had 10 cards, of which 3 fit. Now it has one, which fits; "12CS Data Communication" and "Pros and Cons of
  Social Media" fell under the cutoff. At 0.84 the test chapters would have 46 fitting cards instead of 28, but only 56%
  of all cards would fit. This was looked up afterwards, so the cutoff was not changed.
- **The GMO titles** never reach the second model: the small one doesn't put them among the 40 closest items of any topic
  in Heredity. The title is an abbreviation and Looma files them under Earth, Human Impact. Reviewers can't add an item
  on the review page, so they stay missing.
- **87 of 184 topics have no card.** Not known: how often the library has nothing, and how often the title hides it.
- **Seen by eye:** parts of one series take several places ("Magnetism 9", "10" and "11: Electric Motors"), and a few cards
  help nobody ("Template:Periodic table", "Mendelevium").
- **Q2 shows a steady model, not right answers.** The same model answered both editions in one session. The other 4
  questions are those without a right option in one edition.
- **Threats to validity:** one book and one subject; 35 test cards, and the intervals treat the cards of one chapter as
  independent; titles only; the same AI model wrote the topic list, answered the questions and judged the cards. The
  cutoff 0.88 belongs to this book and this model.

## 7. Conclusion
The results support giving reviewers set v2 instead of v1. They don't show that teachers accept the cards or that the
answers are right: that needs the review by people of 224 suggestions, 19 topic lists and 139 questions, by somebody who
reads both languages. If fewer than 70% of the suggestions are approved, look at the rejected ones by kind and chapter
before trying another book. Whether an AI model may judge titles for the next book can be answered then, by comparing its
judgments with the reviewers' answers.

## 8. Artifacts
| Artifact | Location | sha256 |
|---|---|---|
| suggestions | `eval/chapter-links/science-10-v2.csv` | `ca928a89a5668f1f60d3ab84d46e93ac2cff913f9bbebc3106b47fc8f7529fc2` |
| topic list | `eval/chapter-outlines/science-10-v1/topics.csv` | `943004416fd2dee39842876c35831691d8e09fea4cc1a81ddf2a5ba7d6655912` |
| page numbers | `eval/chapter-outlines/science-10-v1/pages.csv` | `03c4cffa799a064422a1942986079f9e0f7a8b4dcaa90f740bc07b0de8eff21e` |
| questions | `eval/chapter-outlines/science-10-v1/questions.csv` | `c9849ff09661a2dbf2d2446b147df149f5ebb873c731306fd15bcd6d68f61051` |
| suggested answers | `eval/chapter-outlines/science-10-v1/answers.csv` | `6be1c450e031559256ed8e1630bb33883bafce64ff14a7778566fab195933c82` |
| the 419 judgments | `data/chapter-links/judgments/2026-12-27_topic-match.csv` (not in Git) | `7486ca494a0f988612f90f83e1924444bc75a9fb47353af0593f3e6f5e8465e0` |
| the old set, unchanged | `eval/chapter-links/science-10-v1.csv` | `c428073fdb4a3d28caae201493ac4aaa847bec8f07420605d72c91648fa2fe0d` |

To reproduce the suggestions, page numbers and questions, run the commands in
[chapter-matching.md](../chapter-matching.md#make-suggestions-for-a-book) with `--run-id 2026-12-27_chapter-match_10S` and
`--run-id 2026-12-27_outline_10S`. The final code gave the same files, byte for byte. `--score topic` and
`--score chapter` give options C and B. The topic list, the answers and the judgments come from an AI model and can't be
made again exactly.
