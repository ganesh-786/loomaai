# Chapter resources

For developers and reviewers. After reading this, you can start the chapter resources page, review what the computer
suggested, prepare another book, and tell why a class sees or doesn't see something.

Last verified: 2026-12-27 at `213ef222` (`feat/p5-28-chapter-match`), by
running the commands on this page, the unit tests and the browser checks in [How it was checked](#how-it-was-checked).

Status: prototype for one book, Grade 10 Science: 19 chapters, 184 topics, 224 suggested resources, 139 questions.
**Nobody has reviewed them yet.** Looma-II is not changed and nothing is written to MongoDB.

## What it does

```text
 build plane, once per book           people, /review               class view, /
 needs AI models and looma-db         one answer per line           needs no AI, no database, no internet

 library + topics ─► 224 resources ─► tab Resources ─ fits ───────► Choose  1 to 4 large cards for the open topic
 AI model ─────────► 19 topic lists ► tab Topics ──── all right ──► Find    topics and key words, by tapping
 book + AI model ──► 139 questions ─► tab Questions ─ use it ─────► Check   the book's own question, A to D, hands up
 book ─────────────► page numbers ────────────────────────────────► Read    the page number printed in the book
```

A lesson goes Read → Choose → Watch → Check, one thing on the screen at a time, because students in the back row can't
read a book and a list side by side.

## Start it

**New to this, or without the Docker image?** Follow [Run it on your computer](run-chapter-resources.md): Python and two
small packages are enough. The rest of this section uses Docker.

You need Docker with the `loomaai:latest` image, this repository, and Looma's content folder with the two textbooks
the suggestion file names: `textbooks/Class10/Science/Science_10_0016.pdf` and
`textbooks/Class10/Science/Science_10_Nepali_0020.pdf`. The content folder is not in Git. Without the Nepali book the
page works in English only.

From the repository folder:
```bash
export CONTENT=<Looma content folder>
mkdir -p data/chapter-links
docker run --rm --name looma-chapters -p 127.0.0.1:47010:47010 --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD":/work:ro -v "$PWD/data/chapter-links":/decisions \
  -v "$CONTENT":/content:ro -w /work --entrypoint /app/.venv/bin/python loomaai:latest \
  -m appai.web_chapters.server --host 0.0.0.0 --content-dir /content --decisions /decisions --preview --review
```
Expected output:
```text
Class view: http://localhost:47010/   Review: http://localhost:47010/review   Preview: on
chapters=19 topic_lists=19 questions=139 suggestions=224 files_here=0 others_from=https://looma.website/content   Stop with Ctrl+C
```
`files_here` is the number of suggested files in your content folder. **The browser gets the others, including the
card pictures, from looma.website**, so opening the cards uses the internet and that server. On a Looma Box all files
are local. To stay offline, add `--content-url http://localhost:47010/none`: a missing video then says that it can't be
opened, and a missing web page or PDF shows an error in its place.

After you change a file in the repository, restart the server. The browser never mixes old and new files.

| Option | Default | Meaning |
|---|---|---|
| `--content-dir` | `CONTENT_DIR` | Looma's content folder |
| `--content-url` | `CONTENT_BASE_URL`, else `https://looma.website/content` | where the browser gets files that are not in the folder |
| `--set` | `eval/chapter-links/science-10-v2.csv` | suggestion file. The first set, ten per chapter, is `science-10-v1.csv` |
| `--outline` | `eval/chapter-outlines/science-10-v1` | folder with the book's topics, page numbers and questions; `''` for a book without one |
| `--decisions` | `data/chapter-links` | folder for the reviewers' answers |
| `--preview` | off | also show what nobody has reviewed, under a banner and with a "Not reviewed" label |
| `--review` | off | switch on `/review` |
| `--host`, `--port` | `127.0.0.1`, `47010` | where the server listens |
| `--allowed-host` | none | another name people may type in the address bar; repeat it for more names |

## Class view

| Screen | What it shows | Button and keys |
|---|---|---|
| Chapters | every chapter in the English and the Nepali book, and "Continue" for the page that was open last | Chapters |
| Read | the page of the book. A press makes that place larger, the next press goes back. Pages shows all pages small, with the number of resources on each | Page Down, Page Up, arrows, + and - |
| Choose | the resources of the open topic, or of the whole chapter in the order of the book. Four cards fill the screen | Resources or R, then 1 to 4 |
| Watch | one resource at full size. While a video plays, the bars disappear; they come back when the mouse moves | a card |
| Find | the topics with their page and number of resources, up to 16 on a screen, and the key words. A tap opens the page; nothing is typed | Find or F |
| Check | a multiple-choice question of the open topic. First hands up, then "Show the answer", then the page that explains it | Check or C, or "Check question" after a video |

- **Page numbers are the ones printed in the student's book**, in Nepali digits in the Nepali view.
- The language button switches the words **and** the book, and keeps the page number. 171 of the 184 topics start on the
  same page in both editions, the other 13 one page earlier or later. Topics and resources follow the open edition.
- Back and Esc go one step back, to the same page at the same size. A presenter clicker sends Page Down and Page Up, so
  it works too.
- A button is there only when something is behind it. 97 topics have a resource and 87 have a question. When the open
  topic has no resource, the Resources button counts the whole chapter instead.
- A chapter whose topic list nobody has approved works by page: Resources shows those of the open page, and Find is not
  there. With `--preview` an unreviewed list is used too.
- Nothing about a class is stored. The browser remembers only the language, the look and the last page.
- An address opens a screen directly, so a teacher can bookmark it: `#/10S04/90` is page 90 of Heredity. Add `/here`
  (this topic), `/all` (whole chapter), `/find`, `/see/<id>` or `/check/<question id>`.

## Screen rules

The class view is for a projector in a room that is rarely dark, and for the student in the last row. All sizes are
shares of the picture height, not pixels. `tests/web_chapters/test_static.py` checks the sizes and the contrast.

| Rule | Value | Why |
|---|---|---|
| Four text sizes | 6% titles, questions and answers; 4.6% headings, Watch / Read / Explore, page numbers; 3.6% buttons and lists; 2.6% only for the teacher at the board | AVIXA's rule for reading comfortably: farthest viewer = picture height x 200 x share of the height. On a picture 1 m high, 6% can be read from 12 m, 4.6% from 9 m ([DISCAS](https://www.avixa.org/standards/discas-calculators/discas/learn-more-about-display-size)) |
| A text that is too long | gets the next smaller size, after measuring it in the browser | counting letters is wrong for Nepali, and nothing may be cut off |
| Contrast on the wall | at least 3:1 with room light on the picture. Black on white, the best there is, has 3.7:1 there | a projector can't show black darker than the lit wall. Grey text and pale cards, fine on a laptop, disappear: `#767676` on white has 2.5:1 |
| State | never colour alone: the chosen button changes from dark to light, the right answer gets a tick | white and yellow look the same on a pale wall |
| Buttons | at least 8% high, with a picture and a word. Exception: the lines of Find are 6.8% on a 4:3 picture | large enough for a finger, a wand or a shaking hand. The exception keeps 17 of 19 chapters on one Find screen |
| Colours | each has one job and one name in `looma.css`. Yellow marks what is chosen or comes next | a look is a list of names, as in Looma-II's theme files, so either look can move there as one more theme |
| Free edge | 3% on the left | a tilted projector blurs the outermost part |
| Book | shown at 1.15 times the width, so only blank margin is outside | larger letters without sideways scrolling |

How contrast on the wall is calculated: (light of the brighter colour x 350 + 130) / (light of the darker colour x 350 +
130), with the light of a colour from 0 to 1 as in WCAG. 350 lux is a 700-lumen projector on 1 x 2 m, as described by
[NIC Nepal](https://nicnepal.org/project/learning/looma). 130 lux is the middle value of
[29 classrooms in Chennai](https://pmc.ncbi.nlm.nih.gov/articles/PMC6328081). No measurement from Nepal was found.

**Two looks**, chosen in Help and kept in that browser: Calm (navy and white, the default) and Looma Classic (Looma's
yellow bars and font). On four screens at 1280 x 800, yellow covers 1.7% of the picture in Calm and 12.2% in Classic.
Calm asks for the font Mukta, which has English and Nepali letters. It is not in this repository, so a computer without
it shows Nirmala UI or Noto Sans Devanagari.

The 1.15 was measured on all 921 pages of the two Grade 10 Science books: no text or drawing is cut at 1.15 or 1.2, and
1.25 cuts 460 Nepali pages. **Measure it again for every new book** (`TEXT_WIDTH` in `class.js`).

The linked pages were read as search summaries, not in full.

## Review

1. Open `http://localhost:47010/review` on a screen at least 1280 pixels wide and type your name. Answers are kept per
   person.
2. Choose a tab. The textbook is on the left, what you check is on the right.
3. Answer. The keys are printed on the buttons. "Previous" goes back to change an answer.

| Tab | You see | You answer | Keys |
|---|---|---|---|
| Resources (224) | the resource and the page it was matched with. Open it before you answer | does it help to teach this chapter, where does it belong, is it right for Grade 10 | 1 2 3, P W, Y N U, Enter |
| Topics (19) | every topic, exercise and key word of a chapter with its page in both books. A press on a line opens its page | "All of it is right", or mark the wrong lines, or write what is missing | none for saving: one key must not approve thirty lines |
| Questions (139) | the question in both editions, side by side | the right option in each, or "None is right"; the page that explains it; or "Do not use this question" | 1 to 4 English, 5 to 8 Nepali, Enter |

- **A question needs a reviewer who reads English and Nepali.** If you can't read one of them, press Skip (S).
- The pages you see are the computer's suggestions. Its scores and its answers to the questions are not shown, so that
  they can't lead you. After saving a question you are told when the computer chose another option or noted a mistake in
  the book. Then change your answer, or press Next.
- Four questions have no right option in one edition. "None is right" keeps such a question for the other edition only.

Your answers are in `data/chapter-links/`, which is not in Git. To combine the work of two people, put both files in one
folder.
```text
science-10-v2/<name>.jsonl                       resources
outline-science-10-v1/topics/<name>.jsonl        topic lists
outline-science-10-v1/questions/<name>.jsonl     questions
```
Get one table with every answer about resources:
```bash
docker run --rm --network none --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD":/work -w /work \
  --entrypoint /app/.venv/bin/python loomaai:latest -m appai.cli.match_chapters \
  --set eval/chapter-links/science-10-v2.csv --decisions data/chapter-links --export data/chapter-links/answers.csv
```

**Who decides.** The latest answer of every reviewer counts, for resources, topic lists and questions alike.

| Answers | State | Class view |
|---|---|---|
| at least one yes, no no | approved | shown |
| reviewers disagree, or chose different options | conflict | hidden until they agree |
| only no | rejected | hidden |
| none yet | waiting | hidden; with `--preview` shown with a label |

"Yes" means: the resource fits and nobody says the grade is wrong; all of the topic list is right; use this question. An
approval belongs to what the reviewer saw: when a topic list or a question changes, it has to be reviewed again.

Targets for the resources, set on 2026-12-26 before any review: at least 70% approved, at least 15 of 19 chapters with 5
or more approved resources, and the right page in at least 80% of the approved ones. **The second one was set for ten
resources per chapter.** The new set has 5 or more in only 16 chapters, so it will probably be missed. Whether to count
topics with a resource instead is an open question.

## Make suggestions for a book

You need `looma-db` running (only read), a PDF ingest run with printed page numbers ([pdf-ingest.md](pdf-ingest.md)), two
embedding runs of the book's chunks ([chunk-index-pipeline.md](chunk-index-pipeline.md)) and the two model folders.
Nothing is downloaded: a missing model stops the run. `data/` and the models are not in Git, so ask the person who made
them. Both commands print their result and write it only with `--write`; an existing file is kept unless you add
`--replace`.

**1. Write the topic list**, `eval/chapter-outlines/<book>/topics.csv`: one line per topic, exercise and key word, with its
name and its first page in both editions. For Grade 10 Science an AI model wrote it from the headings.

**2. Check the list, and make `pages.csv` and `questions.csv`:**
```bash
docker run --rm --network none --memory 3g --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/work -v "$HOME/models":/models:ro -w /work --entrypoint /app/.venv/bin/python loomaai:latest \
  -m appai.cli.chapter_outline --book 10S --outline eval/chapter-outlines/science-10-v1 \
  --pages data/ingest/2026-12-26_pdf-ingest_corpus-v4-page-reading/pages.jsonl
```
It names every topic that is not on its page and every question without four options, and ends with
`questions=139 complete_en=139 complete_np=139 problems=0`.

**3. Write the suggested answers**, `answers.csv` in the same folder: the right option in each edition, or 0. Then add
`--explain data/vectors/2026-12-09_vectors_corpus-v2-pdf-c6_embeddinggemma-2-int8 --models-dir /models --write --replace` to
the command to fill in the page that explains each answer. **Read those pages:** in this book 93 of 139 were right. End
`made_by` with `; page: read` for a page you corrected, and the command leaves it alone.

**4. Match the library to the topics:**
```bash
docker run --rm --network loomanet --memory 3g --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
  -e MONGO_URI=mongodb://looma-db:27017 -v "$PWD":/work -v "$HOME/models":/models:ro -w /work \
  --entrypoint /app/.venv/bin/python loomaai:latest -m appai.cli.match_chapters --book 10S --models-dir /models \
  --shortlist-vectors data/vectors/2026-12-10_vectors_corpus-v2-pdf-c6_horizon-mml-small-int8 \
  --rank-vectors data/vectors/2026-12-09_vectors_corpus-v2-pdf-c6_embeddinggemma-2-int8 \
  --cache data/chapter-links/cache --outline eval/chapter-outlines/science-10-v1
```
Add `--set <file>.csv --write` to write the suggestions. Without `--outline` you get ten per chapter, as in set v1. With
the cache a run takes 7 s; the first one takes minutes (development machine, not Box numbers).

The lowest score of a card (0.88) was chosen for this book and this model. **For another book, judge some cards first and
choose it again** (`--cutoff`).

How the matching works and how good it is: [topics, 2026-12-27](experiments/2026-12-27-topic-match.md) and
[chapters, 2026-12-26](experiments/2026-12-26-chapter-match.md).

## Safety

- **What a class can see is decided on the server.** Without `--preview`, nothing unapproved is sent at all.
- The review page has **no login**. It is off by default, and the server listens on this machine only. Don't put
  `/review` on a public address.
- A review answer needs a header that other sites can't send, and the same origin. Unknown host names are refused.
- Only files named in the suggestion file are served, plus the folder of a listed web page, because such a page needs
  its pictures.
- Library web pages run in a sandbox, away from this server's own pages. PDFs don't: browsers show an empty frame for a
  PDF in a sandbox.
- Answers are only ever added, one line each. A damaged line stops the start and names the file and line.

## Limits

- **Nobody has reviewed anything yet:** not the resources, not the topic lists, not the answers. An AI model wrote the
  topic lists and the answers.
- Suggestions come from titles and subject keys, not from the content of the video or page. A good title can hide a
  poor video, which is why a person must open it.
- 87 of 184 topics have no resource, and three chapters have fewer than five: 10S01 and 10S13 one each, 10S19 four.
- 218 of the 224 resources are in English, 5 in both languages and 1 in Nepali. 122 have no grade in Looma; the grade
  question in the review is there for them.
- Not checked: real files and pictures from looma.website, and whether that server lets its web pages be shown inside
  this page ("Open in a new tab" is the way out); speed on a Looma Box; the Nepali wording by a Nepali reader.
- The screens were not tried on a real projector. Contrast in a lit room is calculated.
- The review page is for a computer screen, 1280 pixels or wider. On a narrower one the top bar is cut off.
- One book per server.

## How it was checked

- Unit tests: 159 for this feature, in the files named under [Files](#files). See [testing.md](testing.md).
- Browser checks in Microsoft Edge without a window, with test pictures, a test video and a small test PDF. They ran by
  hand and are not in the repository.

| Check | Result |
|---|---|
| a whole lesson: every screen, button, key and address, 1280 x 800 and 1024 x 768 | 160 checks, 0 faults; 3 checks written for the wide window differ on the narrow one, as they should |
| only approved things, a book without topics, the server stops, a video to its end | 40 checks, 0 faults |
| the review page: three tabs, keys, second look, failed saving | 61 checks, 0 faults |
| cut text and overlapping buttons in the class view: all chapters, 2 languages x 2 looks x 3 window sizes (1920 x 1080, 1280 x 800, 1024 x 768) | about 10,400 screens, 0 faults |
| the same in the review page, 1280 x 720, both looks | every topic list and question, 40 resources, 0 faults |

- Faults these checks found, all fixed: PDFs stayed empty wherever the content folder was missing (the sandbox); a page
  chosen from the chapter list didn't open when that chapter was still open; the Exit button had no edge on a white page.
- Speed and memory: [experiment record](experiments/2026-12-27-topic-match.md#speed-not-box-numbers).

## Files

| File | Purpose | Tests in `tests/` |
|---|---|---|
| `appai/common/chapter_match.py` | the matching rules | `common/test_chapter_match.py` |
| `appai/common/chapter_links.py` | suggestion file, answers about resources, export | `common/test_chapter_links.py` |
| `appai/common/chapter_outline.py` | topic list, printed page numbers, answers about topic lists | `common/test_chapter_outline.py` |
| `appai/common/chapter_questions.py` | the book's questions, suggested answers, answers about questions | `common/test_chapter_questions.py` |
| `appai/common/review_log.py` | the log of answers and the approval rule, shared by the three above | `common/test_review_log.py` |
| `appai/cli/chapter_outline.py` | checks the topic list; makes page numbers and questions | `cli/test_chapter_outline.py` |
| `appai/cli/match_chapters.py` | makes the suggestion file; exports the answers | `cli/test_match_chapters.py` |
| `appai/web_chapters/server.py` | the web server | `web_chapters/test_server.py` |
| `appai/web_chapters/static/` | the two pages: plain HTML, CSS and ES5 JavaScript, as in Looma-II | `web_chapters/test_static.py` |
| `appai/web_chapters/static/images/` | icons drawn for this page; logos copied from Looma-II (Looma Education, CC BY-NC-SA 4.0) | |
| `eval/chapter-links/science-10-v2.csv` | the 224 suggestions; `science-10-v1.csv` is the first set, unchanged | |
| `eval/chapter-outlines/science-10-v1/` | `topics.csv`, `pages.csv`, `questions.csv`, `answers.csv` | |
