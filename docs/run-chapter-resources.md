# Run the chapter resources page on your computer

For a teammate who wants to open the page, try it and review the suggestions. You need no Docker, database, AI model or
API key. What the page does and why: [chapter-matching.md](chapter-matching.md).

Last verified: 2026-12-27 at `213ef222`, in a new clone on Linux (WSL2) with Python 3.12.3. Three things were not run: the
clone from GitHub, `pip install` (the same two package versions were copied in instead) and the `curl` download (both
addresses answered with the right file size).

**This branch stands alone.** Work in its own folder, and don't merge it into another branch or another branch into it.

```text
 1 branch ──► 2 two packages ──► 3 two books (91 MB) ──► 4 start ──► 5 open and review ──► 6 send your answers
 from Git     tornado, PyMuPDF   not in Git              one command   localhost:47010        3 small files
```

You need Git, Python 3.12 and a Bash terminal (Linux, macOS, or WSL on Windows).

## 1. Get the branch
```bash
git clone --single-branch --branch feat/p5-28-chapter-match https://github.com/ganesh-786/loomaai.git loomaai-chapters
cd loomaai-chapters
```
If Git says that the remote branch is not found, it has not been pushed yet: ask its owner.

## 2. Install the two packages
```bash
python3.12 -m venv env
env/bin/pip install -r appai/web_chapters/requirements.txt
```

## 3. Get the two books
They are not in Git. If you have Looma's content folder with these two files, skip the download and use that folder in
step 4.
```bash
mkdir -p data/content/textbooks/Class10/Science
cd data/content/textbooks/Class10/Science
curl -fO https://looma.website/content/textbooks/Class10/Science/Science_10_0016.pdf
curl -fO https://looma.website/content/textbooks/Class10/Science/Science_10_Nepali_0020.pdf
sha256sum Science_10_*.pdf
cd -
```
| File | Size | sha256 |
|---|---|---|
| `Science_10_0016.pdf` | 69 MB | `f77425251c62b987aa3b6b7ce088797b17a8cef48ee5b18dd98023e701de5dd3` |
| `Science_10_Nepali_0020.pdf` | 22 MB | `5360635df6858ed2b8df58720fc1783fb46c129466de92e70cf18005d2ff6490` |

With another sha256 it is another edition, and the pages may not match the topics.

## 4. Start it
```bash
env/bin/python -m appai.web_chapters.server --content-dir data/content --preview --review
```
You should see:
```text
Class view: http://localhost:47010/   Review: http://localhost:47010/review   Preview: on
chapters=19 topic_lists=19 questions=139 suggestions=224 files_here=0 others_from=https://looma.website/content   Stop with Ctrl+C
```
`--preview` also shows what nobody has reviewed yet, under a yellow banner. Without it a class sees approved things only.

## 5. Check that it works
1. Open <http://localhost:47010/#/10S04/90>. You see page 90 of Heredity, and a Resources button with the number 4.
2. Press Resources. Four cards appear. Videos and card pictures come from looma.website, so they need the internet.
3. Press the language button. The words and the book change to Nepali, and the page is still 90.

Then review at <http://localhost:47010/review>. How to answer and who decides: [Review](chapter-matching.md#review).

## 6. Send your answers
They stay on your computer, in up to three files named after you. Send them to the owner of the branch, who puts them in
the same folders:
```text
data/chapter-links/science-10-v2/<name>.jsonl
data/chapter-links/outline-science-10-v1/topics/<name>.jsonl
data/chapter-links/outline-science-10-v1/questions/<name>.jsonl
```

## Later
- **Newer version:** `git pull --ff-only`, then stop the page with Ctrl+C and start it again. Your answers stay.
- **Tests of the page:** `env/bin/python -m unittest discover -s tests/web_chapters -t .` runs 57 tests. The tests of the
  commands that make the suggestions need the project's Docker image: [testing.md](testing.md).

## If something goes wrong
| You see | Do this |
|---|---|
| `can't use port 47010: ... Address already in use` | another program uses the port: add `--port 47020` and open that number |
| `--content-dir must be Looma's content folder` or `the textbook is missing` | check the folder and the file names of step 3 |
| only English works | the Nepali book is missing: step 3 |
| `No module named 'tornado'` or `'fitz'` | start with `env/bin/python`, as in step 4 |
| `No module named 'appai'` | go to the folder `loomaai-chapters` first |
| cards without pictures, videos that don't play | no internet, or looma.website doesn't answer; the book and the questions still work |
