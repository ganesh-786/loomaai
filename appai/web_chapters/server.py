"""Small web server for the chapter resources pages: the class view and the review page.

What: serves one textbook's chapters as page pictures, the topics, resources and check questions of each chapter, and,
when switched on, the page where people review them.
Why: stage A of "Chapter-wise content matching" (docs/chapter-matching.md) needs a page that looks and works like
Looma, so that Skip and teachers can try it before anything is added to Looma-II.
How:
    python -m appai.web_chapters.server --content-dir <content folder> --review --preview
    then open http://localhost:47010/
Inputs: the suggestion file (appai/cli/match_chapters.py), the book's outline (appai/cli/chapter_outline.py), the
reviewers' answers, Looma's content folder. No AI model, no database and no internet are needed to run it.
Outputs: HTML, JSON and JPEG over HTTP; one log line at start.
Side effects: with --review, adds lines to <reviewer>.jsonl in <decisions>/<set>/, <decisions>/outline-<outline>/topics/
and .../questions/. Reads files only otherwise.

What a class can see is decided here and not in the browser: without --preview only what a person approved is sent.
The review page has no login, so it is off by default and the server listens on this machine only.
Every page number it sends or takes is the number printed in the book; only the stored decisions count PDF pages.
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import signal
import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit

import fitz
import tornado.ioloop
import tornado.web

from ..common.chapter_links import (WHOLE_CHAPTER, LinkError, Suggestion, approval, class_list, make_decision, progress,
                                    read_decisions, read_suggestions)
from ..common.chapter_outline import (EXERCISE, LANGUAGES, PAGES_FILE, TOPICS_FILE, WORD, ChapterPages, OutlineError,
                                      Row, check_starts, current_outline_answers, make_outline_answer, nepali_page,
                                      outline_state, read_outline, read_outline_answers, read_pages, section_at,
                                      sections)
from ..common.chapter_questions import (USE, YES, Question, current_question_answers, make_question_answer,
                                        question_state, read_answers, read_question_answers, read_questions, shown)
from ..common.review_log import APPROVED, WAITING, ReviewError, append_answer, tally

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
EVAL_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "eval"))
DEFAULT_SET = os.path.join(EVAL_DIR, "chapter-links", "science-10-v2.csv")
DEFAULT_OUTLINE = os.path.join(EVAL_DIR, "chapter-outlines", "science-10-v1")
DEFAULT_CONTENT_URL = "https://looma.website/content"
DEFAULT_PORT = 47010                 # free next to loomaai's 47000 and Looma-II's 47017 and 48080
WIDTHS = (240, 800, 1200, 1600, 2000)   # pixels; a fixed set keeps the picture cache small
JPEG_QUALITY = 80
CACHE_BYTES = 48 * 1024 * 1024       # rendered pages kept in memory; one 1600 px page is about 0.3 MB
OPEN_PDFS = 3                        # both books and one PDF resource
MAX_BODY = 8 * 1024                  # an answer is under 1 KB
REVIEW_HEADER = "X-Looma-Review"     # a page from another site can't send it without this server's consent


def check_base_url(base_url: str) -> str:
    """Returns the content URL without a trailing slash.

    The same check as in appai/common/content_resolver.py, repeated because that module loads LangChain: 30 MB and
    34 packages that this server does not need.

    Raises:
        ValueError: it is not a plain http(s) URL.
    """
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
        raise ValueError(f"the content URL must look like {DEFAULT_CONTENT_URL}, not {base_url!r}")
    return base_url.rstrip("/")


class Pages:
    """Draws PDF pages as JPEG, one at a time (MuPDF is not thread-safe), and keeps recent ones in memory."""

    def __init__(self, content_dir: str, cache_bytes: int = CACHE_BYTES):
        self._root, self._limit, self._size = content_dir, cache_bytes, 0
        self._pictures: OrderedDict[tuple, bytes] = OrderedDict()
        self._documents: OrderedDict[str, fitz.Document] = OrderedDict()

    def _open(self, file: str) -> fitz.Document:
        if file in self._documents:
            self._documents.move_to_end(file)
            return self._documents[file]
        document = fitz.open(os.path.join(self._root, file), filetype="pdf")
        self._documents[file] = document
        while len(self._documents) > OPEN_PDFS:
            self._documents.popitem(last=False)[1].close()
        return document

    def shape(self, file: str) -> tuple[int, float]:
        """(pages in the file, height / width of the first page), or (0, 0.0) when it can't be opened."""
        try:
            document = self._open(file)
            size = document[0].rect
            return document.page_count, round(size.height / size.width, 4)
        except (OSError, RuntimeError, IndexError, ZeroDivisionError) as error:
            logger.warning("can't open %s: %s", file, error)
            return 0, 0.0

    def jpeg(self, file: str, number: int, width: int) -> bytes:
        """Page `number` (from 1) as a JPEG `width` pixels wide.

        Raises:
            IndexError: no such page.
            OSError, RuntimeError: the file can't be opened or the page can't be drawn.
        """
        key = (file, number, width)
        if key in self._pictures:
            self._pictures.move_to_end(key)
            return self._pictures[key]
        document = self._open(file)
        if not 1 <= number <= document.page_count:
            raise IndexError(number)
        page = document[number - 1]
        scale = width / page.rect.width
        data = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("jpeg", jpg_quality=JPEG_QUALITY)
        # MuPDF keeps every font and picture it has drawn: 370 MB after 252 pages, against 128 MB when emptied each time,
        # at the same speed. (Its store_size() always returns None in PyMuPDF 1.24.13, so there is no size to check.)
        fitz.TOOLS.store_shrink(100)
        self._pictures[key] = data
        self._size += len(data)
        while self._size > self._limit and len(self._pictures) > 1:
            self._size -= len(self._pictures.popitem(last=False)[1])
        return data


class Outline:
    """The book's printed page numbers, topics and check questions, as far as a class or a reviewer may see them.

    A chapter that the outline folder doesn't have is counted from page 1 and has no topics and no questions.
    """

    def __init__(self, folder: str | None, chapters: dict[str, Suggestion], decisions_dir: str, preview: bool):
        """Reads the outline.

        Args:
            folder: a folder of eval/chapter-outlines, or None for a book without one.
            chapters: any suggestion of each chapter; it holds the number of pages.
            decisions_dir: the reviewers' answers go into a folder named after the outline in here.
            preview: also give out what nobody has reviewed yet.

        Raises:
            OutlineError: a file is not valid, or its pages don't fit the book.
        """
        self.rows: dict[str, list[Row]] = {}
        self.questions: dict[str, Question] = {}
        self.suggested, pages, name = {}, {}, "none"
        if folder:
            self.rows, pages = read_outline(os.path.join(folder, TOPICS_FILE)), read_pages(os.path.join(folder, PAGES_FILE))
            check_starts(self.rows, pages)
            self.questions = read_questions(folder)
            self.suggested = read_answers(folder, self.questions)
            name = os.path.basename(os.path.normpath(folder))
        self.pages: dict[tuple[str, str], ChapterPages] = {}
        for ch_id, s in chapters.items():
            for lang, count in (("en", s.pages_en), ("np", s.pages_np)):
                found = pages.get((ch_id, lang)) or ChapterPages(tuple(range(1, count + 1)))
                if len(found.printed) != count:
                    raise OutlineError(f"{ch_id} {lang}: {len(found.printed)} page numbers for {count} pages")
                self.pages[ch_id, lang] = found
        self.rows = {ch_id: rows for ch_id, rows in self.rows.items() if ch_id in chapters}
        self.questions = {key: question for key, question in self.questions.items() if question.ch_id in chapters}
        self.topics_dir, self.questions_dir = (os.path.join(decisions_dir, f"outline-{name}", part)
                                               for part in ("topics", "questions"))
        self.preview = preview

    def progress(self) -> dict:
        """Counts for the review page. Raises ReviewError when a stored answer is damaged."""
        topics, questions = read_outline_answers(self.topics_dir), read_question_answers(self.questions_dir)
        return {"topics": tally([outline_state(rows, topics.get(ch_id)) for ch_id, rows in self.rows.items()]),
                "questions": tally([question_state(q, questions.get(q.id)) for q in self.questions.values()])}

    def topics(self, ch_id: str) -> tuple[list[Row], bool]:
        """(the chapter's topics and key words, checked by a person), or no rows when a class may not see them."""
        rows = self.rows.get(ch_id)
        state = outline_state(rows, read_outline_answers(self.topics_dir).get(ch_id)) if rows else None
        return (rows, state == APPROVED) if state == APPROVED or (self.preview and state == WAITING) else ([], False)

    def place(self, ch_id: str, pdf_page: int, found: list[Row], book: str) -> tuple[int, int | None]:
        """(printed page, topic) of a resource in this edition of the book.

        Args:
            ch_id: the chapter.
            pdf_page: English PDF page of the resource, or WHOLE_CHAPTER.
            found: sections() of the chapter, empty when a class may not see them.
            book: "en" or "np".
        """
        if pdf_page == WHOLE_CHAPTER:
            return WHOLE_CHAPTER, None
        number = self.pages[ch_id, "en"].number(pdf_page)
        topic = section_at(found, number, "en") if found else None
        if book == "np":
            number = self.pages[ch_id, "np"].nearest(nepali_page(found, number) if found else number)
        return number, topic

    def chapter(self, ch_id: str, rows: list[Row], lang: str, book: str) -> dict:
        """Page numbers, topics, key words and questions for the class view.

        Args:
            ch_id: the chapter.
            rows: topics() of the chapter.
            lang: language of the questions.
            book: the edition on the screen. It is English when the Nepali PDF is missing.
        """
        def start(row: Row) -> dict:
            return {"title": row.title, "title_np": row.title_np, "page": row.page_np if book == "np" else row.page}

        found, answers = sections(rows), read_question_answers(self.questions_dir)
        asked = []
        for question in (q for q in self.questions.values() if q.ch_id == ch_id and q.complete(lang)):
            answer, reviewed = (shown(question, self.suggested.get(question.id), answers.get(question.id), self.preview)
                                or (None, False))
            if answer is None or not answer.option(lang):
                continue
            explained, (text, options) = answer.explained(book), question.words(lang)
            exercise = [n for n, row in enumerate(found) if row.kind == EXERCISE and row.page == question.exercise]
            asked.append({"id": question.id, "text": text, "options": options, "answer": answer.option(lang),
                          "picture": question.picture == YES, "reviewed": reviewed, "explained": explained,
                          "page": question.page_np if book == "np" else question.page,
                          "topic": section_at(found, explained, book) if found and explained else None,
                          "exercise": exercise[0] if exercise else None})
        return {"numbers": self.pages[ch_id, book].numbers,
                "topics": [{**start(row), "exercise": row.kind == EXERCISE} for row in found],
                "words": [start(row) for row in rows if row.kind == WORD], "questions": asked}


class Library:
    """The suggestions, the decisions and where each file is: in the local content folder or at the content URL."""

    def __init__(self, set_path: str, content_dir: str, content_url: str, decisions_dir: str, preview: bool,
                 review: bool, outline_dir: str | None = None):
        self.suggestions = read_suggestions(set_path)
        if not self.suggestions:
            raise LinkError(f"{set_path} has no suggestions")
        self.by_key = {s.key: s for s in self.suggestions}
        self.by_item = {s.item_id: s for s in self.suggestions}
        self.chapters: OrderedDict[str, list[Suggestion]] = OrderedDict()
        for s in self.suggestions:
            self.chapters.setdefault(s.ch_id, []).append(s)
        self.content_dir, self.content_url = os.path.realpath(content_dir), check_base_url(content_url)
        name = os.path.splitext(os.path.basename(set_path))[0]
        self.decisions_dir = os.path.join(decisions_dir, name)
        self.preview, self.review = preview, review
        self.outline = Outline(outline_dir, {ch_id: rows[0] for ch_id, rows in self.chapters.items()}, decisions_dir,
                               preview)
        self.pages = Pages(self.content_dir)
        self.drawer = ThreadPoolExecutor(max_workers=1)
        # What /media may serve: the listed files, and for web pages their whole collection, because a page needs its
        # pictures and scripts from other folders ("W4S2013/wp/s/x.htm" uses "W4S2013/images/...").
        self._collections = {PurePosixPath(s.file).parts[0] for s in self.suggestions
                             if s.ft == "html" and len(PurePosixPath(s.file).parts) > 1}
        # Read once, before serving starts: later only the drawer thread may touch a PDF.
        books = {book for s in self.suggestions for book in (s.book_en, s.book_np) if book}
        pdfs = {file: self.local(file) for file in sorted(books | {s.file for s in self.suggestions if s.ft == "pdf"})}
        self._shapes = {file: self.pages.shape(file) for file, full in pdfs.items() if full}
        self._changed = {file: os.stat(full).st_mtime_ns for file, full in pdfs.items() if full}
        self._files = {path for s in self.suggestions for path in (s.file, s.thumb, *self._captions(s).values())}

    @staticmethod
    def _captions(s: Suggestion) -> dict[str, str]:
        """Caption files by language, named as Looma's player expects (looma-play-video.php:42-46)."""
        base = s.file.rsplit(".", 1)[0]
        return {"en": f"{base}.vtt", "np": f"{base}_np.vtt"} if s.ft == "video" else {}

    def local(self, path: str) -> str | None:
        """Full path of a content file that is on this machine, or None."""
        full = os.path.realpath(os.path.join(self.content_dir, path))
        inside = os.path.commonpath([full, self.content_dir]) == self.content_dir
        return full if inside and os.path.isfile(full) else None

    def picture_tag(self, file: str, number: int, width: int) -> str:
        """Names a page picture without drawing it: the same file, page and width always give the same picture."""
        return hashlib.sha256(f"{file} {self._changed.get(file)} {number} {width}".encode()).hexdigest()[:16]

    def may_serve(self, path: str) -> bool:
        """True for a listed file or a file of a listed web page's collection."""
        parts = PurePosixPath(path).parts
        return ".." not in parts and (path in self._files or (len(parts) > 1 and parts[0] in self._collections))

    def url(self, path: str) -> str:
        """Address of a content file: this server when the file is here, else the content URL."""
        return f"media/{quote(path)}" if self.local(path) else f"{self.content_url}/{quote(path)}"

    def _thumbs(self, s: Suggestion) -> list[str]:
        """Addresses to try for the picture, in Looma's own order (js/looma-utilities.js, thumbImg)."""
        folder = str(PurePosixPath(s.file).parent)
        names = [s.thumb] + ([s.thumb[:-4] + ".JPG"] if s.thumb.endswith("_thumb.jpg") else [])
        found = [self.url(name) for name in names if self.local(name)]
        if found:
            return found[:1]
        if s.ft == "pdf" and self.local(s.file):
            return [f"pdf/{s.item_id}/1.jpg?w={WIDTHS[1]}"]
        if self.local(s.file):
            return []          # the file is here without a picture, so asking the internet would not help
        return [self.url(name) for name in (*names, f"{folder}/thumbnail.png")]

    def resource(self, s: Suggestion) -> dict:
        """What the browser needs to show a resource. The model's scores are left out on purpose."""
        here = self.local(s.file) is not None
        kind = s.ft
        if s.ft == "html":
            kind = {"wikipedia": "wikipedia", "PhET": "simulation"}.get(s.src, "web")
        pages, ratio = self._shapes.get(s.file, (0, 0.0))
        return {"id": s.item_id, "kind": kind, "source": s.src, "title": s.title, "title_np": s.title_np,
                "lang": s.lang, "url": self.url(s.file), "local": here, "thumbs": self._thumbs(s), "pages": pages,
                "ratio": ratio,
                # Captions work only from this server: browsers refuse caption files of another site.
                "captions": {lang: self.url(p) for lang, p in self._captions(s).items() if self.local(p)}}

    def decisions(self) -> dict:
        """All reviewers' latest decisions, read again each time so that a colleague's file is picked up."""
        return read_decisions(self.decisions_dir)

    def chapter(self, ch_id: str) -> dict:
        """Title, page counts and page shape (height / width) of a chapter; 0 pages means the book is not here."""
        s = self.chapters[ch_id][0]
        english, nepali = self._shapes.get(s.book_en, (0, 0.0)), self._shapes.get(s.book_np, (0, 0.0))
        return {"id": ch_id, "number": int(ch_id[-2:]), "title": s.chapter_title, "title_np": s.chapter_title_np,
                "pages": {"en": s.pages_en if english[0] else 0, "np": s.pages_np if nepali[0] else 0},
                "ratio": {"en": english[1], "np": nepali[1]}}


class Base(tornado.web.RequestHandler):
    """Checks and headers shared by every answer."""

    def initialize(self, library: Library, hosts: frozenset[str]) -> None:
        self.library, self.hosts = library, hosts

    def set_default_headers(self) -> None:
        content = urlsplit(self.application.settings["content_url"])
        origin = f"{content.scheme}://{content.netloc}"
        self.set_header("Content-Security-Policy",
                        f"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                        f"img-src 'self' {origin}; media-src 'self' {origin}; frame-src 'self' {origin}; "
                        f"base-uri 'none'; form-action 'none'; frame-ancestors 'self'")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Referrer-Policy", "no-referrer")
        self.set_header("Server", "looma")

    def prepare(self) -> None:
        # A site that points its own name at 127.0.0.1 (DNS rebinding) sends that name here, so it is refused.
        if self.request.host_name not in self.hosts:
            raise tornado.web.HTTPError(403, reason="Unknown host name")

    def write_error(self, status_code: int, **kwargs) -> None:
        self.set_header("Content-Type", "application/json; charset=UTF-8")
        self.finish(json.dumps({"error": self._reason}))

    def fail(self, status: int, message: str) -> None:
        """Answers with a status and a message the page can show."""
        self.set_status(status)
        self.finish({"error": message})


class NotFound(Base):
    """Every other address."""

    def prepare(self) -> None:
        super().prepare()
        raise tornado.web.HTTPError(404)


class PageFile(Base):
    """One of the HTML pages."""

    def initialize(self, library: Library, hosts: frozenset[str], name: str) -> None:
        super().initialize(library, hosts)
        self._name = name

    def get(self) -> None:
        if self._name != "index.html" and not self.library.review:
            raise tornado.web.HTTPError(404)
        self.set_header("Content-Type", "text/html; charset=UTF-8")
        self.set_header("Cache-Control", "no-cache")
        with open(os.path.join(STATIC_DIR, self._name), "rb") as handle:
            self.finish(handle.read())


class Health(Base):
    """Is the server up and with which suggestions?"""

    def get(self) -> None:
        first = self.library.suggestions[0]
        self.finish({"status": "ok", "run_id": first.run_id, "chapters": len(self.library.chapters),
                     "suggestions": len(self.library.suggestions)})


class Chapters(Base):
    """The chapter list, with the number of resources a class would see."""

    def get(self) -> None:
        library, decisions = self.library, self.library.decisions()
        chapters = [{**library.chapter(ch_id), "count": len(class_list(rows, decisions, library.preview))}
                    for ch_id, rows in library.chapters.items()]
        self.set_header("Cache-Control", "no-store")
        self.finish({"grade": library.suggestions[0].grade, "preview": library.preview, "review": library.review,
                     "chapters": chapters})


class Chapter(Base):
    """One chapter for a class: page numbers, topics, resources and questions, in the language of ?lang=."""

    def get(self, ch_id: str) -> None:
        library, lang = self.library, self.get_query_argument("lang", "en")
        if ch_id not in library.chapters:
            raise tornado.web.HTTPError(404)
        if lang not in LANGUAGES:
            raise tornado.web.HTTPError(400, reason="Unknown language")
        chapter, decisions = library.chapter(ch_id), library.decisions()
        book = lang if chapter["pages"][lang] else "en"
        rows, reviewed = library.outline.topics(ch_id)
        resources = []
        for s, pdf_page in class_list(library.chapters[ch_id], decisions, library.preview):
            page, topic = library.outline.place(ch_id, pdf_page, sections(rows), book)
            resources.append({**library.resource(s), "page": page, "topic": topic,
                              "reviewed": approval(decisions.get(s.key)) == APPROVED})
        self.set_header("Cache-Control", "no-store")
        self.finish({**chapter, "book": book, "preview": library.preview, "topics_reviewed": reviewed,
                     "resources": resources, **library.outline.chapter(ch_id, rows, lang, book)})


class Picture(Base):
    """Sends one page of a PDF as a picture.

    The browser keeps the picture, but asks each time whether it is still the right one. As long as the book, the page
    and the width are the same, the answer is a 304 without a body, and nothing is drawn.
    """

    _tag = None

    def compute_etag(self) -> str | None:
        """Tornado sends this and compares it with what the browser has."""
        return self._tag

    async def _send(self, file: str, number: int) -> None:
        library = self.library
        width = self.get_query_argument("w", str(WIDTHS[1]))
        if width not in map(str, WIDTHS):
            raise tornado.web.HTTPError(400, reason="Unknown width")
        if not library.local(file):
            raise tornado.web.HTTPError(404)
        self._tag = f'"{library.picture_tag(file, number, int(width))}"'
        self.set_header("Cache-Control", "private, no-cache")
        self.set_etag_header()
        if self.check_etag_header():
            self.set_status(304)
            self.finish()
            return
        try:
            data = await tornado.ioloop.IOLoop.current().run_in_executor(
                library.drawer, library.pages.jpeg, file, number, int(width))
        except IndexError:
            raise tornado.web.HTTPError(404) from None
        except (OSError, RuntimeError) as error:
            logger.error("can't draw page %d of %s: %s", number, file, error)
            raise tornado.web.HTTPError(500, reason="The page can't be drawn") from error
        self.set_header("Content-Type", "image/jpeg")
        self.finish(data)


class ChapterPicture(Picture):
    """A page of a chapter by its printed number: /book/<lang>/<ch_id>/<number>.jpg."""

    async def get(self, lang: str, ch_id: str, number: str) -> None:
        if ch_id not in self.library.chapters:
            raise tornado.web.HTTPError(404)
        s, page = self.library.chapters[ch_id][0], self.library.outline.pages[ch_id, lang].pdf_page(int(number))
        file, first = (s.book_en, s.first_page_en) if lang == "en" else (s.book_np, s.first_page_np)
        if not file or page is None:
            raise tornado.web.HTTPError(404)
        await self._send(file, first + page - 1)


class ItemPicture(Picture):
    """A page of a PDF resource, counted from 1: /pdf/<item_id>/<number>.jpg."""

    async def get(self, item_id: str, number: str) -> None:
        s = self.library.by_item.get(item_id)
        if s is None or s.ft != "pdf":
            raise tornado.web.HTTPError(404)
        await self._send(s.file, int(number))


class Media(tornado.web.StaticFileHandler):
    """Videos, web pages and pictures from the content folder, with Range support so that videos can be skipped."""

    def initialize(self, library: Library, hosts: frozenset[str]) -> None:
        super().initialize(path=library.content_dir)
        self.library, self.hosts = library, hosts

    def prepare(self) -> None:
        if self.request.host_name not in self.hosts:
            raise tornado.web.HTTPError(403, reason="Unknown host name")

    def set_extra_headers(self, path: str) -> None:
        # Library pages run their own scripts. The sandbox keeps them away from this server's pages and review API.
        self.set_header("Content-Security-Policy", "sandbox allow-scripts allow-popups allow-forms")
        self.set_header("X-Content-Type-Options", "nosniff")

    def validate_absolute_path(self, root: str, absolute_path: str) -> str | None:
        path = os.path.relpath(absolute_path, root).replace(os.sep, "/")
        if not self.library.may_serve(path) or not self.library.local(path):
            raise tornado.web.HTTPError(404)
        return super().validate_absolute_path(root, absolute_path)


class Review(Base):
    """What the review page needs: resources, topic lists and check questions, each with this reviewer's own answer.

    It doesn't tell what the model thought of them (its scores, its answers, its notes), to avoid leading the reviewer.
    """

    def _resources(self, reviewer: str, decisions: dict) -> list[dict]:
        library, found = self.library, []
        for ch_id, suggestions in library.chapters.items():
            number = library.outline.pages[ch_id, "en"].number
            # By item id, not by rank: the order must not show which ones the model liked best.
            for s in sorted(suggestions, key=lambda s: s.item_id):
                mine = (decisions.get(s.key) or {}).get(reviewer)
                found.append({**library.resource(s), "ch_id": ch_id, "page": number(s.page), "grade_lo": s.grade_lo,
                              "grade_hi": s.grade_hi, "mine": mine and {
                                  "verdict": mine.verdict, "page": number(mine.page) if mine.page else WHOLE_CHAPTER,
                                  "grade_ok": mine.grade_ok, "note": mine.note}})
        return found

    def _topics(self, reviewer: str) -> list[dict]:
        outline, found = self.library.outline, []
        answers = read_outline_answers(outline.topics_dir)
        for ch_id, rows in outline.rows.items():
            mine = current_outline_answers(rows, answers.get(ch_id)).get(reviewer)
            found.append({"ch_id": ch_id, "rows": [{"kind": row.kind, "title": row.title, "title_np": row.title_np,
                                                    "page": row.page, "page_np": row.page_np} for row in rows],
                          "mine": mine and {"verdict": mine.verdict, "wrong": mine.wrong, "note": mine.note}})
        return found

    def _questions(self, reviewer: str) -> list[dict]:
        outline, found = self.library.outline, []
        answers = read_question_answers(outline.questions_dir)
        for question in outline.questions.values():
            mine = current_question_answers(question, answers.get(question.id)).get(reviewer)
            suggested = outline.suggested.get(question.id)
            editions = {lang: dict(zip(("text", "options"), question.words(lang))) if question.complete(lang) else None
                        for lang in LANGUAGES}
            found.append({"id": question.id, "ch_id": question.ch_id, "number": question.number,
                          "picture": question.picture == YES, "page": question.page, "page_np": question.page_np,
                          **editions, "explained": suggested.page if suggested else 0,
                          "explained_np": suggested.page_np if suggested else 0, "mine": mine and {
                              "verdict": mine.verdict, "answer": mine.answer, "answer_np": mine.answer_np,
                              "page": mine.page, "page_np": mine.page_np, "note": mine.note}})
        return found

    def get(self) -> None:
        library = self.library
        if not library.review:
            raise tornado.web.HTTPError(404)
        reviewer, decisions = self.get_query_argument("reviewer", ""), library.decisions()
        chapters = [{**library.chapter(ch_id), "numbers": {lang: library.outline.pages[ch_id, lang].numbers
                                                           for lang in LANGUAGES}} for ch_id in library.chapters]
        self.set_header("Cache-Control", "no-store")
        self.finish({"grade": library.suggestions[0].grade, "chapters": chapters,
                     "progress": {"resources": progress(library.suggestions, decisions), **library.outline.progress()},
                     "resources": self._resources(reviewer, decisions), "topics": self._topics(reviewer),
                     "questions": self._questions(reviewer)})


class Save(Base):
    """Stores one reviewer's answer. A subclass says how to check it, where it goes and what the page is told."""

    def answer(self, data: dict, now: str) -> tuple[str, object]:
        """(folder, checked answer). Raises ReviewError when a value is not allowed."""
        raise NotImplementedError

    def told(self, answer: object) -> dict:
        """What the review page is told after the answer was stored."""
        return {"progress": self.library.outline.progress()}

    def post(self) -> None:
        if not self.library.review:
            raise tornado.web.HTTPError(404)
        origin = self.request.headers.get("Origin")
        if self.request.headers.get(REVIEW_HEADER) != "1" or (origin and urlsplit(origin).netloc != self.request.host):
            raise tornado.web.HTTPError(403, reason="Not sent by the review page")
        try:
            data = json.loads(self.request.body)
        except ValueError:
            return self.fail(400, "the answer is not valid JSON")
        if not isinstance(data, dict):
            return self.fail(400, "the answer must be an object")
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
        try:
            folder, answer = self.answer(data, now)
        except ReviewError as error:
            return self.fail(400, str(error))
        try:
            append_answer(folder, answer)
        except OSError as error:
            logger.error("can't store an answer: %s", error)
            return self.fail(500, "The answer could not be saved. Check the decisions folder.")
        self.finish({"saved": True, **self.told(answer)})

    def pdf_page(self, ch_id: str, lang: str, page: object) -> object:
        """The PDF page of a printed number. What is no page number stays as it is, for the check that follows."""
        if type(page) is not int or page == WHOLE_CHAPTER or ch_id not in self.library.chapters:
            return page
        found = self.library.outline.pages[ch_id, lang].pdf_page(page)
        if found is None:
            raise ReviewError(f"page {page} is not in this chapter")
        return found


class Decisions(Save):
    """An answer about a suggested resource."""

    def answer(self, data: dict, now: str) -> tuple[str, object]:
        page = self.pdf_page(str(data.get("ch_id")), "en", data.get("page"))
        return self.library.decisions_dir, make_decision({**data, "page": page}, self.library.by_key, now)

    def told(self, answer: object) -> dict:
        return {"progress": {"resources": progress(self.library.suggestions, self.library.decisions())}}


class TopicLists(Save):
    """An answer about the topic list of a chapter."""

    def answer(self, data: dict, now: str) -> tuple[str, object]:
        return self.library.outline.topics_dir, make_outline_answer(data, self.library.outline.rows, now)


class Questions(Save):
    """An answer about a check question."""

    def answer(self, data: dict, now: str) -> tuple[str, object]:
        outline = self.library.outline
        answer = make_question_answer(data, outline.questions, now)
        for lang in LANGUAGES:
            self.pdf_page(outline.questions[answer.question_id].ch_id, lang, answer.explained(lang))
        return outline.questions_dir, answer

    def told(self, answer: object) -> dict:
        """Also where the model chose another option and what it noted, so that a slip of either gets a second look."""
        suggested = self.library.outline.suggested.get(answer.question_id)
        differs = {lang: suggested.option(lang) for lang in LANGUAGES
                   if suggested and answer.verdict == USE and suggested.option(lang) not in (0, answer.option(lang))}
        return {**super().told(answer), "computer": differs, "note": suggested.note if suggested else ""}


class Static(tornado.web.StaticFileHandler):
    """The pages' own scripts, styles and pictures.

    The browser asks each time whether its copy is still the newest one, which costs an answer without a body (304).
    Otherwise it could mix an old script with a new page after an update.
    """

    def set_extra_headers(self, path: str) -> None:
        self.set_header("Cache-Control", "no-cache")
        self.set_header("X-Content-Type-Options", "nosniff")


def make_app(library: Library, hosts: frozenset[str]) -> tornado.web.Application:
    """The web application; tests use it with their own library."""
    shared = {"library": library, "hosts": hosts}
    return tornado.web.Application([
        (r"/", PageFile, {**shared, "name": "index.html"}),
        (r"/review", PageFile, {**shared, "name": "review.html"}),
        (r"/healthz", Health, shared),
        (r"/api/chapters", Chapters, shared),
        (r"/api/chapters/([0-9A-Za-z.]{1,16})", Chapter, shared),
        (r"/api/review", Review, shared),
        (r"/api/decisions", Decisions, shared),
        (r"/api/topic-lists", TopicLists, shared),
        (r"/api/questions", Questions, shared),
        (r"/book/(en|np)/([0-9A-Za-z.]{1,16})/(\d{1,4})\.jpg", ChapterPicture, shared),
        (r"/pdf/([0-9a-zA-Z]{1,32})/(\d{1,4})\.jpg", ItemPicture, shared),
        (r"/media/(.+)", Media, shared),
        (r"/static/(.+)", Static, {"path": STATIC_DIR}),
    ], content_url=library.content_url, default_handler_class=NotFound, default_handler_args=shared)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments; environment variables give the defaults."""
    parser = argparse.ArgumentParser(description="Chapter resources: class view and review view.")
    parser.add_argument("--content-dir", default=os.environ.get("CONTENT_DIR"), help="Looma's content folder")
    parser.add_argument("--content-url", default=os.environ.get("CONTENT_BASE_URL", DEFAULT_CONTENT_URL),
                        help="where the browser gets files that are not in the content folder")
    parser.add_argument("--set", default=DEFAULT_SET, help="suggestion file")
    parser.add_argument("--outline", default=DEFAULT_OUTLINE,
                        help="folder with the book's topics, page numbers and questions; '' for a book without one")
    parser.add_argument("--decisions", default=os.path.join("data", "chapter-links"),
                        help="folder for the reviewers' answers")
    parser.add_argument("--preview", action="store_true",
                        help="also show what nobody has reviewed, under a banner that says so")
    parser.add_argument("--review", action="store_true", help="switch on the review page (it has no login)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 inside a container")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--allowed-host", action="append", default=[], help="extra name users may type, repeatable")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: checks the settings and serves until stopped. Returns 2 for a wrong setting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.content_dir or not os.path.isdir(args.content_dir):
        logger.error("--content-dir must be Looma's content folder (now: %s)", args.content_dir)
        return 2
    try:
        library = Library(args.set, args.content_dir, args.content_url, args.decisions, args.preview, args.review,
                          args.outline or None)
        library.decisions()     # a damaged file of answers must show now, not in front of a class
        library.outline.progress()
    except (ValueError, OSError) as error:      # LinkError, OutlineError and ReviewError are ValueErrors
        logger.error("%s", error)
        return 2
    first = library.suggestions[0]
    if not library.local(first.book_en):
        logger.error("the textbook is missing: %s", os.path.join(args.content_dir, first.book_en))
        return 2
    hosts = frozenset({"localhost", "127.0.0.1", "::1", *args.allowed_host})
    try:
        make_app(library, hosts).listen(args.port, args.host, max_body_size=MAX_BODY)
    except OSError as error:
        logger.error("can't use port %d: %s", args.port, error)
        return 2
    here = sum(library.local(s.file) is not None for s in library.suggestions)
    print(f"Class view: http://localhost:{args.port}/   Review: "
          f"{f'http://localhost:{args.port}/review' if args.review else 'off'}   Preview: "
          f"{'on' if args.preview else 'off'}\nchapters={len(library.chapters)} topic_lists={len(library.outline.rows)} "
          f"questions={len(library.outline.questions)} suggestions={len(library.suggestions)} files_here={here} "
          f"others_from={library.content_url}   Stop with Ctrl+C", flush=True)
    loop = tornado.ioloop.IOLoop.current()
    for number in (signal.SIGINT, signal.SIGTERM):     # Ctrl+C, and "docker stop"
        signal.signal(number, lambda *_: loop.add_callback_from_signal(loop.stop))
    loop.start()
    library.drawer.shutdown()
    logger.info("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
