"""A textbook chapter's topics, key words and printed page numbers, and people's answers about them.

What: reads and writes the topic list and the page numbers of a book, tells which topic a page belongs to, and applies
the approval rule to a topic list.
Why: a class works on one topic at a time and says "open page 77", the number printed in the book. The PDF has neither:
its pages are only counted, and in the English Grade 10 Science book chapter 15 they are not even in order.
How: imported by appai/cli/chapter_outline.py, appai/cli/match_chapters.py and appai/web_chapters/server.py.
Inputs: eval/chapter-outlines/<book>/topics.csv (made by an AI model, checked by a person) and pages.csv (made by code
from the page text).
Outputs: Row and ChapterPages objects; the state of a topic list.
Side effects: write_table() creates a file and never overwrites one unless told to. Standard library only, because the
web server imports this module.

Two ways to count a page, kept apart by name:
    printed number   what the book says: 381, 382, ...            these files, the screen, the server's API
    PDF page         1 is the chapter's first page in the file    suggestion files, decisions
"""

import csv
import hashlib
import json
import os
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, TypeVar

from .review_log import ReviewError, check_person, combine, latest_answers

TOPICS_FILE, PAGES_FILE = "topics.csv", "pages.csv"
LANGUAGES = ("en", "np")
TOPIC, EXERCISE, WORD = "topic", "exercise", "word"
KINDS = (TOPIC, EXERCISE, WORD)
RIGHT, WRONG = "right", "wrong"
RANGE = re.compile(r"([1-9]\d*)(?:-([1-9]\d*))?")
T = TypeVar("T")


class OutlineError(ReviewError):
    """An outline file is not valid; the message says where."""


@dataclass(frozen=True)
class Row:
    """One line of a chapter's topic list. The pages are printed numbers: where it starts in each edition."""

    run_id: str
    ch_id: str
    kind: str
    page: int
    page_np: int
    title: str
    title_np: str
    made_by: str
    status: str


@dataclass(frozen=True)
class PageRow:
    """One line of pages.csv: the printed numbers of a chapter's PDF pages, in the order of the PDF ("381 390-394")."""

    run_id: str
    ch_id: str
    lang: str
    printed: str


@dataclass(frozen=True)
class ChapterPages:
    """The printed number of every PDF page of a chapter, in the order of the PDF."""

    printed: tuple[int, ...]

    @property
    def numbers(self) -> tuple[int, ...]:
        """Printed numbers in the order a class reads them."""
        return tuple(sorted(self.printed))

    def number(self, pdf_page: int) -> int:
        """The printed number of a PDF page (from 1 in the chapter)."""
        return self.printed[pdf_page - 1]

    def pdf_page(self, number: int) -> int | None:
        """The PDF page with this printed number, or None when the chapter doesn't have it."""
        return self.printed.index(number) + 1 if number in self.printed else None

    def nearest(self, number: int) -> int:
        """The number itself, else the nearest one before it that the chapter has, else its first."""
        return max((own for own in self.printed if own <= number), default=min(self.printed))


def read_table(path: str, row_type: type[T]) -> list[T]:
    """Reads a CSV file whose columns are the fields of a dataclass with only text and whole numbers.

    Raises:
        OutlineError: other columns, a missing cell or a bad number; the message gives the line.
        OSError: the file can't be read.
    """
    columns = {field.name: field.type for field in fields(row_type)}
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(columns):
            raise OutlineError(f"{path}: columns are {reader.fieldnames}, expected {list(columns)}")
        rows = []
        for number, row in enumerate(reader, start=2):
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong number of cells")
                rows.append(row_type(**{name: kind(row[name]) for name, kind in columns.items()}))
            except ValueError as error:
                raise OutlineError(f"{path} line {number}: {error}") from error
    return rows


def write_table(path: str, rows: Sequence[Any], row_type: type, replace: bool = False) -> None:
    """Writes rows of a dataclass as CSV.

    Raises:
        FileExistsError: the file exists and replace is False.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w" if replace else "x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, [field.name for field in fields(row_type)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


# ---------- page numbers ----------

def _numbers(text: str) -> tuple[int, ...]:
    found: list[int] = []
    for part in text.split():
        match = RANGE.fullmatch(part)
        first, last = (int(match[1]), int(match[2] or match[1])) if match else (0, 0)
        if not match or last < first:
            raise ValueError(f"{part!r} is not a page or a range such as 390-394")
        found.extend(range(first, last + 1))
    if not found:
        raise ValueError("no pages")
    if len(set(found)) < len(found):
        raise ValueError("a page is listed twice")
    return tuple(found)


def _ranges(numbers: Sequence[int]) -> str:
    """381, 390, 391, 392 becomes "381 390-392": a chapter that is out of order is easy to see in the file."""
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return " ".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)


def read_pages(path: str) -> dict[tuple[str, str], ChapterPages]:
    """The page numbers of a book by (chapter id, language).

    Raises:
        OutlineError: a line is not valid; the message gives it.
    """
    pages = {}
    for number, row in enumerate(read_table(path, PageRow), start=2):
        try:
            if row.lang not in LANGUAGES or (row.ch_id, row.lang) in pages:
                raise ValueError(f"{row.ch_id} {row.lang} is unknown or listed twice")
            pages[row.ch_id, row.lang] = ChapterPages(_numbers(row.printed))
        except ValueError as error:
            raise OutlineError(f"{path} line {number}: {error}") from error
    return pages


def write_pages(path: str, pages: dict[tuple[str, str], ChapterPages], run_id: str, replace: bool = False) -> None:
    """Writes the page numbers of a book. Raises FileExistsError as write_table()."""
    write_table(path, [PageRow(run_id, ch_id, lang, _ranges(found.printed)) for (ch_id, lang), found in pages.items()],
                PageRow, replace)


# ---------- topics ----------

def sections(rows: list[Row]) -> list[Row]:
    """The topics and exercises of a chapter, in book order, without its key words."""
    return [row for row in rows if row.kind != WORD]


def section_at(found: list[Row], number: int, lang: str) -> int:
    """Position of the section a printed page belongs to: the last one that starts on or before it, else the first."""
    starts = [row.page_np if lang == "np" else row.page for row in found]
    return max(0, sum(start <= number for start in starts) - 1)


def nepali_page(found: list[Row], number: int) -> int:
    """The printed Nepali page for a printed English page.

    The two editions of the Grade 10 Science book have most things on the same page, but some sections start a page
    earlier or later. So the number stays the same, except that it may not leave its section.
    """
    if number < found[0].page:          # the chapter's title page belongs to no section
        return number
    position = section_at(found, number, "en")
    last = found[position + 1].page_np - 1 if position + 1 < len(found) else number
    return max(found[position].page_np, min(number, last))


def topic_pages(rows: list[Row], numbers: Sequence[int]) -> dict[int, tuple[int, ...]]:
    """The printed pages of every topic in the English edition, by the topic's position in sections(rows).

    Exercises are left out: a class needs a resource where the topic is taught.
    """
    found = sections(rows)
    pages: dict[int, tuple[int, ...]] = {}
    for number in sorted(numbers):
        position = section_at(found, number, "en")
        if found[position].kind == TOPIC:
            pages[position] = (*pages.get(position, ()), number)
    return pages


def read_outline(path: str) -> "OrderedDict[str, list[Row]]":
    """The topic lists of a book by chapter id.

    Raises:
        OutlineError: a line is not valid, a chapter has no topic, or its sections are not in book order.
    """
    outline: OrderedDict[str, list[Row]] = OrderedDict()
    for number, row in enumerate(read_table(path, Row), start=2):
        if row.kind not in KINDS:
            raise OutlineError(f"{path} line {number}: unknown kind {row.kind!r}")
        if not row.title.strip() or not row.title_np.strip():
            raise OutlineError(f"{path} line {number}: it needs a name in both languages")
        outline.setdefault(row.ch_id, []).append(row)
    for ch_id, rows in outline.items():
        found = sections(rows)
        if not any(row.kind == TOPIC for row in found):
            raise OutlineError(f"{path} {ch_id}: there is no topic")
        for before, after in zip(found, found[1:]):
            if after.page == before.page:       # a page belongs to one section, or a resource would have two topics
                raise OutlineError(f"{path} {ch_id}: {after.title!r} starts on the same page as {before.title!r}")
            if after.page < before.page or after.page_np < before.page_np:
                raise OutlineError(f"{path} {ch_id}: {after.title!r} is not in book order")
    return outline


def check_starts(outline: dict[str, list[Row]], pages: dict[tuple[str, str], ChapterPages]) -> None:
    """Checks that every row starts on a page its chapter has.

    Raises:
        OutlineError: the first row that doesn't, or a chapter without English page numbers.
    """
    for ch_id, rows in outline.items():
        if (ch_id, "en") not in pages:
            raise OutlineError(f"{ch_id} has topics but no page numbers")
        for row in rows:
            for lang, number in (("en", row.page), ("np", row.page_np)):
                if (ch_id, lang) in pages and number not in pages[ch_id, lang].printed:
                    raise OutlineError(f"{ch_id}: {row.title!r} starts on page {number}, "
                                       f"which the {lang} chapter doesn't have")


# ---------- people's answers ----------

@dataclass(frozen=True)
class OutlineAnswer:
    """One reviewer's answer about a chapter's topic list."""

    ch_id: str
    reviewer: str
    verdict: str
    wrong: tuple[int, ...]      # lines the reviewer marked, from 1
    note: str
    version: str                # fingerprint() of the list they saw
    run_id: str
    decided_at: str

    @property
    def key(self) -> str:
        """The chapter it is about."""
        return self.ch_id


def fingerprint(rows: list[Row]) -> str:
    """Changes when anything a reviewer checks changes, so that an approval never covers a list nobody saw."""
    seen = [[row.kind, row.page, row.page_np, row.title, row.title_np] for row in rows]
    return hashlib.sha256(json.dumps(seen, ensure_ascii=False).encode()).hexdigest()[:12]


def make_outline_answer(data: dict, outline: dict[str, list[Row]], decided_at: str) -> OutlineAnswer:
    """Checks a reviewer's answer and returns what to store.

    Args:
        data: ch_id, reviewer, verdict ("right" or "wrong"), wrong (marked lines, from 1) and note.
        outline: the topic lists by chapter.
        decided_at: ISO time.

    Raises:
        ReviewError: a value is missing or not allowed.
    """
    if not isinstance(data, dict) or data.get("ch_id") not in outline:
        raise ReviewError("unknown chapter")
    rows, verdict, wrong = outline[data["ch_id"]], data.get("verdict"), data.get("wrong")
    note = check_person(data.get("reviewer"), data.get("note", ""))
    if verdict not in (RIGHT, WRONG):
        raise ReviewError(f"verdict must be {RIGHT} or {WRONG}")
    # type(): True is an int in Python
    if not isinstance(wrong, list) or any(type(n) is not int or not 1 <= n <= len(rows) for n in wrong) \
            or len(set(wrong)) < len(wrong):
        raise ReviewError(f"the marked lines must be different numbers from 1 to {len(rows)}")
    if verdict == RIGHT and wrong:
        raise ReviewError("a list with marked lines is not right")
    if verdict == WRONG and not wrong and not note:
        raise ReviewError("mark the wrong lines or write a note")
    return OutlineAnswer(data["ch_id"], data["reviewer"], verdict, tuple(sorted(wrong)), note, fingerprint(rows),
                         rows[0].run_id, decided_at)


def _stored(data: dict) -> OutlineAnswer:
    answer = OutlineAnswer(**{**data, "wrong": tuple(data.get("wrong"))})      # None: a TypeError, so a damaged line
    if answer.verdict not in (RIGHT, WRONG):
        raise ValueError("unknown answer")
    return answer


def read_outline_answers(folder: str) -> dict[str, dict[str, OutlineAnswer]]:
    """The latest answer of each reviewer, by chapter. Raises ReviewError for a damaged line."""
    return latest_answers(folder, _stored)


def current_outline_answers(rows: list[Row], answers: dict[str, OutlineAnswer] | None) -> dict[str, OutlineAnswer]:
    """The answers, by reviewer, about the list as it is now. One about an older list says nothing about this one."""
    version = fingerprint(rows)
    return {reviewer: answer for reviewer, answer in (answers or {}).items() if answer.version == version}


def outline_state(rows: list[Row], answers: dict[str, OutlineAnswer] | None) -> str:
    """WAITING, APPROVED, REJECTED or CONFLICT for a topic list as it is now."""
    return combine([answer.verdict == RIGHT for answer in current_outline_answers(rows, answers).values()])
