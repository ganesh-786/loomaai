"""Suggested chapter resources and people's decisions about them.

What: reads and writes the suggestion file (CSV, one row per chapter and item), stores each reviewer's decisions, and
applies the approval rule that decides what a class may see.
Why: "AI output is a suggestion until a human approves it". Nothing here writes to MongoDB: suggestions and decisions
are plain files next to the curated data, so a run can be dropped without touching Looma.
How: imported by appai/cli/match_chapters.py and appai/web_chapters/server.py; no command of its own.
Inputs: eval/chapter-links/<set>.csv and <decisions folder>/<reviewer>.jsonl.
Outputs: Suggestion and Decision objects; the class list of a chapter; the export rows.
Side effects: write_suggestions() creates a file and never overwrites one unless told to. Decisions are stored by
append_answer() of review_log.py.

The approval rule (approval()): the latest decision of every reviewer counts. A resource is approved when at least one
person says it fits, nobody says otherwise and nobody says the grade is wrong. Reviewers who disagree make a
"conflict", which stays out of class until they agree.
"""

import csv
import os
from dataclasses import asdict, dataclass, fields

from .review_log import APPROVED, WAITING, ReviewError, check_person, combine, latest_answers, tally

FITS, PARTLY, NO = "fits", "partly", "no"
VERDICTS = (FITS, PARTLY, NO)
GRADE_ANSWERS = ("yes", "no", "unsure")
WHOLE_CHAPTER = 0                    # page value for an item that belongs to no single page
PROPOSED = "proposed"


class LinkError(ReviewError):
    """A suggestion file or decision is not valid; the message says where."""


@dataclass(frozen=True)
class Suggestion:
    """One suggested resource for one chapter, with everything the page needs, so serving needs no database."""

    run_id: str
    ch_id: str
    chapter_title: str
    chapter_title_np: str
    grade: int
    book_en: str
    first_page_en: int
    pages_en: int
    book_np: str
    first_page_np: int
    pages_np: int
    rank: int
    item_id: str
    ft: str
    src: str
    title: str
    title_np: str
    lang: str
    file: str
    thumb: str
    grade_lo: int | None
    grade_hi: int | None
    grade_check: str
    page: int
    page_score: float
    score: float
    linked_in_looma: str
    status: str

    @property
    def key(self) -> tuple[str, str]:
        """(chapter id, item id): what a decision is about. It stays the same when suggestions are made again."""
        return self.ch_id, self.item_id


@dataclass(frozen=True)
class Decision:
    """One reviewer's answer about one suggestion."""

    ch_id: str
    item_id: str
    reviewer: str
    verdict: str
    page: int           # the page the reviewer chose, or WHOLE_CHAPTER
    page_right: bool    # the suggested page was right; stage A needs at least 80%
    grade_ok: str
    note: str
    run_id: str
    decided_at: str

    @property
    def key(self) -> tuple[str, str]:
        """The key of the suggestion it is about."""
        return self.ch_id, self.item_id


COLUMNS = [field.name for field in fields(Suggestion)]
_INTS = {"grade", "first_page_en", "pages_en", "first_page_np", "pages_np", "rank", "page"}
_OPTIONAL_INTS = {"grade_lo", "grade_hi"}
_FLOATS = {"page_score", "score"}


def _cell(name: str, value: str):
    if name in _INTS:
        return int(value)
    if name in _OPTIONAL_INTS:
        return int(value) if value else None
    return float(value) if name in _FLOATS else value


def read_suggestions(path: str) -> list[Suggestion]:
    """Reads a suggestion file.

    Raises:
        LinkError: wrong columns, a bad value, a repeated chapter-item pair, or a path outside the content folder.
        OSError: the file can't be read.
    """
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise LinkError(f"{path}: columns are {reader.fieldnames}, expected {COLUMNS}")
        rows, seen = [], set()
        for number, row in enumerate(reader, start=2):
            try:
                suggestion = Suggestion(**{name: _cell(name, row[name]) for name in COLUMNS})
            except (TypeError, ValueError) as error:
                raise LinkError(f"{path} line {number}: {error}") from error
            if suggestion.key in seen:
                raise LinkError(f"{path} line {number}: {suggestion.key} is listed twice")
            for name in ("book_en", "book_np", "file", "thumb"):
                value = getattr(suggestion, name)
                if value.startswith("/") or ".." in value.split("/"):
                    raise LinkError(f"{path} line {number}: {name} is outside the content folder")
            if not 1 <= suggestion.page <= suggestion.pages_en:
                raise LinkError(f"{path} line {number}: page {suggestion.page} is not in the chapter")
            seen.add(suggestion.key)
            rows.append(suggestion)
    return rows


def write_suggestions(path: str, suggestions: list[Suggestion], replace: bool = False) -> None:
    """Writes the suggestion file.

    Raises:
        FileExistsError: the file exists and replace is False.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w" if replace else "x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for suggestion in suggestions:
            writer.writerow({name: "" if value is None else value for name, value in asdict(suggestion).items()})


def make_decision(data: dict, suggestions: dict[tuple[str, str], Suggestion], decided_at: str) -> Decision:
    """Checks a reviewer's answer and returns the Decision to store.

    Args:
        data: ch_id, item_id, reviewer, verdict, page, grade_ok and an optional note, as sent by the page.
        suggestions: known suggestions by key.
        decided_at: ISO time.

    Raises:
        ReviewError: a value is missing or not allowed.
    """
    if not isinstance(data, dict):
        raise LinkError("the answer must be an object")
    suggestion = suggestions.get((str(data.get("ch_id")), str(data.get("item_id"))))
    if suggestion is None:
        raise LinkError("unknown suggestion")
    verdict, page, grade_ok = data.get("verdict"), data.get("page"), data.get("grade_ok")
    note = check_person(data.get("reviewer"), data.get("note", ""))
    if verdict not in VERDICTS:
        raise LinkError(f"verdict must be one of {', '.join(VERDICTS)}")
    if type(page) is not int or not WHOLE_CHAPTER <= page <= suggestion.pages_en:   # type(): True is an int
        raise LinkError(f"page must be 0 to {suggestion.pages_en}")
    if grade_ok not in GRADE_ANSWERS:
        raise LinkError(f"grade_ok must be one of {', '.join(GRADE_ANSWERS)}")
    return Decision(suggestion.ch_id, suggestion.item_id, data["reviewer"], verdict, page, page == suggestion.page,
                    grade_ok, note, suggestion.run_id, decided_at)


def _stored(data: dict) -> Decision:
    decision = Decision(**data)
    if decision.verdict not in VERDICTS or decision.grade_ok not in GRADE_ANSWERS:
        raise ValueError("unknown answer")
    return decision


def read_decisions(folder: str) -> dict[tuple[str, str], dict[str, Decision]]:
    """The latest decision of each reviewer, by suggestion key. A missing folder means no decisions yet.

    Raises:
        ReviewError: a line is damaged; the message gives the file and line.
    """
    return latest_answers(folder, _stored)


def approval(decisions: dict[str, Decision] | None) -> str:
    """WAITING, APPROVED, REJECTED or CONFLICT for one suggestion, from each reviewer's latest decision."""
    return combine([d.verdict == FITS and d.grade_ok != "no" for d in (decisions or {}).values()])


def shown_page(suggestion: Suggestion, decisions: dict[str, Decision] | None) -> int:
    """The page a resource is shown on: the newest reviewer's choice, else the suggested page."""
    if not decisions:
        return suggestion.page
    return max(decisions.values(), key=lambda decision: decision.decided_at).page


def class_list(suggestions: list[Suggestion], decisions: dict, preview: bool = False) -> list[tuple[Suggestion, int]]:
    """What a class sees for one chapter, best first, with the page of each resource.

    Args:
        suggestions: the chapter's suggestions.
        decisions: read_decisions().
        preview: also show suggestions nobody has decided on yet (the page then shows a banner). Rejected and
            disputed ones stay hidden.
    """
    allowed = (APPROVED, WAITING) if preview else (APPROVED,)
    shown = [s for s in suggestions if approval(decisions.get(s.key)) in allowed]
    return [(s, shown_page(s, decisions.get(s.key))) for s in sorted(shown, key=lambda s: s.rank)]


def progress(suggestions: list[Suggestion], decisions: dict) -> dict:
    """Counts for the review page and the stage A targets.

    Returns:
        {"total", "reviewed", "approved", "rejected", "conflict", "page_answers", "page_right"}; page_right counts
        reviewers' answers on resources that fit, because the page of a wrong resource means nothing.
    """
    known = {s.key for s in suggestions}
    pages = [d.page_right for key, answers in decisions.items() if key in known
             for d in answers.values() if d.verdict == FITS]
    return {**tally([approval(decisions.get(s.key)) for s in suggestions]), "page_answers": len(pages),
            "page_right": sum(pages)}


def export_rows(suggestions: list[Suggestion], decisions: dict) -> list[dict]:
    """One row per suggestion with its state and every reviewer's answer, for a spreadsheet or a later import."""
    rows = []
    for s in suggestions:
        answers = decisions.get(s.key) or {}
        rows.append({
            "ch_id": s.ch_id, "chapter_title": s.chapter_title, "item_id": s.item_id, "title": s.title, "ft": s.ft,
            "file": s.file, "rank": s.rank, "suggested_page": s.page, "state": approval(answers),
            "page": shown_page(s, answers), "run_id": s.run_id,
            "answers": "; ".join(f"{name}: {d.verdict}, page {d.page}, grade {d.grade_ok}"
                                 + (f", {d.note}" if d.note else "") for name, d in sorted(answers.items()))})
    return rows
