"""Turn search results into what a search page shows.

What: make_card() takes one result (a video or a PDF) and returns the texts and the link of its card: title, grade,
subject, chapter, page or source, the passage that matched, and the score. rank_together() puts videos and PDFs into
one list, best first. coverage() says how much the search covers ("Searching 21 textbook chapters and PDFs and
13 videos.").
Why: the page only draws cards, so another page can show the same results without repeating these rules. The passage
shows a reader why a result matched, and one ranked list puts the best result first whatever its kind
(feat/p5-15-search-demo-ux, the English search demo for Skip).
How: imported by appai/pages/02_Search.py.
Inputs: ItemResult objects of retrieval.py, and the URL where the content folder is served.
Outputs: Card objects, ranked lists and short texts. A field the chunk doesn't have is left out or labelled as
unknown, never guessed.
Side effects: none.
"""

import re
from dataclasses import dataclass

from .chunk_sources import PDF, VIDEO
from .content_resolver import ContentPathError, resolve_url
from .retrieval import ItemResult

# Characters Streamlit's Markdown gives a meaning; titles must show as they are.
MARKDOWN = re.compile(r"([\\`*_{}\[\]()#+\-.!|$~:<>])")
# Most characters of the passage on a card: about three lines in a card on a laptop screen. The whole chunk (about
# 200 tokens) is too long to scan in a list of ten.
PASSAGE_CHARS = 240
ELLIPSIS = "…"
GRADE_UNKNOWN = "Grade not set"  # Looma has no grade for the item (9 of the 13 eval videos, checked 2026-12-03)
# How the coverage line names each kind: (one, many). A PDF item is a textbook chapter or another PDF, such as a
# PhET guide.
NOUNS = {PDF: ("textbook chapter or PDF", "textbook chapters and PDFs"), VIDEO: ("video", "videos")}


@dataclass(frozen=True)
class Card:
    """One result. Either url or problem is set."""

    kind: str            # VIDEO or PDF
    title: str
    subject: str         # "Science › Biology › Cells"; empty when unknown
    chapter: str         # "Chapter 10S04"; empty when Looma has none
    details: list[str]   # short facts, such as "Page 95"
    url: str | None
    problem: str | None  # why there is no link
    grade: str           # "Grade 10", "Grades 9–11", or GRADE_UNKNOWN
    passage: str         # the start of the best chunk, at most PASSAGE_CHARS; empty when the chunk has no text
    score: float         # cosine score of the best chunk; only comparable with the same model's scores


def escape_markdown(text: str) -> str:
    """Returns text that Streamlit shows literally."""
    return MARKDOWN.sub(r"\\\1", text)


def passage(text: str | None, limit: int = PASSAGE_CHARS) -> str:
    """Returns the start of a chunk's text for a card, on one line.

    Whitespace (PDF line breaks included) becomes single spaces. Longer text is cut at the last space that fits and
    ends with "…"; a single word longer than the limit is cut inside the word. The text is not otherwise changed, so
    extraction faults (such as words split by a hyphen) stay visible.

    Args:
        text: the chunk's text; None or blank gives "".
        limit: most characters returned, the "…" included.

    Returns:
        The passage, at most `limit` characters.
    """
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit - len(ELLIPSIS)]
    if " " in cut and flat[len(cut)] != " ":  # the cut fell inside a word: drop that word
        cut = cut[:cut.rindex(" ")]
    return cut.rstrip() + ELLIPSIS


def grade_label(chunk: dict) -> str:
    """Returns the grade text of a chunk: "Grade 10", "Grades 9–11", or GRADE_UNKNOWN when Looma has none."""
    low, high = chunk.get("grade_lo"), chunk.get("grade_hi")
    if low is None and high is None:
        return GRADE_UNKNOWN
    if low is None or high is None or low == high:
        return f"Grade {low if low is not None else high}"
    return f"Grades {low}–{high}"


def rank_together(results: dict[str, list[ItemResult] | None], limit: int) -> list[tuple[str, ItemResult]]:
    """Returns the results of every kind in one list, best score first, at most `limit` long.

    The scores can be compared because every kind was searched with the same model. Equal scores keep the order of
    the kinds in `results`, then each kind's own order.

    Args:
        results: kind -> its results, best first; None when the kind is not indexed.
        limit: most results returned.

    Returns:
        (kind, result) pairs.

    Raises:
        ValueError: limit is less than 1.
    """
    if limit < 1:
        raise ValueError(f"limit {limit} is less than 1")
    merged = [(kind, item) for kind, items in results.items() for item in items or []]
    return sorted(merged, key=lambda pair: pair[1].score, reverse=True)[:limit]  # sorted() is stable


def coverage(counts: dict[str, int | None]) -> str:
    """Returns one sentence saying what the search covers.

    Args:
        counts: kind -> items stored (each video or PDF once); None when the kind is not indexed.

    Returns:
        Such as "Searching 21 textbook chapters and PDFs and 13 videos.", or "Nothing is indexed yet."
    """
    stored = [f"{count} {NOUNS[kind][0] if count == 1 else NOUNS[kind][1]}"
              for kind, count in counts.items() if count]
    missing = [NOUNS[kind][1] for kind, count in counts.items() if count is None]
    if not stored:
        return "Nothing is indexed yet."
    text = f"Searching {' and '.join(stored)}."
    if missing:  # the nouns are plural, so "are"; not capitalize(), which would turn "PDFs" into "pdfs"
        names = " and ".join(missing)
        text += f" {names[0].upper()}{names[1:]} are not indexed yet."
    return text


def _page(chunk: dict) -> str | None:
    """The page students see in the book; the PDF's own number when that is unknown."""
    printed, pdf = chunk.get("printed_pages") or [], chunk.get("pdf_pages") or []
    if printed and printed[0] is not None:
        return f"Page {printed[0]}"
    return f"PDF page {pdf[0]}" if pdf else None


def _subject(chunk: dict) -> str:
    subject = chunk.get("subject") or {}
    return " › ".join(str(subject[key]) for key in ("key1", "key2", "key3", "key4") if subject.get(key))


def _chapter(chunk: dict) -> str:
    chapters = ", ".join(chunk.get("ch_id") or [])
    return f"Chapter {chapters}" if chapters else ""


def _details(chunk: dict) -> list[str]:
    fact = _page(chunk) if chunk.get("source_type") == PDF else chunk.get("src")
    return [fact] if fact else []


def make_card(item: ItemResult, content_url: str) -> Card:
    """Returns the card of one result, from its best chunk.

    Raises:
        ValueError: content_url is not a plain http(s) URL.
    """
    best = item.chunks[0]
    chunk = best.metadata
    url = problem = None
    try:
        url = resolve_url(chunk, content_url)
    except ContentPathError as error:
        problem = str(error)
    name = chunk.get("fn") if chunk.get("source_type") == VIDEO else chunk.get("file")
    return Card(chunk.get("source_type"), item.title or name or "Untitled", _subject(chunk), _chapter(chunk),
                _details(chunk), url, problem, grade_label(chunk), passage(best.text), item.score)
