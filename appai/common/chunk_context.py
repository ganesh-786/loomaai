"""Build the CR-meta header that contextual retrieval puts in front of a chunk before it is embedded.

What: finds the numbered sections and activities of a textbook chapter in its page text, works out which ones are in
force where a chunk starts, and writes a short header for the chunk: subject, grade, chapter titles in both languages,
section and activity for textbook chunks; kind, title, topic path and linked chapters for videos and other documents.
Why: a 200-token chunk often loses what it is about ("this process", a table without its heading). A header with
Looma's own metadata gives the embedding model that context. It is the CR-meta option of the 2026-12-10 experiment
(docs/experiments/2026-12-10-retrieval-4-metrics.md §2.2), suggested by the project supervisor. It is deterministic and
offline, so the Box's build can re-run it without an LLM.
How: imported by appai/cli/contextualize_chunks.py. No command of its own.
Inputs: chunk records (looma.chunk/1), page text, and a catalog of chapter titles {ch_id: (English, Nepali)}.
Outputs: headings and header strings. Side effects: none.

The header is written in the chunk's language (Nepali words for a Nepali chunk) with both chapter titles, the chunk's
own language first: English scaffolding on every Nepali chunk would pull its vector toward English.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

SECTION, ACTIVITY = "section", "activity"
MAX_HEADING_CHARS = 80  # longer "headings" are sentences that happen to start with a number (e.g. "4.2 and 4.1, ...")
LOCATE_WORDS = 8        # words of a chunk's start matched against its page; enough to be unique on a textbook page

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER = r"[0-9०-९]{1,2}(?:\s*\.\s*[0-9०-९]{1,2}){1,2}"
_SECTION_LINE = re.compile(rf"^\s*(?P<number>{_NUMBER})\s*\.?\s+(?P<title>\S.*?)\s*$")
# Textbook activities are the chapter's numbered subsections ("Activity 4.5 ...", "क्रियाकलाप 4.5 ...").
_ACTIVITY_LINE = re.compile(rf"^\s*(?:Activity|Activities|क्रियाकलाप)\s+(?P<number>{_NUMBER})\s*[:.]?\s*(?P<title>.*?)\s*$")
_CHAPTER_ID = re.compile(r"^(?P<grade>\d{1,2})(?P<subject>[A-Z]+)\d")

# Looma's chapter-id subject codes (Looma-II chapter ids such as 10S04, 5SS07.03) -> (English, Nepali) names.
SUBJECTS = {"S": ("Science", "विज्ञान"), "SS": ("Social Studies", "सामाजिक अध्ययन"), "M": ("Math", "गणित"),
            "EN": ("English", "अङ्ग्रेजी"), "N": ("Nepali", "नेपाली"), "H": ("Health", "स्वास्थ्य")}
# Field words of the header per chunk language. Chunks say "np" for Nepali.
WORDS = {
    "en": {"grade": "Grade", "chapter": "Chapter", "section": "Section", "activity": "Activity", "topic": "Topic",
           "video": "Video", "document": "Document"},
    "np": {"grade": "कक्षा", "chapter": "पाठ", "section": "खण्ड", "activity": "क्रियाकलाप", "topic": "विषय",
           "video": "भिडियो", "document": "दस्तावेज"},
}
SEPARATORS = ("·", ";", ">", "/", ":")  # never left dangling at the end of a cut header


@dataclass(frozen=True)
class Heading:
    """A numbered section or activity of a textbook chapter, and where it starts (PDF page, character offset)."""

    kind: str
    number: str
    title: str
    page: int
    offset: int


def chapter_number(ch_id: str) -> int | None:
    """The chapter's own number, the last number of its id: 10S04 -> 4, 5SS07.03 -> 3. None if the id has none."""
    numbers = re.findall(r"\d+", ch_id)
    return int(numbers[-1]) if len(numbers) >= 2 else None


def grade_and_subject(ch_id: str) -> tuple[int, str] | None:
    """(grade, subject code) from a chapter id: 10S04 -> (10, "S"). None if the id has another shape."""
    match = _CHAPTER_ID.match(ch_id)
    return (int(match["grade"]), match["subject"]) if match else None


def _number(raw: str) -> str:
    return re.sub(r"\s+", "", raw.translate(_DIGITS))


def _of_chapter(number: str, chapter_no: int | None) -> bool:
    return chapter_no is None or int(number.split(".")[0]) == chapter_no


def find_headings(text: str, chapter_no: int | None, page: int) -> list[Heading]:
    """Numbered sections ("4.2 Deoxyribonucleic acid") and activities ("Activity 4.3 ...") on one page.

    A section line must start with a number of this chapter and a title that doesn't start with a lowercase Latin
    letter and isn't too long to be a heading; figures and tables never match because their lines start with a word.
    With an unknown chapter number no section is trusted, only activities.

    Args:
        text: the page text, lines separated by newlines.
        chapter_no: the chapter's number (chapter_number()), or None.
        page: the PDF page number, kept on each heading.

    Returns:
        The headings in page order.
    """
    headings, offset = [], 0
    for line in text.split("\n"):
        activity = _ACTIVITY_LINE.match(line)
        if activity:
            number = _number(activity["number"])
            if _of_chapter(number, chapter_no):
                headings.append(Heading(ACTIVITY, number, activity["title"], page, offset))
        elif chapter_no is not None:
            section = _SECTION_LINE.match(line)
            if section:
                number, title = _number(section["number"]), section["title"]
                if (_of_chapter(number, chapter_no) and len(title) <= MAX_HEADING_CHARS
                        and not ("a" <= title[0] <= "z") and not title.endswith(",")):
                    headings.append(Heading(SECTION, number, title, page, offset))
        offset += len(line) + 1
    return headings


def locate(chunk_text: str, page_text: str) -> int | None:
    """Character offset in page_text where the chunk starts, matching its first words whatever the line breaks.

    Returns:
        The offset, or None when the chunk's start isn't on the page (the caller then uses the page start).
    """
    wanted = chunk_text.split()[:LOCATE_WORDS]
    if not wanted:
        return None
    words = [(match.group(), match.start()) for match in re.finditer(r"\S+", page_text)]
    for index in range(len(words) - len(wanted) + 1):
        if all(words[index + k][0] == wanted[k] for k in range(len(wanted))):
            return words[index][1]
    return None


def heading_at(headings: Sequence[Heading], page: int, offset: int) -> tuple[Heading | None, Heading | None]:
    """The section and the activity in force at (page, offset): the last of each that starts there or before.

    A new section ends the activity before it, so an activity is only returned if it starts after the section.
    """
    before = [h for h in sorted(headings, key=lambda h: (h.page, h.offset)) if (h.page, h.offset) <= (page, offset)]
    sections = [h for h in before if h.kind == SECTION]
    section = sections[-1] if sections else None
    activities = [h for h in before if h.kind == ACTIVITY
                  and (section is None or (h.page, h.offset) > (section.page, section.offset))]
    return section, (activities[-1] if activities else None)


def _titles(english: str | None, nepali: str | None, lang: str) -> str:
    pair = [title for title in ((nepali, english) if lang == "np" else (english, nepali)) if title]
    return " / ".join(pair)


def build_header(chunk: dict, catalog: dict[str, tuple[str, str]], section: Heading | None,
                 activity: Heading | None) -> str:
    """The CR-meta header of one chunk, in the chunk's language.

    Args:
        chunk: a looma.chunk/1 record (ft, lang, ch_id, title, title_np, subject).
        catalog: chapter titles {ch_id: (English, Nepali)} for the chapters a video or document links to.
        section: the section in force at the chunk (textbook chunks), or None.
        activity: the activity in force at the chunk, or None.

    Returns:
        The header, parts joined with " · ". Parts with no data are left out.
    """
    lang = "np" if chunk.get("lang") == "np" else "en"
    words, nepali = WORDS[lang], lang == "np"
    parts = []
    if chunk.get("ft") == "chapter":
        ids = chunk.get("ch_id") or []
        known = grade_and_subject(ids[0]) if ids else None
        if known and known[1] in SUBJECTS:
            parts.append(SUBJECTS[known[1]][nepali])
        if known:
            parts.append(f"{words['grade']} {known[0]}")
        parts.append(f"{words['chapter']}: {_titles(chunk.get('title'), chunk.get('title_np'), lang)}")
        for heading, word in ((section, words["section"]), (activity, words["activity"])):
            if heading:
                parts.append(f"{word} {heading.number} {heading.title}".rstrip())
        return " · ".join(parts)
    kind = words["video"] if chunk.get("source_type") == "video" else words["document"]
    parts.append(f"{kind}: {_titles(chunk.get('title'), chunk.get('title_np'), lang)}")
    subject = chunk.get("subject") or {}
    path = [subject.get(key) for key in ("key1", "key2", "key3", "key4") if subject.get(key)]
    if path:
        parts.append(f"{words['topic']}: {' > '.join(path)}")
    linked = [_titles(*catalog[ch_id], lang) for ch_id in chunk.get("ch_id") or [] if ch_id in catalog]
    if linked:
        parts.append(f"{words['chapter']}: {'; '.join(linked)}")
    return " · ".join(parts)


def fit_header(header: str, count_tokens: Callable[[str], int], max_tokens: int) -> str:
    """Cuts a header to at most max_tokens of the model's tokenizer, at a word boundary, from the end.

    The end goes first because the header runs from general to specific; what is cut is the most detailed part.

    Raises:
        ValueError: max_tokens is below 1.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens {max_tokens} must be at least 1")
    words = header.split(" ")
    while words and count_tokens(" ".join(words)) > max_tokens:
        words.pop()
    while words and words[-1] in SEPARATORS:
        words.pop()
    return " ".join(words).rstrip(":;/>· ")
