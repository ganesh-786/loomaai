"""The lesson type: a Looma lesson plan, searched by the text of its slides.

What: reads a lesson from Looma's "lessons" collection. Its own slides have English text and, for most lessons, a
Nepali translation; each language becomes one row. Slides that only show another Looma resource (a video, a textbook
page) have no text of their own and are skipped.
Left out: credit slides (names and dates of the makers) and the slide that lists the teaching strategies for the
teacher; it is the same in every lesson that has it.
How: used through RESOURCE_TYPES (appai/common/resource_types/__init__.py).
"""

import re

from ..html_text import html_lines, parse_html
from .base import CleanText, ResourceFailure, ResourceType, Source, document_source, item_metadata, read_json

LANGUAGE_FIELDS = {"en": "html", "np": "nepali"}  # language -> the slide field that holds its text
CREDITS = re.compile(r"(\d\S* )?((lesson|lp) )?credits?|(lesson )?made by\b.*", re.I)  # first line, "5SS01.05 Credits"
TEACHER_NOTES = re.compile(r"slide order (&|and) teaching strategies", re.I)


def accepts(record: dict) -> bool:
    return record.get("ft") == "lesson" and bool(record.get("mongoID"))


def sources(record: dict) -> list[Source]:
    return [document_source("lessons", record["mongoID"])]


def _is_for_pupils(english: str) -> bool:
    """Whether a slide is part of the lesson itself. Decided on the English text, for both languages."""
    return not (CREDITS.fullmatch(english.split("\n")[0]) or TEACHER_NOTES.search(english))


def clean(data: bytes, path: str) -> list[CleanText]:
    """The slides' text per language, with an empty line between slides.

    The details hold text_slides, the number of slides with text in this language, without credits and notes for the
    teacher (so it can be lower for Nepali, and lower than the lesson's own number of slides), and, for Nepali, who
    translated them: Looma's record says "AI" for most.

    Raises:
        ResourceFailure: "unreadable_file", "bad_lesson" or "empty_text".
    """
    lesson = read_json(data, path)
    if not isinstance(lesson.get("data"), list):
        raise ResourceFailure("bad_lesson", f"{path}: no list of slides")
    slides = [{lang: html_lines(parse_html(slide.get(field) or "")) for lang, field in LANGUAGE_FIELDS.items()}
              for slide in lesson["data"] if isinstance(slide, dict) and slide.get("ft") == "inline"]
    slides = [slide for slide in slides if _is_for_pupils(slide["en"])]
    texts = []
    for lang in LANGUAGE_FIELDS:
        parts = [slide[lang] for slide in slides if slide[lang]]
        if parts:
            details = {"translator": lesson.get("translator")} if lang == "np" else {}
            texts.append(CleanText("\n\n".join(parts), lang, {"text_slides": len(parts), **details}))
    if not texts:
        raise ResourceFailure("empty_text", path)
    return texts


def metadata(record: dict) -> dict:
    return item_metadata(record, "lesson")


LESSON = ResourceType("lessons", accepts, sources, clean, metadata)
