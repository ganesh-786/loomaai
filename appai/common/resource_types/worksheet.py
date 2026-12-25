"""The worksheet type: a one-page Looma exercise sheet (PDF), searched by the text printed on it.

What: reads the PDF's text layer, repairs its Nepali letters, and drops answer lines ("......") and the chapter code.
Not read: text inside pictures. A sheet that is one whole picture fails with "needs_ocr"; there is no OCR yet.
Why the repair: these PDFs (made with Canva, font Noto Sans Devanagari) store some joined Nepali letters under a wrong
code, so वर्गीकरण is read as वगƹकरण. One wrong code always stands for the same letters. The table below was made by
comparing the text with the printed page. A code that is not in it makes the sheet fail with "broken_text_layer".
How: used through RESOURCE_TYPES (appai/common/resource_types/__init__.py).
"""

import posixpath
import re

from ..activity import PageSourceError, extract_page_texts
from ..question_text import text_language
from ..text_cleaning import normalize_unicode, tidy_whitespace
from .base import CleanText, ResourceFailure, ResourceType, Source, item_metadata

CONSONANT = "[\u0915-\u0939]"  # क to ह
CLUSTER = rf"{CONSONANT}\u093c?(?:\u094d{CONSONANT}\u093c?)*"  # consonants written as one letter, such as स्ट
JOINED_LETTERS = str.maketrans({
    "Ė": "म्र", "ȸ": "स्थ", "ȩ": "म्भ", "ȴ": "ष्ट्र", "Ğ": "स्र", "ȡ": "न्न", "ȉ": "त्त", "Ĉ": "ट्र", "ʍ": "ी",
    "ƹ": "ीµ",  # ी with the hook of र् on top; HOOK_R moves the hook
    "ɝ": "ɟ", "ɠ": "ɟ", "ɡ": "ɟ", "ɥ": "ɟ"})  # the same ि in five widths
HALF_S = re.compile(f"×(?={CONSONANT})")  # स्; the × in २×३ is a real multiplication sign
SHORT_I = re.compile(f"ɟ({CLUSTER})")  # printed before its letters, but stored after them
HOOK_R = re.compile(rf"({CLUSTER}[\u093e-\u094c\u0901\u0902]*)µ")  # printed after its letters, but stored before them
NEPALI_WORD = re.compile(r"\S*[\u0900-\u097f]\S*")
WRONG_LETTER = re.compile(r"[^\W\d_a-zA-Z\u0900-\u097f]")
ANSWER_LINE = re.compile(r"[.…_]{4,}")
CHAPTER_CODE = re.compile(r"\d{1,2}[A-Z]{1,3}\d{2}(\.\d{2})?")  # 3SF09.03; the metadata has it as ch_id


def repair_nepali(text: str) -> str:
    """Puts the right letters back in Nepali words; other words keep their letters (3 × 4, 5 µm)."""
    def repair(word: re.Match) -> str:
        fixed = HALF_S.sub("स्", word.group().translate(JOINED_LETTERS))
        return HOOK_R.sub(r"र्\1", SHORT_I.sub(r"\1ि", fixed))
    return NEPALI_WORD.sub(repair, text)


def accepts(record: dict) -> bool:
    return record.get("ft") == "worksheet" and bool(record.get("fn"))


def sources(record: dict) -> list[Source]:
    return [Source(posixpath.join(record.get("fp") or "", record["fn"]), "worksheet")]


def clean(data: bytes, path: str) -> list[CleanText]:
    """The printed text, each line once (a form repeats "Name:" for every picture).

    Raises:
        ResourceFailure: "needs_ocr", "broken_text_layer", or a reason of extract_page_texts.
    """
    try:
        text = "\n".join(extract_page_texts(data))
    except PageSourceError as error:
        raise ResourceFailure(error.reason, f"{path}: {error.detail}") from error
    text = repair_nepali(tidy_whitespace(normalize_unicode(ANSWER_LINE.sub(" ", text))))
    lines = [line for line in dict.fromkeys(text.split("\n")) if line and not CHAPTER_CODE.fullmatch(line)]
    if not lines:
        raise ResourceFailure("needs_ocr", f"{path}: no text layer, the sheet is a picture")
    text = "\n".join(lines)
    wrong = [word for word in NEPALI_WORD.findall(text) if WRONG_LETTER.search(word)]
    if wrong:
        raise ResourceFailure("broken_text_layer", f"{path}: unknown letter codes in {wrong[:5]}")
    return [CleanText(text, text_language(text))]


def metadata(record: dict) -> dict:
    return item_metadata(record, "worksheet")


WORKSHEET = ResourceType("worksheets", accepts, sources, clean, metadata)
