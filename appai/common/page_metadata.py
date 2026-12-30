"""Looma metadata and provenance for each ingested PDF page (fork issue #4, PDF ingest).

What: builds the page record (schema looma.pdf_page/1): where the text came from (file, sha256, PDF page,
printed page, text method, transcript run and review status) and what Looma says about the item (chapter
ids, title, subject keys, language, grade with the source of that grade).
Why: every search result must be traceable to its source and to whether a person checked its text; the team
plan says "only checked pieces are indexed". Looma's grade fields are messy (BOM-prefixed keys, strings,
0/0), so the grade used here records how it was found and keeps the raw values.
Phase 2 Requirement 1 (2026-12-24) adds derived fields next to the curated ones, each with its source, and never
changes a curated value: "grades" (the curated range plus linked chapters' grades: 11 PhET guides linked to
Grade 10 chapters say 6-8 or 7-7), "subjects" (from the textbook of the chapter id, because key1-key4 are empty on
182 chapter pages and say "Math" on 10S08), "lang_source"/"lang_raw" (a detected language is marked so),
"issues" (curation problems to report to the content team) and "validation" (machine checks, separate from the
human "checked" flag).
The "derived" block (2026-12-28) holds tidied copies for embedding, filters and display: titles without stray spaces,
one main subject (a guide linked to one English chapter is still a science guide), a topic path without typos and
"Other ..." catch-alls, the book, the chapter number and the content source. The stored values stay in "looma".
How: imported by appai/cli/ingest_pdfs.py; no command of its own.
Inputs: the activity document, its payload() and the per-page extraction results.
Outputs: plain dicts, written as JSON lines by the CLI.
Side effects: none. Nothing here writes to Mongo; curated fields (cl_lo, cl_hi, ch_id, ...) are only read.
"""

import re
import unicodedata
from collections import Counter

from .activity import parse_looma_int
from .activity_chapter import ChapterActivity

SCHEMA = "looma.pdf_page/1"
GRADE_MIN, GRADE_MAX = 1, 12          # Looma grades; 0 is how many documents say "not set"
GRADE_FIELDS = ("cl_lo", "cl_hi")
BOM = "﻿"                         # 87 pdf/worksheet docs have a key "﻿cl_lo" (local looma-db, 2026-11-27)
SUBJECT_FIELDS = ("key1", "key2", "key3", "key4")
MIN_OFFSET_VOTES = 3                   # printed-page offset needs 3 agreeing footer numbers ...
RUNNER_UP_FACTOR = 2                   # ... and at least twice the votes of the next offset
CONSTANT_NUMBER_SHARE = 0.5            # a number on half the footer lines is footer text, not a page number
# A printed page is at least half its PDF page (front matter is never half a book). OCR often keeps only the
# last digits ("4" for printed 174); without this rule those votes agreed on wrong offsets 54, 174 and 434 in
# 3 of 19 Grade 10 Science chapters, 45 of 108 inferred pages wrong (catalog run 2026-11-27). With it, 4 chapters
# get offset 4 and 15 get none; 0 wrong.
MIN_PRINTED_SHARE = 0.5
FOOTER_NUMBER = re.compile(r"(?<!\d)(\d{1,3})(?!\d)")
# Grade and subject part of a chapter id ("10S" of "10S04", "5SS" of "5SS07.03"); it equals textbooks.prefix.
CHAPTER_PREFIX = re.compile(r"(\d{1,2}[A-Za-z]+)\d{2}")
CHAPTER_NUMBERS = re.compile(r"\d{1,2}[A-Za-z]+(\d{2})(?:\.(\d{2}))?")  # "10S04" -> 04; "5SS07.03" -> 07, 03
TEXT_LAYER_RULES = ("ocr_fragments", "low_devanagari")  # C5/C6 hits recorded in a text-layer page's cleaning
# key1 names a subject in other words than textbooks.subject does (local looma-db, 2026-12-28: 192 maths chapters say
# "Mathematics", 407 english and nepali chapters say "Language").
SUBJECT_NAMES = {"mathematics": {"math"}, "language": {"english", "nepali"}}
TOPIC_FIELDS = ("key2", "key3", "key4")
# Misspelled topics stored in looma-db (2026-12-28), corrected only in the derived topic path; key = lower case.
TOPIC_SPELLING = {"electroagnetism": "Electromagnetism", "meterials": "Materials", "coopeeration": "Cooperation",
                  "mutal help": "Mutual Help", "prefereences": "Preferences", "infrastru ture": "Infrastructure",
                  "humanisim": "Humanism"}
CATCH_ALL = re.compile(r"other(?:\s+(.+))?", re.IGNORECASE)  # "Other Biology" says no more than "Biology"
SMALL_WORDS = {"and", "of", "or", "the", "in", "to"}         # stay lower case inside a topic name
TITLE_EDGE = " :;,-"                                         # left over at the end of some titles ("... गरौं :")


def parse_grade(value) -> int | None:
    """Returns a grade 1-12 from an int, digit string or integral double; None for 0, out of range or text."""
    grade = parse_looma_int(value)
    return grade if grade is not None and GRADE_MIN <= grade <= GRADE_MAX else None


def chapter_grade(chapter_id) -> int | None:
    """Grade of a chapter id such as "10S04" or "11SS04.01", parsed by ChapterActivity's own pattern."""
    if not isinstance(chapter_id, str) or not chapter_id:
        return None
    try:
        return parse_grade(ChapterActivity({"ID": chapter_id}).cl_official)
    except TypeError:  # the id doesn't match ChapterActivity's pattern
        return None


def normalize_ch_ids(item: dict) -> list[str]:
    """Chapter ids of an item as a list: a chapter's own ID; ch_id as string or array (deduplicated) otherwise."""
    if item.get("ft") == "chapter":
        return [item["ID"]] if isinstance(item.get("ID"), str) else []
    raw = item.get("ch_id")
    values = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    return list(dict.fromkeys(value for value in values if isinstance(value, str) and value))


def _grade_field(item: dict, field: str) -> tuple[int | None, bool]:
    """Reads cl_lo or cl_hi and its BOM-prefixed twin; returns (grade, conflict)."""
    plain, prefixed = parse_grade(item.get(field)), parse_grade(item.get(BOM + field))
    if plain is not None and prefixed is not None and plain != prefixed:
        return None, True
    return (plain if plain is not None else prefixed), False


def item_grade(item: dict) -> dict:
    """Grade range of an item and where it came from.

    Order: a chapter's id ("chapter_id"); else valid cl_lo/cl_hi or their BOM twins ("activity_cl"); else the
    range of the linked chapters' grades ("linked_chapters"); else "none".

    Returns:
        {"lo", "hi", "source", "raw" (the grade fields as stored), "conflict" (plain and BOM keys disagree)}.
    """
    raw = {key: item[key] for key in (*GRADE_FIELDS, *(BOM + f for f in GRADE_FIELDS)) if key in item}
    if item.get("ft") == "chapter":
        grade = chapter_grade(item.get("ID"))
        return {"lo": grade, "hi": grade, "source": "chapter_id" if grade else "none", "raw": raw,
                "conflict": False}
    low, low_conflict = _grade_field(item, "cl_lo")
    high, high_conflict = _grade_field(item, "cl_hi")
    conflict = low_conflict or high_conflict
    if not conflict and low is not None and high is not None and low <= high:
        return {"lo": low, "hi": high, "source": "activity_cl", "raw": raw, "conflict": False}
    linked = [grade for grade in map(chapter_grade, normalize_ch_ids(item)) if grade is not None]
    if linked:
        return {"lo": min(linked), "hi": max(linked), "source": "linked_chapters", "raw": raw, "conflict": conflict}
    return {"lo": None, "hi": None, "source": "none", "raw": raw, "conflict": conflict}


def item_grades(item: dict, grade: dict) -> dict:
    """The grades an item serves: its grade range plus any linked chapter grade outside it (problem 1).

    The curated range is kept as stored in item_grade(); this set is what a grade filter should use. When the grade
    itself came from linked chapters, the set is those chapters' grades, not the range between them.

    Args:
        item: the activity document.
        grade: item_grade(item).

    Returns:
        {"grades": sorted grades, "linked": sorted linked chapter grades, "sources": what contributed, in order}.
    """
    linked = sorted({g for g in map(chapter_grade, normalize_ch_ids(item)) if g is not None})
    if grade["source"] == "linked_chapters":
        return {"grades": linked, "linked": linked, "sources": ["linked_chapters"]}
    grades, sources = set(), []
    if grade["lo"] is not None and grade["hi"] is not None:
        grades.update(range(grade["lo"], grade["hi"] + 1))
        sources.append(grade["source"])
    if any(g not in grades for g in linked):
        grades.update(linked)
        sources.append("linked_chapters")
    return {"grades": sorted(grades), "linked": linked, "sources": sources}


def chapter_prefix(chapter_id) -> str | None:
    """Textbook prefix of a chapter id ("10S" for "10S04"), or None for anything else."""
    match = CHAPTER_PREFIX.match(chapter_id) if isinstance(chapter_id, str) else None
    return match.group(1) if match else None


def subject_map(textbooks) -> tuple[dict[str, str], list[dict]]:
    """Maps textbooks.prefix to textbooks.subject (lower case) from textbook documents (read only).

    A prefix with no subject or with two different subjects is left out and reported, never guessed.
    (Local looma-db, 2026-12-24: 58 textbooks, every one with a subject, no prefix with two subjects.)

    Returns:
        ({prefix: subject}, [{"prefix", "reason": "no_subject" | "ambiguous", "subjects"}] sorted by prefix).
    """
    found: dict[str, set] = {}
    for book in textbooks:
        prefix = book.get("prefix")
        if not isinstance(prefix, str) or not prefix:
            continue
        subjects = found.setdefault(prefix, set())
        if isinstance(book.get("subject"), str) and book["subject"].strip():
            subjects.add(book["subject"].strip().lower())
    mapping, problems = {}, []
    for prefix, subjects in sorted(found.items()):
        if len(subjects) == 1:
            mapping[prefix] = next(iter(subjects))
        else:
            problems.append({"prefix": prefix, "reason": "ambiguous" if subjects else "no_subject",
                             "subjects": sorted(subjects)})
    return mapping, problems


def item_subjects(item: dict, subject_by_prefix: dict[str, str]) -> dict:
    """Subjects of an item from its chapter ids' textbooks: a chapter's own, else its linked chapters' (problem 5).

    Returns:
        {"subjects": sorted subjects, "source": "chapter_id" | "linked_chapters" | "none"}.
    """
    prefixes = map(chapter_prefix, normalize_ch_ids(item))
    subjects = sorted({subject_by_prefix[p] for p in prefixes if p in subject_by_prefix})
    if not subjects:
        return {"subjects": [], "source": "none"}
    return {"subjects": subjects, "source": "chapter_id" if item.get("ft") == "chapter" else "linked_chapters"}


def _subject_names(key1) -> set[str]:
    """The textbook subjects a stored key1 can mean: {"math"} for "Mathematics", its own lower case otherwise."""
    name = " ".join(key1.split()).lower() if isinstance(key1, str) else ""
    return SUBJECT_NAMES.get(name, {name} if name else set())


def main_subject(item: dict, subjects: dict) -> tuple[str | None, str]:
    """The one subject a subject filter should use; item_subjects() keeps every linked chapter's subject.

    A chapter takes its textbook's subject (key1 says "Math" on the science chapter 10S08). Any other item takes its
    own key1, so one stray link adds no subject; without a usable key1, the linked chapters' subject if there is only
    one. "Language" can mean two books, so it needs a link to one of them. Nothing is guessed.

    Args:
        item: the activity document.
        subjects: item_subjects(item, ...).

    Returns:
        (subject or None, "chapter_id" | "key1" | "linked_chapters" | "none").
    """
    linked = subjects["subjects"]
    if item.get("ft") == "chapter":
        return (linked[0], "chapter_id") if linked else (None, "none")
    named = _subject_names(item.get("key1"))
    if len(named) == 1:
        return next(iter(named)), "key1"
    possible = [subject for subject in linked if not named or subject in named]
    return (possible[0], "linked_chapters") if len(possible) == 1 else (None, "none")


def clean_title(title) -> str | None:
    """A stored title for display and embedding: single spaces, no separator left at the end; None when empty."""
    if not isinstance(title, str):
        return None
    return " ".join(unicodedata.normalize("NFC", title).split()).rstrip(TITLE_EDGE) or None


def _topic(value) -> str | None:
    """One stored topic key tidied: spaces, catch-all "Other", known typos and letter case; None when it says nothing."""
    text = " ".join(value.split()) if isinstance(value, str) else ""
    catch_all = CATCH_ALL.fullmatch(text)
    if catch_all:
        text = catch_all.group(1) or ""
    text = TOPIC_SPELLING.get(text.lower(), text)
    words = [word[:1].upper() + word[1:] if word.islower() and (index == 0 or word not in SMALL_WORDS) else word
             for index, word in enumerate(text.split())]
    return " ".join(words) or None


def topic_path(item: dict) -> list[str]:
    """Topics of an item from key2-key4, broad to narrow, tidied and without repeats.

    key1 is left out: it is the subject, which main_subject() gives.
    """
    topics: list[str] = []
    for topic in (_topic(item.get(field)) for field in TOPIC_FIELDS):
        if topic and topic.lower() not in (known.lower() for known in topics):
            topics.append(topic)
    return topics


def chapter_numbers(chapter_id) -> tuple[int | None, int | None]:
    """(chapter, lesson) numbers of a chapter id: (4, None) for "10S04", (7, 3) for "5SS07.03"."""
    match = CHAPTER_NUMBERS.fullmatch(chapter_id) if isinstance(chapter_id, str) else None
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2)) if match.group(2) else None


def book_titles(textbooks) -> dict[str, dict]:
    """Maps textbooks.prefix to the book's tidied titles: {"10S": {"en": "Grade 10 Science", "np": ...}}."""
    return {book["prefix"]: {"en": clean_title(book.get("dn")), "np": clean_title(book.get("ndn"))}
            for book in textbooks if isinstance(book.get("prefix"), str) and book["prefix"]}


def derived_fields(item: dict, subjects: dict, book_by_prefix: dict[str, dict]) -> dict:
    """Tidied copies of an item's curated values, for embedding, filters and display.

    The book and chapter number are a chapter's own only: on a PDF they would look like the PDF's own place in a book.

    Args:
        item: the activity document (read only).
        subjects: item_subjects(item, ...).
        book_by_prefix: book_titles() of the textbooks.

    Returns:
        The "derived" block of a page record; a value nobody stored is None (or an empty list), never guessed.
    """
    subject, subject_source = main_subject(item, subjects)
    chapter_id = item.get("ID") if item.get("ft") == "chapter" else None
    book = book_by_prefix.get(chapter_prefix(chapter_id), {})
    chapter_no, lesson_no = chapter_numbers(chapter_id)
    return {"title_en": clean_title(item.get("dn")), "title_np": clean_title(item.get("ndn")),
            "main_subject": subject, "main_subject_source": subject_source, "topics": topic_path(item),
            "book_title_en": book.get("en"), "book_title_np": book.get("np"),
            "chapter_no": chapter_no, "lesson_no": lesson_no, "content_source": clean_title(item.get("src"))}


def _untidy(title) -> bool:
    """Whether a stored title needs tidying; spaces around it are not counted, because no reader sees them."""
    return isinstance(title, str) and bool(title.strip()) and \
        clean_title(title) != unicodedata.normalize("NFC", title).strip()


def metadata_issues(item: dict, grade: dict, grades: dict, subjects: dict) -> list[str]:
    """Curation problems of an item, for the content team; the record keeps working around them.

    Codes: grade_key_conflict (cl_lo and its BOM twin disagree), grade_missing, curated_grade_excludes_linked_chapter,
    lang_missing (a pdf/worksheet without lang), subject_keys_empty (key1-key4 all empty), subject_missing (no
    textbook subject found), chapter_key1_differs_from_textbook_subject (a chapter only: PDFs use finer keys such
    as "Physics", which are not errors; "Mathematics" and "Language" are other names of the same subject),
    title_untidy (dn or ndn has double spaces or a separator at its end), topic_misspelled (a key2-key4 typo listed in
    TOPIC_SPELLING).

    Returns:
        The codes, sorted.
    """
    issues = set()
    if grade.get("conflict"):
        issues.add("grade_key_conflict")
    if grade["source"] == "none":
        issues.add("grade_missing")
    if grade["source"] == "activity_cl" and any(not grade["lo"] <= g <= grade["hi"] for g in grades["linked"]):
        issues.add("curated_grade_excludes_linked_chapter")
    is_chapter = item.get("ft") == "chapter"
    if not is_chapter and not item.get("lang"):
        issues.add("lang_missing")
    if not any(isinstance(item.get(key), str) and item[key].strip() for key in SUBJECT_FIELDS):
        issues.add("subject_keys_empty")
    if not subjects["subjects"]:
        issues.add("subject_missing")
    named = _subject_names(item.get("key1"))
    if is_chapter and subjects["subjects"] and named and not named & set(subjects["subjects"]):
        issues.add("chapter_key1_differs_from_textbook_subject")
    if _untidy(item.get("dn")) or _untidy(item.get("ndn")):
        issues.add("title_untidy")
    if any(isinstance(item.get(field), str) and " ".join(item[field].split()).lower() in TOPIC_SPELLING
           for field in TOPIC_FIELDS):
        issues.add("topic_misspelled")
    return sorted(issues)


def page_validation(record: dict) -> dict:
    """Machine checks of one page record (problem 7). Says nothing about a person's review: that is "checked".

    Flags: empty_text; ocr_fragments / low_devanagari (C5/C6 emptied the text layer and nothing replaced it);
    ocr_text (machine OCR, unchecked); text_layer_garbage / text_layer_cut_off (the text layer failed a check and no
    OCR text was accepted); and the record's metadata issues.

    Returns:
        {"status": "passed" | "flagged", "flags": sorted flags}.
    """
    flags = set(record.get("looma", {}).get("issues") or [])
    if not record.get("text"):
        flags.add("empty_text")
    if record.get("text_method") == "text_layer":
        flags.update(rule for rule in TEXT_LAYER_RULES if rule in (record.get("cleaning") or {}))
        check = record.get("text_check") or {}
        if check.get("trigger") not in (None, "empty") and not check.get("used"):
            flags.add(f"text_layer_{check['trigger']}")
    elif record.get("text_method") == "ocr":
        flags.add("ocr_text")
    return {"status": "flagged" if flags else "passed", "flags": sorted(flags)}


def printed_page_offset(removed_lines: list[dict], pdf_pages: list[int]) -> dict:
    """Votes for the offset between PDF page and printed page using numbers in removed footer lines.

    The PDFs define no page labels and OCR keeps the footer number on only some pages (7 of 38 in the
    10S04 pilot), so each number n on a removed line votes for offset = pdf_page - n.

    Args:
        removed_lines: the cleaning report's removed lines ({"page_index", "line", ...}).
        pdf_pages: PDF page number for each page_index.

    A number found on at least half of the removed running lines is part of the footer's own text (the 10
    of "Grade 10") and does not vote; counting it let offset 4 lose 4:3 on the pilot (changed 2026-11-27).
    A number below half its PDF page is a truncated OCR fragment and does not vote either.

    Returns:
        {"offset": int or None, "votes": top votes, "runner_up": next votes, "ignored_numbers": [...]}.
        The offset is None unless the top offset has 3+ votes and at least twice the runner-up's.
    """
    running_lines = [r for r in removed_lines if r.get("rule") == "running_line"]
    lines_with = Counter(n for r in running_lines for n in set(int(x) for x in FOOTER_NUMBER.findall(r["line"])))
    ignored = sorted(n for n, count in lines_with.items() if count >= CONSTANT_NUMBER_SHARE * len(running_lines))
    votes: Counter = Counter()
    for removed in removed_lines:
        pdf_page = pdf_pages[removed["page_index"]]
        for number in map(int, FOOTER_NUMBER.findall(removed["line"])):
            if removed.get("rule") == "running_line" and number in ignored:
                continue
            if number < 1 or number < pdf_page * MIN_PRINTED_SHARE:
                continue  # a truncated number ("4" for printed 174) is not a page number
            votes[pdf_page - number] += 1
    ranked = votes.most_common(2)
    top = ranked[0] if ranked else (None, 0)
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    accepted = top[1] >= MIN_OFFSET_VOTES and top[1] >= RUNNER_UP_FACTOR * runner_up
    return {"offset": top[0] if accepted else None, "votes": top[1], "runner_up": runner_up,
            "ignored_numbers": ignored}


def resolve_printed_page(pdf_page: int, transcript_printed: str | None, offset_vote: dict) -> tuple[int | None, str]:
    """Printed page for display: the transcript's number, else PDF page minus the voted offset, else none.

    Links keep using the PDF page, because Looma's viewer opens a chapter at chapters.pn (a PDF page).

    Returns:
        (printed page or None, "transcript" | "footer_offset" | "none").
    """
    from_transcript = parse_looma_int(transcript_printed)
    if from_transcript is not None and from_transcript >= 1:
        return from_transcript, "transcript"
    offset = offset_vote.get("offset")
    if offset is not None and pdf_page - offset >= 1:
        return pdf_page - offset, "footer_offset"
    return None, "none"


def build_page_record(*, run_id: str, item: dict, base: dict, lang: str | None, relative_path: str,
                      file_sha256: str, pdf_page: int, printed_page: tuple[int | None, str], text: str,
                      fallback_reason: str | None, transcript, cleaning: dict, lang_source: str | None = None,
                      subject_by_prefix: dict[str, str] | None = None,
                      book_by_prefix: dict[str, dict] | None = None) -> dict:
    """Builds one page record (schema looma.pdf_page/1).

    Args:
        run_id: the ingest run.
        item: the activity document (read only).
        base: the activity's payload() (collection, source_id, title) as embed.py already uses it.
        lang: the language read ("en" for a chapter's English textbook pages; activities.lang otherwise).
        relative_path / file_sha256 / pdf_page: the source file and page.
        printed_page: (number, source) from resolve_printed_page().
        text: the cleaned text.
        fallback_reason: why the text layer was used instead of a transcript, or None.
        transcript: the TranscriptPage used, or None.
        cleaning: what the cleaning step did to this page.
        lang_source: where lang came from ("edition", "activity", "detected_script", "none"); derived when None.
        subject_by_prefix: subject_map() of the textbooks; None means no subject is known.
        book_by_prefix: book_titles() of the textbooks; None means no book title is known.

    Returns:
        The record dict; "checked" is True only for an approved transcript. "sample_check", "duplicate_group" and
        "text_check" are None here; the ingest fills them after all pages of the run are read, then recomputes
        "validation".
    """
    review_status = transcript.review_status if transcript else "unchecked"
    grade = item_grade(item)
    grades = item_grades(item, grade)
    subjects = item_subjects(item, subject_by_prefix or {})
    if lang_source is None:
        lang_source = "edition" if item.get("ft") == "chapter" else "activity" if lang else "none"
    record = {
        "schema": SCHEMA,
        "run_id": run_id,
        "record_id": f"{base['source_id']}:{lang or 'unknown'}:p{pdf_page}",
        "source": {"collection": base["collection"], "item_id": base["source_id"], "ft": item.get("ft"),
                   "file": relative_path, "file_sha256": file_sha256, "pdf_page": pdf_page,
                   "printed_page": printed_page[0], "printed_page_source": printed_page[1]},
        "looma": {"ch_id": normalize_ch_ids(item), "dn": base.get("title"), "ndn": item.get("ndn"), "lang": lang,
                  "subject": {field: item.get(field) for field in SUBJECT_FIELDS}, "grade": grade,
                  "linked_chapter_grades": grades["linked"], "grades": grades["grades"],
                  "grades_source": grades["sources"], "subjects": subjects["subjects"],
                  "subject_source": subjects["source"], "lang_source": lang_source, "lang_raw": item.get("lang"),
                  "issues": metadata_issues(item, grade, grades, subjects)},
        "derived": derived_fields(item, subjects, book_by_prefix or {}),
        "text": text,
        "text_method": "transcript" if transcript else "text_layer",
        "fallback_reason": fallback_reason,
        "transcript": ({"run": transcript.run, "model": transcript.model, "review_status": transcript.review_status,
                        "line": transcript.line_no} if transcript else None),
        "review_status": review_status,
        "checked": review_status == "approved",
        "sample_check": None,
        "cleaning": cleaning,
        "quality": {"chars": len(text), "words": len(text.split())},
        "duplicate_group": None,
        "text_check": None,
    }
    record["validation"] = page_validation(record)
    return record
