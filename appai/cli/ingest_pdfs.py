"""Ingest Looma PDFs page by page: plumbing, cleaning and metadata (fork issues #2, #3, #4).

What: for textbook chapters (the page range of each requested language edition), `pdf` and `worksheet` activities,
reads each page from a
local copy of Looma's content folder, uses a reviewed transcript for a page when one exists, cleans the text
and writes one JSON record per page with Looma metadata and provenance, plus a run report.
Why: main's embed path downloads every PDF, joins its pages, and writes cl_lo/cl_hi back into Mongo. This step
keeps page numbers and provenance, writes nothing to Mongo or Qdrant, and leaves embed.py unchanged.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.ingest_pdfs --content-dir data/content --ch-id 10S04 --linked            # dry run
    python -m appai.cli.ingest_pdfs --content-dir data/content --ch-id 10S04 --linked --write \\
        --transcripts <transcript run folder> [--allow-unreviewed]
    python -m appai.cli.ingest_pdfs --content-dir data/content --ch-id 10S04 --ch-id 5SS07.03 --lang en np --write
    Selection: --ch-id (repeatable; --linked adds the pdf/worksheet items whose ch_id has it), --activity-id
    (repeatable), or --all. Languages: --lang en (the default), np, or both. A chapter is read once per requested
    edition (English: textbooks.fn, chapters.pn/len; Nepali: textbooks.nfn, chapters.npn/nlen); a pdf/worksheet is
    read when its own lang is requested ("both" and a missing lang count as English, as before). Other items are
    reported as language_not_in_scope. Nepali pages are OCR'd scans with a footer garbled differently on each page,
    so they are cleaned with rules C2a/C2b of text_cleaning.py (the 10 neighbouring pages of the book help find the
    footer); English pages are cleaned exactly as before. A scanned page whose text layer is OCR scraps of a picture
    (rule C5) keeps its record with empty text, so the chunker skips it; the report lists it under
    ocr_fragment_pages. A digital page with as many short lines (maths: "a)", "x = 5") keeps its text and is listed
    under short_line_pages_kept. A Nepali text-layer page under 40% Devanagari letters (rule C6, OCR in the wrong
    script) is emptied too, under low_devanagari_pages.
    A chapter is read from its whole textbook, or from its single-chapter PDF (content/chapters/) without the book.
    Phase 2 Requirement 1 fixes (2026-12-24), after all pages are read:
    - OCR fallback (--ocr, runs of appai/cli/ocr_pages.py): the text layer stays the source of every page; a page's
      OCR text replaces it only when the layer is empty, garbage or cut off AND the OCR text passes its own gates
      (appai/common/ocr_text.py). OCR text is cleaned with the same rules as the layer (C1-C4, plus C2a/C2b for
      Nepali) and gated by C5/C6. The page then says text_method "ocr" and keeps the decision in text_check.
    - Duplicates: items of one language with nearly the same text share a duplicate_group (none is dropped).
    - Metadata: grade set, subjects from the textbooks collection, detected language for a pdf/worksheet without
      lang, curation issues and per-page validation flags (appai/common/page_metadata.py).
    - Sample checks: --sample-check <transcript run>=<answer sheet> records on that run's pages how many pages of a
      random sample a person found correct. It describes the run, so a page's own "checked" flag doesn't change.
    - Tables: where each table of a transcript page sits in the text and which row is its header, also when the table
      goes on from the page before (appai/common/table_headers.py). The text itself doesn't change.
Inputs: MONGO_URI (default mongodb://localhost:47017, as in the Makefile), MONGO_DB (looma), CONTENT_DIR or
    --content-dir (Looma's content layout), transcript run folders, TRANSCRIPTS_ALLOW_UNREVIEWED=1 or
    --allow-unreviewed, OCR run folders (--ocr), CODE_COMMIT (recorded in the report).
Outputs: with --write, <out>/<run_id>/pages.jsonl and report.json (default out: data/ingest, gitignored).
    Without --write nothing is written; the summary is printed.
Side effects: reads Mongo (activities, chapters, textbooks: find/find_one/ping only) and local files. No network
    besides Mongo; no downloads.
Exit codes: 0 done; 1 done but some items failed (see report items); 2 configuration or infrastructure error.
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import platform
import re
import resource
import sys
import time
from collections import Counter

import fitz
from bson import ObjectId
from bson.errors import InvalidId
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from ..common.activity import PageSourceError, extract_page_texts, is_scanned_page
from ..common.activity_chapter import ChapterActivity
from ..common.activity_pdf import PdfActivity
from ..common import near_duplicates, ocr_text
from ..common.near_duplicates import duplicate_groups
from ..common.ocr_text import build_lexicon, choose_page_text, load_ocr_runs
from ..common.page_metadata import (SCHEMA, book_titles, build_page_record, page_validation, printed_page_offset,
                                    resolve_printed_page, subject_map)
from ..common.table_headers import item_tables
from ..common.text_cleaning import (clean_text_layer_pages, clean_transcript_text, low_devanagari, ocr_fragments,
                                    script_language)
from ..common.transcripts import load_transcript_runs

logger = logging.getLogger(__name__)

ITEM_TYPES = ("chapter", "pdf", "worksheet")
LINKED_TYPES = ("pdf", "worksheet")
LANGS = ("en", "np")                    # Looma's language codes (activities.lang); the order of --lang runs
IN_SCOPE_LANGS = ("en", "both", None)   # what counts as English; "both" items hold English text too
SKIP_REASONS = {"no_page_range", "no_english_textbook", "no_nepali_textbook", "language_not_in_scope",
                "type_not_in_scope"}  # data facts
# Pages each side of a Nepali chapter read only to find its running footer (C2a). A Grade 5 Social Studies chapter
# is 3-6 pages; with 10 neighbours on each side the footer was found on 5SS07.03 (0 of 6 removed without them).
CONTEXT_PAGES = 10
DEFAULT_MONGO_URI = "mongodb://localhost:47017"   # Makefile:12
DEFAULT_OUT_DIR = os.path.join("data", "ingest")
MONGO_TIMEOUT_MS = 5000
SAMPLE_RESULT = re.compile(r"(\d+) correct, (\d+) wrong")   # the result line of a review sheet's answers
SAMPLE_MARKED = re.compile(r"(\d+) of (\d+) marked")
SAMPLE_PASS_SHARE = 0.9   # the pass marks fixed before the 2026-12-26 checks: 22 of 24 and 12 of 13 pages


class ConfigError(Exception):
    """A setting or argument is wrong; the message says how to fix it (exit code 2)."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments; environment variables give the defaults."""
    parser = argparse.ArgumentParser(description="Ingest Looma PDFs page by page (dry run unless --write).")
    parser.add_argument("--ch-id", action="append", default=[], help="chapter id, e.g. 10S04 (repeatable)")
    parser.add_argument("--linked", action="store_true", help="also ingest pdf/worksheet items linked to --ch-id")
    parser.add_argument("--activity-id", action="append", default=[], help="activities _id (repeatable)")
    parser.add_argument("--all", action="store_true", help="every chapter, pdf and worksheet activity")
    parser.add_argument("--lang", nargs="+", choices=LANGS, default=["en"],
                        help="language editions to read: en (default), np, or both")
    parser.add_argument("--content-dir", default=os.environ.get("CONTENT_DIR"), help="Looma content folder")
    parser.add_argument("--transcripts", action="append", default=[], help="transcript run folder (repeatable)")
    parser.add_argument("--ocr", action="append", default=[],
                        help="OCR run folder from appai.cli.ocr_pages (repeatable); used only where the layer fails")
    parser.add_argument("--allow-unreviewed", action="store_true",
                        default=os.environ.get("TRANSCRIPTS_ALLOW_UNREVIEWED") == "1",
                        help="use unreviewed transcripts too (rejected ones never)")
    parser.add_argument("--sample-check", action="append", default=[], metavar="RUN=FILE",
                        help="answer sheet of a person's sample check of a transcript run (repeatable)")
    parser.add_argument("--write", action="store_true", help="write pages.jsonl and report.json")
    parser.add_argument("--out", default=os.environ.get("INGEST_OUT_DIR", DEFAULT_OUT_DIR), help="output root")
    parser.add_argument("--run-id", help="override the generated run id")
    parser.add_argument("--mongo-uri", default=os.environ.get("MONGO_URI", DEFAULT_MONGO_URI))
    parser.add_argument("--mongo-db", default=os.environ.get("MONGO_DB", "looma"))
    args = parser.parse_args(argv)
    args.lang = [lang for lang in LANGS if lang in args.lang]  # fixed order, no repeats
    return args


def check_content_dir(content_dir: str | None) -> str:
    """Fails fast when the content folder is unset, missing or empty (on this machine use data/content)."""
    if not content_dir:
        raise ConfigError("set CONTENT_DIR or --content-dir to a copy of Looma's content folder")
    if not os.path.isdir(content_dir) or not os.listdir(content_dir):
        raise ConfigError(f"content folder {content_dir!r} is missing or empty")
    return content_dir


def load_sample_checks(specs: list[str], loaded_runs: set[str]) -> dict[str, dict]:
    """Reads the answer sheets of sample checks: how many pages of a transcript run a person checked and found correct.

    Args:
        specs: "<transcript run>=<answer sheet>" values; the sheet has a line "N correct, M wrong".
        loaded_runs: names of the transcript runs in use.

    Returns:
        {run: {"run", "pages_checked", "pages_correct", "passed", "evidence" (file name), "evidence_sha256"}}.

    Raises:
        ConfigError: a sheet that can't be read, has no result or is unfinished, or a run that isn't loaded. A wrong
            claim that pages were checked is worse than no claim, so the ingest stops.
    """
    checks: dict[str, dict] = {}
    for spec in specs:
        run_name, separator, path = spec.partition("=")
        if not (run_name and separator and path):
            raise ConfigError(f"--sample-check {spec!r}: use <transcript run>=<answer sheet>")
        if run_name not in loaded_runs or run_name in checks:
            raise ConfigError(f"--sample-check: run {run_name!r} is not loaded with --transcripts, or is given twice")
        try:
            with open(path, "rb") as handle:
                data = handle.read()
            sheet = data.decode("utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise ConfigError(f"--sample-check {path}: {error}") from error
        result, marked = SAMPLE_RESULT.search(sheet), SAMPLE_MARKED.search(sheet)
        correct, wrong = map(int, result.groups()) if result else (0, 0)
        if not correct + wrong:
            raise ConfigError(f"--sample-check {path}: no line with 'N correct, M wrong'")
        if marked and marked.group(1) != marked.group(2):
            raise ConfigError(f"--sample-check {path}: the check is not finished ({marked.group(0)})")
        checks[run_name] = {"run": run_name, "pages_checked": correct + wrong, "pages_correct": correct,
                            "passed": correct >= SAMPLE_PASS_SHARE * (correct + wrong),
                            "evidence": os.path.basename(path), "evidence_sha256": hashlib.sha256(data).hexdigest()}
    return checks


def select_items(db, args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    """Finds the activities to ingest.

    Returns:
        (activity documents sorted by _id, item reports for requests that matched nothing).
    """
    if not (args.ch_id or args.activity_id or args.all):
        raise ConfigError("choose items with --ch-id, --activity-id or --all")
    try:
        object_ids = [ObjectId(value) for value in args.activity_id]
    except (InvalidId, TypeError) as error:
        raise ConfigError(f"--activity-id: {error}") from error

    found: dict[str, dict] = {}
    missing: list[dict] = []
    for chapter_id in args.ch_id:
        chapters = list(db.activities.find({"ft": "chapter", "ID": chapter_id}))
        if not chapters:
            missing.append({"item_id": None, "requested": chapter_id, "ft": "chapter", "status": "failed",
                            "reason": "chapter_activity_not_found", "detail": chapter_id, "pages": 0})
        found.update((str(doc["_id"]), doc) for doc in chapters)
        if args.linked:
            linked = db.activities.find({"ft": {"$in": list(LINKED_TYPES)}, "ch_id": chapter_id})
            found.update((str(doc["_id"]), doc) for doc in linked)
    if object_ids:
        by_id = {str(doc["_id"]): doc for doc in db.activities.find({"_id": {"$in": object_ids}})}
        for object_id in object_ids:
            if str(object_id) not in by_id:
                missing.append({"item_id": str(object_id), "ft": None, "status": "failed",
                                "reason": "activity_not_found", "detail": str(object_id), "pages": 0})
        found.update(by_id)
    if args.all:
        found.update((str(doc["_id"]), doc) for doc in db.activities.find({"ft": {"$in": list(ITEM_TYPES)}}))
    return [found[key] for key in sorted(found)], missing


def _activity_for(item: dict):
    return ChapterActivity(item) if item.get("ft") == "chapter" else PdfActivity(item)


def _in_scope(lang: str | None, langs: tuple[str, ...]) -> bool:
    """Whether a pdf/worksheet's own lang was requested; "both" and a missing lang count as English."""
    return ("en" in langs and lang in IN_SCOPE_LANGS) or (lang in langs and lang not in IN_SCOPE_LANGS)


def _context_texts(data: bytes, first_page: int, last_page: int) -> list[str]:
    """Text of up to CONTEXT_PAGES pages before and after a chapter in its book (C2a); never cleaned or stored."""
    with fitz.open(stream=data, filetype="pdf") as document:
        page_count = document.page_count
    before = (max(1, first_page - CONTEXT_PAGES), first_page - 1)
    after = (last_page + 1, min(page_count, last_page + CONTEXT_PAGES))
    return [text for low, high in (before, after) if low <= high for text in extract_page_texts(data, low, high)]


def ingest_item(item: dict, db, content_dir: str, transcripts, allow_unreviewed: bool,
                run_id: str, langs: tuple[str, ...] = ("en",), edition: str = "en",
                subject_by_prefix: dict[str, str] | None = None,
                book_by_prefix: dict[str, dict] | None = None) -> tuple[list[dict], dict, dict]:
    """Plumbing, cleaning and metadata for one activity (for a chapter: one language edition of it).

    Args:
        langs: the requested languages (--lang); a pdf/worksheet whose lang is not among them is skipped.
            A pdf/worksheet without lang is read as English, as before; if its script says Nepali and Nepali was
            not requested, it is skipped after reading ("language_not_in_scope", detail "detected np").
        edition: for a chapter, the edition to read ("en" or "np"); ignored for other items.
        subject_by_prefix: page_metadata.subject_map() of the textbooks collection.
        book_by_prefix: page_metadata.book_titles() of the textbooks collection.

    Returns:
        (page records, item report, cleaning details {"removed_lines", "hyphens"} with PDF page numbers).
    """
    is_chapter = item.get("ft") == "chapter"
    lang = edition if is_chapter else item.get("lang")
    report = {"item_id": str(item["_id"]), "ft": item.get("ft"), "dn": item.get("dn"), "lang": lang, "status": "ok",
              "reason": None, "detail": None, "pages": 0}
    details = {"removed_lines": [], "hyphens": []}

    def stop(reason: str, detail: str) -> tuple[list[dict], dict, dict]:
        report.update(status="skipped" if reason in SKIP_REASONS else "failed", reason=reason, detail=detail)
        return [], report, details

    if item.get("ft") not in ITEM_TYPES:
        return stop("type_not_in_scope", str(item.get("ft")))
    if not is_chapter and not _in_scope(lang, langs):
        return stop("language_not_in_scope", str(lang))
    try:
        activity = _activity_for(item)
    except TypeError:  # ChapterActivity's id pattern did not match
        return stop("bad_chapter_id", str(item.get("ID")))
    try:
        source = activity.page_source(db, content_dir, lang=edition) if is_chapter else \
            activity.page_source(db, content_dir)
        with open(source.path, "rb") as handle:
            data = handle.read()
        texts = extract_page_texts(data, source.first_page, source.last_page)
    except PageSourceError as error:
        return stop(error.reason, error.detail)
    except FileNotFoundError:
        return stop("missing_file", source.relative_path)
    except OSError as error:  # a folder, no permission, I/O error
        return stop("unreadable_file", f"{source.relative_path}: {error}")
    lang_source = "edition" if is_chapter else "activity" if lang else "none"
    detected = None if is_chapter or lang else script_language("\n".join(texts))
    if detected:  # recorded as detected, never written back; the missing lang is reported as an issue
        lang, lang_source = detected, "detected_script"
        report["lang"] = lang
        if lang not in langs:
            return stop("language_not_in_scope", f"detected {lang}")
    nepali = lang == "np"
    try:
        context = _context_texts(data, source.first_page, source.last_page) if nepali and is_chapter else []
    except PageSourceError as error:
        return stop(error.reason, error.detail)

    file_sha256 = hashlib.sha256(data).hexdigest()
    pdf_pages = list(range(source.first_page, source.first_page + len(texts)))
    # English keeps the reviewed C2 rules unchanged; Nepali OCR pages add C2a (book context) and C2b (garbled footers).
    cleaned, cleaning = clean_text_layer_pages(texts, context_pages=context, partial_edge_match=nepali)
    offset_vote = printed_page_offset(cleaning["removed_lines"], pdf_pages)
    base = activity.payload() if "dn" in item else {"collection": "activities", "source_id": str(item["_id"]),
                                                     "title": None}
    records, methods, raw_texts = [], Counter(), []
    for index, pdf_page in enumerate(pdf_pages):
        choice = transcripts.choose(source.relative_path, file_sha256, pdf_page, allow_unreviewed)
        removed = [r for r in cleaning["removed_lines"] if r["page_index"] == index]
        hyphens = [h for h in cleaning["hyphens"] if h["page_index"] == index]
        details["removed_lines"] += [{"pdf_page": pdf_page, "line": r["line"], "rule": r["rule"]} for r in removed]
        details["hyphens"] += [{"pdf_page": pdf_page, "parts": h["parts"], "result": h["result"]} for h in hyphens]
        if choice.page:
            text, markers = clean_transcript_text(choice.page.text)
            page_cleaning = {"markers": markers}
        else:
            text = cleaned[index]
            page_cleaning = {"lines_removed": len(removed),
                             "hyphens_joined": sum(1 for h in hyphens if h["result"] == "joined"),
                             "hyphens_kept": sum(1 for h in hyphens if h["result"] == "kept_hyphen")}
            fragments = ocr_fragments(text)
            # C5 is about OCR. A digital page's text is exact, however short its lines: the rule emptied 23 of 148
            # English maths pages that hold real text (2026-12-26). Kept, and counted in the report.
            if fragments and not is_scanned_page(data, pdf_page):
                page_cleaning["short_lines_kept"] = fragments
                fragments = None
            wrong_script = low_devanagari(text) if nepali and not fragments else None
            if fragments:  # C5: not embedded, but kept and reported, never dropped silently
                text = ""
                page_cleaning["ocr_fragments"] = fragments
            elif wrong_script:  # C6: the same, for a Nepali page OCR'd in the wrong script
                text = ""
                page_cleaning["low_devanagari"] = wrong_script
        printed = resolve_printed_page(pdf_page, choice.page.printed_page if choice.page else None, offset_vote)
        records.append(build_page_record(
            run_id=run_id, item=item, base=base, lang=lang, relative_path=source.relative_path,
            file_sha256=file_sha256, pdf_page=pdf_page, printed_page=printed, text=text,
            fallback_reason=choice.fallback_reason, transcript=choice.page, cleaning=page_cleaning,
            lang_source=lang_source, subject_by_prefix=subject_by_prefix, book_by_prefix=book_by_prefix))
        raw_texts.append(choice.page.text if choice.page else None)
        methods[records[-1]["text_method"]] += 1
    # Cleaning drops the [Table] marks, so the tables are recorded here, over the whole item: one can go on for pages.
    tables = item_tables(zip(pdf_pages, (record["text"] for record in records), raw_texts), file_sha256)
    for record in records:
        record["tables"] = tables[record["source"]["pdf_page"]]
    report.update(pages=len(records), file=source.relative_path, file_sha256=file_sha256,
                  page_range=[pdf_pages[0], pdf_pages[-1]], methods=dict(methods), printed_page_offset=offset_vote,
                  grade_source=records[0]["looma"]["grade"]["source"], lang_source=lang_source,
                  grades=records[0]["looma"]["grades"], issues=records[0]["looma"]["issues"])
    return records, report, details


def build_lexicons(records: list[dict]) -> dict[str, frozenset[str]]:
    """One lexicon per language (en, np) from the run's text-layer and transcript pages, never from OCR text.

    Per language, so adding Nepali never changes an English decision.
    """
    texts: dict[str, list[str]] = {}
    for record in records:
        if record["looma"]["lang"] in LANGS and record["text_method"] in ("text_layer", "transcript"):
            texts.setdefault(record["looma"]["lang"], []).append(record["text"])
    return {lang: build_lexicon(pages) for lang, pages in sorted(texts.items())}


def _ocr_gate(nepali: bool):
    """C5 (and C6 for Nepali) applied to an OCR text: an OCR text the text layer would fail is not used either."""
    def check(text: str) -> str | None:
        if ocr_fragments(text):
            return "ocr_fragments"
        return "low_devanagari" if nepali and low_devanagari(text) else None
    return check


def _ocr_candidates(index, file: str, file_sha256: str, pages: list[int], nepali: bool,
                    is_chapter: bool) -> dict[int, dict]:
    """Cleaned OCR text per page and variant for one item's pages, cleaned like the text layer.

    Returns:
        {pdf_page: {variant: {"text", "page" (the OcrPage), "lines_removed"}}}.
    """
    by_variant: dict[str, dict] = {}
    for page in pages:
        for variant, ocr_page in index.variants(file, file_sha256, page).items():
            by_variant.setdefault(variant, {})[page] = ocr_page
    found: dict[int, dict] = {}
    for variant, ocr_pages in sorted(by_variant.items()):
        texts = [ocr_pages[page].text if page in ocr_pages else "" for page in pages]
        context = []
        if nepali and is_chapter:  # C2a needs the book's neighbouring pages, as for the text layer
            around = [*range(max(1, pages[0] - CONTEXT_PAGES), pages[0]),
                      *range(pages[-1] + 1, pages[-1] + CONTEXT_PAGES + 1)]
            context = [page.text for page in (index.variants(file, file_sha256, p).get(variant) for p in around)
                       if page]
        cleaned, report = clean_text_layer_pages(texts, context_pages=context, partial_edge_match=nepali)
        removed = Counter(line["page_index"] for line in report["removed_lines"])
        for position, page in enumerate(pages):
            if page in ocr_pages:
                found.setdefault(page, {})[variant] = {"text": cleaned[position], "page": ocr_pages[page],
                                                       "lines_removed": removed[position]}
    return found


def apply_text_checks(records: list[dict], ocr_index, lexicons: dict[str, frozenset[str]]) -> None:
    """Judges every text-layer page and uses OCR text where the text layer fails (records are changed in place).

    A transcript page is never touched. A page whose language has no lexicon (lang unknown) is not judged.
    """
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        key = (record["source"]["item_id"], str(record["looma"]["lang"]), record["source"]["file"])
        groups.setdefault(key, []).append(record)
    for (_, lang, file), group in sorted(groups.items()):
        lexicon = lexicons.get(lang)
        if lexicon is None:
            continue
        group.sort(key=lambda record: record["source"]["pdf_page"])
        nepali = lang == "np"
        candidates = _ocr_candidates(ocr_index, file, group[0]["source"]["file_sha256"],
                                     [record["source"]["pdf_page"] for record in group], nepali,
                                     group[0]["source"]["ft"] == "chapter")
        for record in group:
            if record["text_method"] != "text_layer":
                continue
            options = candidates.get(record["source"]["pdf_page"], {})
            decision = choose_page_text(record["text"], {v: o["text"] for v, o in options.items()}, lexicon,
                                        _ocr_gate(nepali))
            text = decision.pop("text")
            if decision["used"]:
                chosen = options[decision["variant"]]
                decision["ocr_source"] = {"run": chosen["page"].run, "engine": chosen["page"].engine,
                                          "variant": decision["variant"], "dpi": chosen["page"].dpi,
                                          "langs": chosen["page"].langs}
                record["text"], record["text_method"] = text, "ocr"
                dropped = decision["ocr"][decision["variant"]]["dropped_lines"]
                record["cleaning"]["ocr"] = {"lines_removed": chosen["lines_removed"], "garbage_lines_dropped": dropped}
                record["quality"] = {"chars": len(text), "words": len(text.split())}
            record["text_check"] = decision


def assign_duplicate_groups(records: list[dict]) -> list[dict]:
    """Gives items of one language with nearly the same text one duplicate_group; returns the pairs for review."""
    texts: dict[tuple, list[str]] = {}
    titles: dict[str, str | None] = {}
    for record in sorted(records, key=lambda r: (r["source"]["item_id"], str(r["looma"]["lang"]),
                                                 r["source"]["pdf_page"])):
        texts.setdefault((str(record["looma"]["lang"]), record["source"]["item_id"]), []).append(record["text"])
        titles[record["source"]["item_id"]] = record["looma"]["dn"]
    pairs, groups = [], {}
    for lang in sorted({lang for lang, _ in texts}):
        items = [(item_id, lang, "\n".join(pages)) for (item_lang, item_id), pages in sorted(texts.items())
                 if item_lang == lang]
        lang_groups, lang_pairs = duplicate_groups(items)
        groups.update({(lang, item_id): group for item_id, group in lang_groups.items()})
        pairs += [dict(pair, a_title=titles[pair["a"]], b_title=titles[pair["b"]],
                       group=lang_groups[pair["a"]]) for pair in lang_pairs]
    for record in records:
        record["duplicate_group"] = groups.get((str(record["looma"]["lang"]), record["source"]["item_id"]))
    return pairs


def metadata_issue_list(records: list[dict]) -> list[dict]:
    """One entry per item and language with curation issues, for the content team's review."""
    seen, issues = set(), []
    for record in records:
        key = (record["source"]["item_id"], record["looma"]["lang"])
        looma = record["looma"]
        if key in seen or not looma["issues"]:
            continue
        seen.add(key)
        issues.append({"item_id": key[0], "lang": key[1], "ft": record["source"]["ft"], "dn": looma["dn"],
                       "ndn": looma["ndn"], "main_subject": record["derived"]["main_subject"],
                       "file": record["source"]["file"], "issues": looma["issues"], "grade": looma["grade"],
                       "linked_chapter_grades": looma["linked_chapter_grades"], "grades": looma["grades"],
                       "subject_keys": looma["subject"], "subjects": looma["subjects"], "lang_raw": looma["lang_raw"]})
    return issues


def _content_sha256(records: list[dict]) -> str:
    """Hash of the records without run_id, so two runs over the same input compare equal."""
    digest = hashlib.sha256()
    for record in records:
        digest.update(json.dumps({k: v for k, v in record.items() if k != "run_id"}, ensure_ascii=False,
                                 sort_keys=True).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _run_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return args.run_id
    config = json.dumps({k: v for k, v in sorted(vars(args).items()) if k not in ("write", "out")}, default=str)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"pdfingest-{stamp}-{hashlib.sha256(config.encode()).hexdigest()[:8]}"


def write_run(out_root: str, run_id: str, records: list[dict], report: dict) -> str:
    """Writes pages.jsonl and report.json into <out_root>/<run_id> atomically; never overwrites a run."""
    final = os.path.join(out_root, run_id)
    partial = final + ".partial"
    if os.path.exists(final) or os.path.exists(partial):
        raise ConfigError(f"{final} already exists; choose another --run-id or remove it yourself")
    os.makedirs(partial)
    with open(os.path.join(partial, "pages.jsonl"), "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    with open(os.path.join(partial, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.write("\n")
    os.rename(partial, final)
    return final


def run(args: argparse.Namespace, db) -> int:
    """Runs the ingest against an open (read-only used) database; returns the exit code."""
    started = time.monotonic()
    run_id = _run_id(args)
    try:
        content_dir = check_content_dir(args.content_dir)
        items, item_reports = select_items(db, args)
    except ConfigError as error:
        logger.error("%s", error)
        return 2
    transcripts = load_transcript_runs(args.transcripts)
    try:
        sample_checks = load_sample_checks(args.sample_check, {loaded["run"] for loaded in transcripts.runs})
    except ConfigError as error:
        logger.error("%s", error)
        return 2
    ocr_index = load_ocr_runs(args.ocr)
    textbooks = list(db.textbooks.find({}, {"prefix": 1, "subject": 1, "dn": 1, "ndn": 1}))
    subject_by_prefix, subject_problems = subject_map(textbooks)
    book_by_prefix = book_titles(textbooks)

    records, removed_lines, hyphens = [], [], []
    langs = tuple(args.lang)
    for item in items:
        # A chapter is read once per requested edition; any other item once, in its own language.
        for edition in (langs if item.get("ft") == "chapter" else ("en",)):
            item_records, item_report, details = ingest_item(item, db, content_dir, transcripts,
                                                             args.allow_unreviewed, run_id, langs, edition,
                                                             subject_by_prefix, book_by_prefix)
            records += item_records
            item_reports.append(item_report)
            removed_lines += [dict(d, item_id=item_report["item_id"]) for d in details["removed_lines"]]
            hyphens += [dict(d, item_id=item_report["item_id"]) for d in details["hyphens"]]
            if item_report["status"] != "ok":
                logger.info("%s %s %s: %s (%s)", item_report["status"], item_report["item_id"], item_report["lang"],
                            item_report["reason"], item_report["detail"])

    # After all pages are read: the lexicons need the whole run, and duplicates compare items with each other.
    lexicons = build_lexicons(records)
    apply_text_checks(records, ocr_index, lexicons)
    duplicate_pairs = assign_duplicate_groups(records)
    for record in records:
        record["validation"] = page_validation(record)
        if record["transcript"]:
            record["sample_check"] = sample_checks.get(record["transcript"]["run"])
    issue_list = metadata_issue_list(records)

    markers = Counter()
    for record in records:
        markers.update(record["cleaning"].get("markers", {}))
    counts = {
        "items": dict(Counter(r["status"] for r in item_reports)),
        "item_reasons": dict(Counter(r["reason"] for r in item_reports if r["reason"])),
        "pages_by_method": dict(Counter(r["text_method"] for r in records)),
        "pages_by_lang": dict(Counter(str(r["looma"]["lang"]) for r in records)),
        "fallback_reasons": dict(Counter(r["fallback_reason"] for r in records if r["fallback_reason"])),
        "markers": dict(markers),
        "lines_removed": dict(Counter(line["rule"] for line in removed_lines)),
        "hyphens": dict(Counter(h["result"] for h in hyphens)),
        "printed_page_source": dict(Counter(r["source"]["printed_page_source"] for r in records)),
        "grade_source": dict(Counter(r["grade_source"] for r in item_reports if r.get("grade_source"))),
        "review_status": dict(Counter(r["review_status"] for r in records)),
        "sample_check": dict(Counter("none" if not r["sample_check"] else "passed" if r["sample_check"]["passed"]
                                     else "failed" for r in records)),
        "empty_pages": sum(1 for r in records if not r["text"]),
        "ocr_fragment_pages": sum(1 for r in records if "ocr_fragments" in r["cleaning"]),
        "short_line_pages_kept": sum(1 for r in records if "short_lines_kept" in r["cleaning"]),
        "low_devanagari_pages": sum(1 for r in records if "low_devanagari" in r["cleaning"]),
        "text_check": dict(Counter(r["text_check"]["reason"] for r in records if r["text_check"])),
        "text_check_triggers": dict(Counter(r["text_check"]["trigger"] for r in records
                                            if r["text_check"] and r["text_check"]["trigger"])),
        "validation": dict(Counter(r["validation"]["status"] for r in records)),
        "validation_flags": dict(Counter(flag for r in records for flag in r["validation"]["flags"])),
        # Per item, not per edition: a chapter's issue is counted once although both editions list it.
        "item_issues": dict(Counter(code for _, code in {(i["item_id"], code) for i in issue_list
                                                           for code in i["issues"]})),
        "lang_source": dict(Counter(r["looma"]["lang_source"] for r in records)),
        "subject_source": dict(Counter(r["looma"]["subject_source"] for r in records)),
        "main_subject": dict(Counter(str(r["derived"]["main_subject"]) for r in records)),
        "main_subject_source": dict(Counter(r["derived"]["main_subject_source"] for r in records)),
        "tables": dict(Counter(table["header_source"] for r in records for table in r["tables"] or [])),
        "duplicate_groups": len({r["duplicate_group"] for r in records if r["duplicate_group"]}),
    }
    # A page whose text layer held only the footer (10S04 p93 is a concept-map image) keeps its record for
    # traceability; the list tells the next step (chunking) and a reviewer which pages need another source.
    empty_pages = [{"item_id": r["source"]["item_id"], "pdf_page": r["source"]["pdf_page"],
                    "text_method": r["text_method"]} for r in records if not r["text"]]
    # Pages emptied by rule C5 (OCR scraps of a picture): they need another source, such as a re-OCR or a transcript.
    # These two lists describe the text layer; empty_pages above says which pages are still empty after --ocr.
    fragment_pages = [{"item_id": r["source"]["item_id"], "pdf_page": r["source"]["pdf_page"],
                       **r["cleaning"]["ocr_fragments"]} for r in records if "ocr_fragments" in r["cleaning"]]
    # Digital pages that look like C5 scraps but keep their text: listed so a reviewer can check the decision.
    short_line_pages = [{"item_id": r["source"]["item_id"], "pdf_page": r["source"]["pdf_page"],
                         **r["cleaning"]["short_lines_kept"]} for r in records if "short_lines_kept" in r["cleaning"]]
    # Nepali pages emptied by rule C6 (OCR in the wrong script): they also need another source.
    wrong_script_pages = [{"item_id": r["source"]["item_id"], "pdf_page": r["source"]["pdf_page"],
                           **r["cleaning"]["low_devanagari"]} for r in records if "low_devanagari" in r["cleaning"]]
    report = {
        "run_id": run_id, "schema": SCHEMA, "dry_run": not args.write,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
        "versions": {"python": platform.python_version(), "pymupdf": fitz.VersionBind},
        "config": {"content_dir": content_dir, "transcripts": args.transcripts,
                   "allow_unreviewed": args.allow_unreviewed, "ocr": args.ocr, "ch_id": args.ch_id,
                   "linked": args.linked, "sample_check": args.sample_check,
                   "activity_id": args.activity_id, "all": args.all, "lang": args.lang, "mongo_db": args.mongo_db},
        "transcript_runs": transcripts.runs, "transcript_problems": transcripts.problems,
        "sample_checks": [sample_checks[name] for name in sorted(sample_checks)],
        "ocr_runs": ocr_index.runs, "ocr_problems": ocr_index.problems,
        "text_check_rules": {name: getattr(ocr_text, name) for name in (
            "MIN_WORD_CHARS", "LEXICON_MIN_PAGES", "JUDGE_MIN_WORDS", "GARBAGE_MAX_SHARE", "CUT_OFF_RATIO",
            "ACCEPT_MIN_SHARE", "LINE_MIN_WORDS", "LINE_MIN_SHARE")},
        "lexicons": {lang: {"words": len(known),
                            "sha256": hashlib.sha256("\n".join(sorted(known)).encode("utf-8")).hexdigest()}
                     for lang, known in lexicons.items()},
        "duplicate_rules": {name: getattr(near_duplicates, name) for name in (
            "SHINGLE_WORDS", "JACCARD_MIN", "CONTAINMENT_MIN")},
        "duplicate_pairs": duplicate_pairs, "metadata_issues": issue_list, "subject_map_problems": subject_problems,
        "counts": counts, "records": len(records), "content_sha256": _content_sha256(records),
        "items": item_reports, "removed_lines": removed_lines, "hyphens": hyphens, "empty_pages": empty_pages,
        "ocr_fragment_pages": fragment_pages, "short_line_pages_kept": short_line_pages,
        "low_devanagari_pages": wrong_script_pages,
        "duration_s": round(time.monotonic() - started, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "cost_note": "dev-machine numbers, not Box numbers",
    }
    written = "dry-run (nothing written)"
    if args.write:
        try:
            written = write_run(args.out, run_id, records, report)
        except ConfigError as error:
            logger.error("%s", error)
            return 2
    print(f"run_id={run_id} items={counts['items']} pages={len(records)} methods={counts['pages_by_method']} "
          f"duration_s={report['duration_s']} output={written}")
    return 1 if counts["items"].get("failed") else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: opens Mongo read-only in practice (find/ping only) and runs the ingest."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        check_content_dir(args.content_dir)
    except ConfigError as error:
        logger.error("%s", error)
        return 2
    client = MongoClient(args.mongo_uri, serverSelectionTimeoutMS=MONGO_TIMEOUT_MS)
    try:
        db = client[args.mongo_db]
        try:
            db.command("ping")
        except PyMongoError as error:
            logger.error("cannot reach Mongo at %s (set MONGO_URI or --mongo-uri): %s", args.mongo_uri, error)
            return 2
        return run(args, db)
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
