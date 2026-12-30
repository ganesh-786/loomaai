"""Cleaning of PDF page text before chunking: text layer (rules C1-C6) and transcripts (rules M1-M9).

What: removes running footers and page numbers, rejoins words split by a line-break hyphen, normalizes Unicode
and whitespace, and turns transcript markers such as "[Figure 4.1: ...]" into plain words.
Why: fork issue #3 and the PDF ingest plan. On main's own extraction of the 10S04 pilot the running footer
"Science and Technology, Grade 10" is on 44 of 44 pages; transcript tags would otherwise be embedded and
shown in result snippets. The rules were fixed in the plan before any result was seen.
How: imported by appai/cli/ingest_pdfs.py; no command of its own.
Inputs/outputs: page strings in, cleaned strings out, plus counts and every removed line for the run report.
Side effects: none.

Rules:
    C1 NFC; ligatures U+FB00-FB06 to letters; remove U+00AD, U+200B, U+FEFF; keep ZWJ/ZWNJ (Devanagari).
    C2 Running lines, in an item with 3+ pages: every line is keyed by its words of 4+ letters. The key on
       the most pages (3+; ties: more words) is the running line if it sits at a page edge (first or last
       2 non-empty lines) on at least one page and matching lines are on at least half the pages. A line
       matches by the same key or by holding all its words with at most 2 more; at page edges an OCR
       variant with difflib ratio >= 0.85 also matches. Matching lines anywhere go, because PyMuPDF's text
       order puts the footer mid-page on some pages (PhET guide p1: line 7 of 29). Number-only edge lines go.
       (Changed 2026-11-27 after the pilot: the first version looked at edge lines only and left the
       footer on all 6 PhET pages and on textbook p87.)
    C2a Optional context pages (neighbouring pages of the same book) count when finding the running line,
       but only the item's own pages are cleaned and returned. A 3-6 page Social Studies chapter is too short
       on its own: on 5SS07.03 C2 removed 0 of 6 footers, with 10 neighbouring pages on each side 5 of 6.
    C2b Optional partial match at page edges: an edge line that holds at least half of the running line's key
       words and at most 2 more words is the running line. For OCR'd Nepali books, whose footer is garbled
       differently on each page ("विज्ञान Feit WATE! ' कक्षा IO (७)"): on 10S04's Nepali pages C2 removed 22
       of 38 footers, C2a+C2b 35 of 38 with no body line removed (2026-12-08 measurement on real pages).
       C2a and C2b are off by default, so English output is unchanged.
    C3 "word-\\nword" is joined only if the joined word appears elsewhere in the item, else "word-word".
    C4 NBSP and other spaces to one space, lines stripped, at most one blank line in a row.
    C5 OCR scraps: a cleaned page with 20+ non-empty lines, at least half of them 4 characters or shorter after
       trimming, is OCR output of a picture, not text (ocr_fragments(); the caller empties it and reports it).
       Fixed on 2026-12-08 before re-running: 20 such pages in the Grade 5 Social Studies Nepali book (page 80 of it:
       591 lines, 98% scraps such as "ae", "छि"), none among its 507 English pages or Nepali 10S04 / 5SS07.03 pages.
    C6 Wrong script (Nepali pages only): a cleaned page with 100+ letters (letters and combining marks) of which
       under 40% are Devanagari is OCR junk read in the wrong script (low_devanagari(); the caller empties it and
       reports it). The 40% flag was fixed in the corpus-v2 plan (gate I2, 2026-12-08); the rule was added on
       2026-12-09 after gate I2 found it missing: 5 such pages (Science 10 Nepali p370, Social Studies 5 Nepali
       p61, p68, p108, p145; 10-29% Devanagari, all junk such as "bar jo\\nnape\\neea ae Age") were indexed and led
       0.8-7.2% of top-10 PDF results. C5 misses them because their lines are long. The other 598 Nepali pages
       read 40% or more Devanagari.
    Language detection (script_language(), not a cleaning rule): a PDF whose activity has no lang is "np" when at
       least half its letters are Devanagari, else "en". Added 2026-12-24 for Buoyancy_Basics_Guide_en.pdf (lang None,
       5 records in the Phase 2 ingest); the ingest records the result as detected, never as curated.
    M1 [Figure N: caption] -> "Figure N caption"   M2 [Figure text: a; b] -> "a; b"
    M3 [Callouts: ...], [Screenshot text: ...] -> their words
    M4 [Table] rows [End table] -> rows with cells joined by "; ". Empty cells at the end of a row are dropped; one
       before a filled cell stays as a gap ("L; 2s; ; 2 + 6 = 8"). Until 2026-12-26 it was dropped too, so later cells
       moved into the wrong column: 107 rows on 33 pages of the page-picture transcripts (Science 10 English p375).
    M5 [Concept map] ... [End concept map] -> the lines, arrows kept
    M6 [blank] dropped   M7 x[cut off] -> x   M8 [illegible] dropped
    M9 an unknown "[Name: ...]" keeps its words and is counted; other brackets ("[1]") stay as printed, and so does
       "[Answer: 50]" (PRINTED_LABELS): the book prints it, it is not our marker.
    Markers are resolved innermost first, because cut-off labels sit inside figure text.
"""

import difflib
import math
import re
import unicodedata
from collections import Counter, defaultdict

LIGATURES_AND_INVISIBLES = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
    "ﬆ": "st", "­": "", "​": "", "﻿": "",
})
SPACES = re.compile(r"[ \t  -   　]+")

EDGE_LINES = 2           # lines checked at the top and at the bottom of each page
MIN_PAGES = 3            # an item needs this many pages before a line can count as "running"
MIN_PAGE_SHARE = 0.5     # the running line must be on at least half the pages (a heading such as "Activity" is not)
MIN_WORD_LETTERS = 4     # key words have 4+ letters, so OCR debris ("cm", "2") and "and" don't split variants
FUZZY_MATCH = 0.85       # difflib ratio that still counts an OCR variant ("Sciénco") as the running line
MAX_EXTRA_WORDS = 2      # a line may hold the running line's words plus at most 2 more and still match
PAGE_NUMBER = re.compile(r"\W*\d{1,3}\W*")
HYPHEN_BREAK = re.compile(r"([^\W\d_]+)-\n([^\W\d_]+)")
WORD = re.compile(r"[^\W\d_]+")
FRAGMENT_MIN_LINES = 20  # C5: a page needs this many non-empty lines before it can be judged scraps
FRAGMENT_MAX_CHARS = 4   # C5: a line this short or shorter is a scrap ("ae", "छि", "4g")
FRAGMENT_SHARE = 0.5     # C5: the share of scrap lines that makes the page scraps
SCRIPT_MIN_LETTERS = 100      # C6: fewer letters (a figure page of Latin labels such as "DNA") is not judged
DEVANAGARI_MIN_SHARE = 0.4    # C6: a Nepali page under this share of Devanagari letters is junk (gate I2 flag)
DEVANAGARI = ("ऀ", "ॿ")  # C6: the Devanagari Unicode block, first and last code point
SCRIPT_NEPALI_SHARE = 0.5     # a page whose letters are at least half Devanagari is Nepali (language detection)

TABLE_BLOCK = re.compile(r"\[Table\][ \t]*\n(.*?)\n?[ \t]*\[End table\]", re.S)
CONCEPT_MAP_BLOCK = re.compile(r"\[Concept map\][ \t]*\n?(.*?)\n?[ \t]*\[End concept map\]", re.S)
FIGURE_CAPTION = re.compile(r"Figure\s+(\d+(?:\.\d+)*[a-z]?)\s*:\s*(.*)", re.S)
LABELLED_TEXT = re.compile(r"(Figure text|Callouts|Screenshot text)\s*:\s*(.*)", re.S | re.I)
UNKNOWN_LABEL = re.compile(r"([A-Z][A-Za-z]*(?: [A-Za-z]+){0,3})\s*:\s*(.*)", re.S)
DROPPED_TAGS = {"cut off": "cut_off", "blank": "blank", "illegible": "illegible"}
BLOCK_TAGS = {"table", "end table", "concept map", "end concept map"}
FIGURE_MARKER = re.compile(r"\[Figure[^\[\]]*\]")   # one without brackets inside it
PRINTED_LABELS = {"answer"}  # M9: "[Answer: 50]" ends a textbook exercise; without the word the 50 has no meaning


def normalize_unicode(text: str) -> str:
    """C1: NFC, ligatures to letters, soft hyphen / zero-width space / BOM removed; ZWJ and ZWNJ kept."""
    return unicodedata.normalize("NFC", text.translate(LIGATURES_AND_INVISIBLES))


def tidy_whitespace(text: str) -> str:
    """C4: one space between words, stripped lines, no leading/trailing blank lines, no blank-line runs."""
    lines = [SPACES.sub(" ", line).strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    kept: list[str] = []
    for line in lines:
        if line or (kept and kept[-1]):
            kept.append(line)
    while kept and not kept[-1]:
        kept.pop()
    return "\n".join(kept)


def ocr_fragments(text: str) -> dict | None:
    """C5: whether a cleaned page is OCR scraps of a picture rather than text.

    Args:
        text: one page after cleaning.

    Returns:
        {"lines": non-empty lines, "short_lines": lines of FRAGMENT_MAX_CHARS characters or fewer} when the page has
        at least FRAGMENT_MIN_LINES non-empty lines and at least FRAGMENT_SHARE of them are short; otherwise None.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) < FRAGMENT_MIN_LINES:
        return None
    short = sum(1 for line in lines if len(line) <= FRAGMENT_MAX_CHARS)
    return {"lines": len(lines), "short_lines": short} if short >= FRAGMENT_SHARE * len(lines) else None


def low_devanagari(text: str) -> dict | None:
    """C6: whether a cleaned Nepali page is OCR junk in the wrong script. The caller applies it to Nepali pages only.

    Letters are Unicode letters plus combining marks, so Devanagari vowel signs (ि, ा) count; digits (४), the
    danda (।) and punctuation don't.

    Args:
        text: one page after cleaning.

    Returns:
        {"letters": letters on the page, "devanagari_share": the Devanagari share of them, rounded to 3 places}
        when the page has at least SCRIPT_MIN_LETTERS letters and the share is under DEVANAGARI_MIN_SHARE;
        otherwise None.
    """
    letters = [c for c in text if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
    if len(letters) < SCRIPT_MIN_LETTERS:
        return None
    share = sum(1 for c in letters if DEVANAGARI[0] <= c <= DEVANAGARI[1]) / len(letters)
    return {"letters": len(letters), "devanagari_share": round(share, 3)} if share < DEVANAGARI_MIN_SHARE else None


def script_language(text: str) -> str | None:
    """The language a text's script says, for a PDF whose activity has no lang (Phase 2 Req 1, problem 2).

    Letters are counted as in low_devanagari(). Looma's content is English or Nepali, so Latin script means "en".

    Returns:
        "np" when at least SCRIPT_NEPALI_SHARE of the letters are Devanagari, "en" otherwise, or None when the text
        has fewer than SCRIPT_MIN_LETTERS letters (too little to judge).
    """
    letters = [c for c in text if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
    if len(letters) < SCRIPT_MIN_LETTERS:
        return None
    share = sum(1 for c in letters if DEVANAGARI[0] <= c <= DEVANAGARI[1]) / len(letters)
    return "np" if share >= SCRIPT_NEPALI_SHARE else "en"


def _letter_words(line: str) -> list[str]:
    """Splits a line into runs of letters and combining marks (keeps Devanagari vowel signs inside words)."""
    words, current = [], []
    for char in line:
        if unicodedata.category(char)[0] in ("L", "M"):
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _line_key(line: str) -> str:
    return " ".join(word.lower() for word in _letter_words(line) if len(word) >= MIN_WORD_LETTERS)


def _edge_indexes(lines: list[str]) -> list[int]:
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return sorted(set(filled[:EDGE_LINES] + filled[-EDGE_LINES:]))


def _matches_running(key: str, running: str, at_edge: bool, partial: bool = False) -> bool:
    """True if a line's key is the running line; fuzzy OCR variants count only at a page edge.

    With partial (C2b), an edge line holding at least half of the running words, and at most MAX_EXTRA_WORDS more
    words, also counts: the length limit keeps a body sentence that happens to share the footer's words.
    """
    if not key:
        return False
    if key == running:
        return True
    key_words, running_words = key.split(), running.split()
    if set(running_words) <= set(key_words) and len(key_words) <= len(running_words) + MAX_EXTRA_WORDS:
        return True
    if not at_edge:
        return False
    if difflib.SequenceMatcher(None, key, running).ratio() >= FUZZY_MATCH:
        return True
    shared = len(set(key_words) & set(running_words))
    return (partial and shared >= math.ceil(len(running_words) / 2)
            and len(key_words) <= len(running_words) + MAX_EXTRA_WORDS)


def remove_running_lines(pages: list[str], context_pages: list[str] | tuple[str, ...] = (),
                         partial_edge_match: bool = False) -> tuple[list[str], list[dict]]:
    """C2: removes the running footer/header and number-only lines at the page edges of one item.

    Args:
        pages: the item's page texts, in page order.
        context_pages: C2a, neighbouring pages of the same book; they count when finding the running line and in
            the "half the pages" share, but are never cleaned or returned.
        partial_edge_match: C2b, also match OCR-garbled variants at page edges by shared key words.

    Returns:
        (cleaned pages, removed lines as {"page_index", "line", "rule": "running_line" | "page_number"}), page_index
        counting the item's own pages only. With fewer than 3 pages in all (item plus context) the item is
        returned unchanged.
    """
    context_pages = list(context_pages)
    if len(pages) + len(context_pages) < MIN_PAGES:
        return pages, []
    own = len(pages)
    pages = list(pages) + context_pages  # the item's pages first, so its indexes are unchanged
    split_pages = [text.split("\n") for text in pages]
    edges = [set(_edge_indexes(lines)) for lines in split_pages]
    keys = [[_line_key(line) for line in lines] for lines in split_pages]
    pages_by_key: dict[str, set[int]] = defaultdict(set)
    edge_keys: set[str] = set()
    for page_index, page_keys in enumerate(keys):
        for line_index, key in enumerate(page_keys):
            if key:
                pages_by_key[key].add(page_index)
                if line_index in edges[page_index]:
                    edge_keys.add(key)

    def matches(page_index: int, line_index: int, running: str) -> bool:
        return _matches_running(keys[page_index][line_index], running, line_index in edges[page_index],
                                partial_edge_match)

    running = None
    candidates = [key for key, found in pages_by_key.items() if len(found) >= MIN_PAGES]
    if candidates:
        best = max(candidates, key=lambda k: (len(pages_by_key[k]), len(k.split()), k))
        covered = {page_index for page_index, lines in enumerate(split_pages)
                   if any(matches(page_index, i, best) for i in range(len(lines)))}
        if best in edge_keys and len(covered) >= MIN_PAGE_SHARE * len(pages):
            running = best

    cleaned, removed = [], []
    for page_index, lines in enumerate(split_pages[:own]):
        drop = set()
        for line_index, line in enumerate(lines):
            if line_index in edges[page_index] and PAGE_NUMBER.fullmatch(line.strip()):
                drop.add(line_index)
                removed.append({"page_index": page_index, "line": line.strip(), "rule": "page_number"})
            elif running and matches(page_index, line_index, running):
                drop.add(line_index)
                removed.append({"page_index": page_index, "line": line.strip(), "rule": "running_line"})
        cleaned.append("\n".join(line for i, line in enumerate(lines) if i not in drop))
    return cleaned, removed


def join_line_break_hyphens(pages: list[str]) -> tuple[list[str], list[dict]]:
    """C3: rejoins "inheri-\\ntance" when "inheritance" occurs elsewhere in the item; else keeps "self-pollinating".

    Returns:
        (pages, decisions as {"page_index", "parts", "result": "joined" | "kept_hyphen"}).
    """
    vocabulary = {word.lower() for text in pages for word in WORD.findall(text)}
    decisions: list[dict] = []
    cleaned = []
    for page_index, text in enumerate(pages):
        def resolve(match: re.Match) -> str:
            head, tail = match.group(1), match.group(2)
            if not tail[0].islower():
                return match.group(0)
            joined = (head + tail).lower() in vocabulary
            decisions.append({"page_index": page_index, "parts": f"{head}-{tail}",
                              "result": "joined" if joined else "kept_hyphen"})
            return head + tail if joined else f"{head}-{tail}"
        cleaned.append(HYPHEN_BREAK.sub(resolve, text))
    return cleaned, decisions


def clean_text_layer_pages(pages: list[str], context_pages: list[str] | tuple[str, ...] = (),
                           partial_edge_match: bool = False) -> tuple[list[str], dict]:
    """Runs C1, C2, C3 and C4 over all text-layer pages of one item.

    Args:
        pages: the item's page texts, in page order.
        context_pages: C2a, neighbouring pages of the same book, used only to find the running line.
        partial_edge_match: C2b, match OCR-garbled running lines at page edges.

    Returns:
        (cleaned pages, {"removed_lines": [...], "hyphens": [...]}) for the run report.
    """
    normalized = [normalize_unicode(text) for text in pages]
    context = [normalize_unicode(text) for text in context_pages]
    without_running, removed = remove_running_lines(normalized, context, partial_edge_match)
    joined, hyphens = join_line_break_hyphens(without_running)
    return [tidy_whitespace(text) for text in joined], {"removed_lines": removed, "hyphens": hyphens}


def _table_rows(match: re.Match, counts: Counter) -> str:
    """M4: one line per row. Gaps before a filled cell stay, so every value keeps its column."""
    counts["table"] += 1
    rows = []
    for line in match.group(1).split("\n"):
        cells = [cell.strip() for cell in line.split("|")]
        while cells and not cells[-1]:
            cells.pop()
        if cells:
            rows.append("; ".join(cells))
    return "\n".join(rows)


def _concept_map(match: re.Match, counts: Counter) -> str:
    counts["concept_map"] += 1
    return match.group(1)


def _marker_text(inner: str, counts: Counter) -> str:
    """Replacement for one innermost "[...]"; non-markers are returned with their brackets."""
    name = inner.strip()
    lowered = name.lower()
    if lowered in DROPPED_TAGS:
        counts[DROPPED_TAGS[lowered]] += 1
        return ""
    if lowered in BLOCK_TAGS:
        counts["unpaired_block_tag"] += 1
        return ""
    caption = FIGURE_CAPTION.fullmatch(name)
    if caption:
        counts["figure_caption"] += 1
        return f"Figure {caption.group(1)} {caption.group(2).strip()}"
    labelled = LABELLED_TEXT.fullmatch(name)
    if labelled:
        counts[labelled.group(1).lower().replace(" ", "_")] += 1
        return labelled.group(2).strip()
    unknown = UNKNOWN_LABEL.fullmatch(name)
    if unknown and unknown.group(1).lower() not in PRINTED_LABELS:
        counts["unknown_marker"] += 1
        return unknown.group(2).strip()
    return f"[{inner}]"


def _resolve_brackets(text: str, counts: Counter) -> str:
    """Replaces markers innermost first with a stack; unclosed "[" text is kept as printed and counted."""
    stack: list[list[str]] = [[]]
    for char in text:
        if char == "[":
            stack.append([])
        elif char == "]" and len(stack) > 1:
            inner = "".join(stack.pop())
            stack[-1].append(_marker_text(inner, counts))
        else:
            stack[-1].append(char)
    while len(stack) > 1:
        inner = "".join(stack.pop())
        stack[-1].append("[" + inner)
        counts["unbalanced_bracket"] += 1
    return "".join(stack[0])


def clean_transcript_text(text: str) -> tuple[str, dict]:
    """C1, then M1-M9, then C4 on one transcript page.

    Returns:
        (clean text, counts per marker type: figure_caption, figure_text, callouts, screenshot_text, table,
        concept_map, blank, cut_off, illegible, unknown_marker, unpaired_block_tag, unbalanced_bracket).
    """
    counts: Counter = Counter()
    text = normalize_unicode(text)
    text = TABLE_BLOCK.sub(lambda m: _table_rows(m, counts), text)
    text = CONCEPT_MAP_BLOCK.sub(lambda m: _concept_map(m, counts), text)
    text = _resolve_brackets(text, counts)
    return tidy_whitespace(text), dict(counts)


def transcript_tables(text: str) -> list[dict]:
    """The [Table] blocks of one transcript page, cleaned as clean_transcript_text() cleans them.

    Args:
        text: the raw transcript page.

    Returns:
        One dict per table that has text, in page order: "text" (its cleaned rows, as they stand in the cleaned page),
        "first_cells" (cells of its first row, empty ones at the end dropped), "columns" (cells of its widest row) and
        "ends_page" (nothing but figure markers follows it).
    """
    text = normalize_unicode(text)
    tables = []
    for match in TABLE_BLOCK.finditer(text):
        cleaned = tidy_whitespace(_resolve_brackets(_table_rows(match, Counter()), Counter()))
        if not cleaned:
            continue
        lines = match.group(1).split("\n")
        # Cells come from the raw row: a printed cell can hold the "; " that joins the cells of a cleaned one.
        rows = ([_resolve_brackets(cell, Counter()).strip() for cell in line.split("|")] for line in lines)
        first_cells = next(cells for cells in rows if any(cells))
        while not first_cells[-1]:
            first_cells.pop()
        tables.append({"text": cleaned, "first_cells": first_cells,
                       "columns": max(line.count("|") + 1 for line in lines),
                       "ends_page": not _without_figures(text[match.end():]).strip()})
    return tables


def _without_figures(text: str) -> str:
    """The text without its figure markers, innermost first, because they can hold cut-off labels."""
    for tag in DROPPED_TAGS:
        text = text.replace(f"[{tag}]", "")
    while (shorter := FIGURE_MARKER.sub("", text)) != text:
        text = shorter
    return text
