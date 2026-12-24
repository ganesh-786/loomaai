"""OCR as a fallback for PDF pages whose text layer fails (Phase 2 Requirement 1, problem 6).

What: decides, page by page, whether OCR text replaces the PDF text layer, and loads OCR runs written by
appai/cli/ocr_pages.py.
Why: the text layer stays the primary source. In the Grade 5 Social Studies book it is lossy: 24 of 143 pages are
emptied by rules C5/C6, and on others the layer stops mid-sentence (p138). Tesseract `nep` found 21% more known words
over the book, but 0.92x the known words on a 31-page sample of Nepali Science, so OCR must never replace a
page wholesale. It replaces a page only when the text layer fails (trigger) and an OCR variant passes its own gates
(accept). Rules and thresholds below were fixed before the full run, in docs/experiments/
2026-12-24-ocr-fallback-nepali-textbooks.md.
How: imported by appai/cli/ingest_pdfs.py (--ocr) and appai/cli/ocr_pages.py; no command of its own.
Inputs: page texts, a lexicon built from the same run's text layer, OCR run folders (report.json + pages.jsonl).
Outputs: plain dicts and small dataclasses.
Side effects: none besides reading OCR run folders.

Known-word share: a word is "known" when it appears on at least LEXICON_MIN_PAGES pages of the run's text layer in
the same language. On the probe pages, real text scored 0.81-0.90 and Tesseract garbage 0.49 (5SS p24 at 300 dpi),
which the older rules cannot see: C5 looks for short lines and C6 for the wrong script, and this garbage is long
Devanagari lines.
"""

import json
import logging
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

OCR_SCHEMA = "looma.ocr_page/1"
# Letters of a word: Devanagari letters, vowel signs, virama and nukta (U+0900-U+0963, U+0971-U+097F; digits
# U+0966-U+096F and the danda U+0964/5 are excluded) and Latin letters. ZWJ/ZWNJ are removed first so a conjunct
# written with them stays one word.
WORD = re.compile(r"[\u0900-\u0963\u0971-\u097FA-Za-z]+")
JOINERS = str.maketrans("", "", "\u200c\u200d")
MIN_WORD_CHARS = 2        # one-letter tokens ("a", "र", a stray vowel sign) say nothing about OCR quality
LEXICON_MIN_PAGES = 2     # a word must be on 2+ text-layer pages; one-page words include the layer's own garbage
JUDGE_MIN_WORDS = 20      # fewer words (a figure page, a title) are not judged garbage; an OCR text needs 20 known
GARBAGE_MAX_SHARE = 0.60  # trigger: a text layer under this known share is garbage (probe: garbage 0.49, text >=0.76)
CUT_OFF_RATIO = 0.60      # trigger: a text layer with under 60% of the best OCR text's known words is cut off
ACCEPT_MIN_SHARE = 0.70   # accept: an OCR text needs this known share (probe: good variants 0.71-0.90)
LINE_MIN_WORDS = 3        # an OCR line of 3+ words ...
LINE_MIN_SHARE = 0.40     # ... with under 40% known words is dropped as garbage before the OCR text is judged


def words(text: str) -> list[str]:
    """Lower-cased words of MIN_WORD_CHARS or more letters; digits, punctuation and the danda are not words."""
    return [w.lower() for w in WORD.findall(text.translate(JOINERS)) if len(w) >= MIN_WORD_CHARS]


def build_lexicon(pages: Iterable[str]) -> frozenset[str]:
    """Words found on at least LEXICON_MIN_PAGES of the given pages (page frequency, not word count)."""
    pages_with = Counter(word for page in pages for word in set(words(page)))
    return frozenset(word for word, count in pages_with.items() if count >= LEXICON_MIN_PAGES)


def known_stats(text: str, lexicon: frozenset[str]) -> dict:
    """{"words", "known", "share"} of a text against the lexicon; share is rounded to 3 places, 0.0 for no words."""
    found = words(text)
    known = sum(1 for word in found if word in lexicon)
    return {"words": len(found), "known": known, "share": round(known / len(found), 3) if found else 0.0}


def drop_garbage_lines(text: str, lexicon: frozenset[str]) -> tuple[str, int]:
    """Removes OCR lines of LINE_MIN_WORDS+ words whose known share is under LINE_MIN_SHARE.

    Returns:
        (the text with those lines removed, how many lines were removed). Other lines are kept exactly.
    """
    kept, dropped = [], 0
    for line in text.split("\n"):
        found = words(line)
        if len(found) >= LINE_MIN_WORDS and sum(w in lexicon for w in found) < LINE_MIN_SHARE * len(found):
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept), dropped


def _rejection(stats: dict, text: str, extra_check: Callable[[str], str | None] | None) -> str | None:
    if stats["known"] < JUDGE_MIN_WORDS:
        return "too_few_known_words"
    if stats["share"] < ACCEPT_MIN_SHARE:
        return "low_known_share"
    return extra_check(text) if extra_check else None


def _trigger(layer: dict, best_known: int | None) -> str | None:
    if layer["words"] == 0:
        return "empty"
    if layer["words"] >= JUDGE_MIN_WORDS and layer["share"] < GARBAGE_MAX_SHARE:
        return "garbage"
    if best_known is not None and layer["known"] < CUT_OFF_RATIO * best_known:
        return "cut_off"
    return None


def choose_page_text(text_layer: str, candidates: dict[str, str], lexicon: frozenset[str],
                     extra_check: Callable[[str], str | None] | None = None) -> dict:
    """Keeps the text layer unless it fails and an OCR variant passes; never mixes the two.

    Args:
        text_layer: the page's cleaned text-layer text ("" when C5/C6 emptied it).
        candidates: cleaned OCR text per variant ("300dpi", "150dpi"); {} when the page has no OCR.
        lexicon: build_lexicon() of the same language's text layer.
        extra_check: more gates for an OCR text (C5, C6); returns a rejection reason or None.

    Returns:
        {"used": bool, "trigger": None | "empty" | "garbage" | "cut_off", "reason": "text_layer_ok" | "no_ocr" |
        "ocr_rejected" | "ocr_not_better" | "ocr_used", "variant": chosen variant or None, "text": the text to keep,
        "text_layer": known_stats of the text layer, "ocr": {variant: {"stats", "dropped_lines", "rejected"}}}.
        OCR replaces the page only when there is a trigger, a variant is accepted, and (for a non-empty layer) it
        has more known words than the layer. The accepted variant with the most known words wins.
    """
    layer = known_stats(text_layer, lexicon)
    ocr, texts = {}, {}
    for variant in sorted(candidates):
        texts[variant], dropped = drop_garbage_lines(candidates[variant], lexicon)
        stats = known_stats(texts[variant], lexicon)
        ocr[variant] = {"stats": stats, "dropped_lines": dropped,
                        "rejected": _rejection(stats, texts[variant], extra_check)}
    accepted = [variant for variant in ocr if ocr[variant]["rejected"] is None]
    # Ties go to the higher share, then to the later variant name, so the choice never depends on dict order.
    best = max(accepted, key=lambda v: (ocr[v]["stats"]["known"], ocr[v]["stats"]["share"], v)) if accepted else None
    trigger = _trigger(layer, ocr[best]["stats"]["known"] if best else None)
    decision = {"used": False, "trigger": trigger, "variant": None, "text": text_layer, "text_layer": layer,
                "ocr": ocr}
    if trigger is None:
        return dict(decision, reason="text_layer_ok")
    if not candidates:
        return dict(decision, reason="no_ocr")
    if best is None:
        return dict(decision, reason="ocr_rejected")
    if trigger != "empty" and ocr[best]["stats"]["known"] <= layer["known"]:
        return dict(decision, reason="ocr_not_better")
    return dict(decision, used=True, reason="ocr_used", variant=best, text=texts[best])


@dataclass(frozen=True)
class OcrPage:
    """One OCR result: a page of a file version (sha256) read at one variant (resolution) by one run."""

    run: str
    engine: dict
    file: str
    file_sha256: str
    page: int
    variant: str
    dpi: int | None
    langs: str | None
    text: str


@dataclass
class OcrIndex:
    """OCR pages by (file, sha256, page) and variant, plus what was refused while loading."""

    pages: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    runs: list = field(default_factory=list)

    def variants(self, file: str, file_sha256: str, page: int) -> dict[str, OcrPage]:
        """OCR variants of one page of one file version; {} when there are none."""
        return dict(self.pages.get((file, file_sha256, page), {}))


def _valid_header(header) -> bool:
    return (isinstance(header, dict) and header.get("schema") == OCR_SCHEMA and isinstance(header.get("run_id"), str)
            and isinstance(header.get("engine"), dict) and isinstance(header.get("inputs"), list)
            and all(isinstance(i, dict) and isinstance(i.get("file"), str) and isinstance(i.get("sha256"), str)
                    for i in header["inputs"]))


def _valid_row(row) -> bool:
    return (isinstance(row, dict) and all(isinstance(row.get(key), str) for key in ("file", "file_sha256", "variant",
                                                                                    "text"))
            and isinstance(row.get("page"), int) and not isinstance(row.get("page"), bool) and row["page"] >= 1)


def load_ocr_runs(folders: Iterable[str]) -> OcrIndex:
    """Loads OCR run folders written by appai/cli/ocr_pages.py.

    A row is used only when it is valid JSON with the expected fields and its file_sha256 matches the run header's
    input of that file, so OCR of another version of a PDF is never applied. The first row for a (file, sha256,
    page, variant) wins; later ones are reported as duplicate_row. Problems are reported, never raised.

    Args:
        folders: run folders, each with report.json and pages.jsonl.

    Returns:
        An OcrIndex; problems are {"run", "line", "reason"} with reason missing_run, invalid_header, bad_json,
        invalid_row, sha256_mismatch or duplicate_row.
    """
    index = OcrIndex()
    for folder in folders:
        name = os.path.basename(os.path.normpath(folder))
        try:
            with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
                header = json.load(handle)
            with open(os.path.join(folder, "pages.jsonl"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        except FileNotFoundError:
            index.problems.append({"run": name, "line": None, "reason": "missing_run"})
            continue
        except (OSError, ValueError) as error:  # unreadable, or report.json is not JSON
            logger.warning("OCR run %s refused: %s", name, error)
            index.problems.append({"run": name, "line": None, "reason": "invalid_header"})
            continue
        if not _valid_header(header):
            index.problems.append({"run": name, "line": None, "reason": "invalid_header"})
            continue
        hashes = {item["file"]: item["sha256"] for item in header["inputs"]}
        index.runs.append({"run_id": header["run_id"], "engine": header["engine"], "inputs": len(hashes)})
        for line_no, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                index.problems.append({"run": name, "line": line_no, "reason": "bad_json"})
                continue
            if not _valid_row(row):
                index.problems.append({"run": name, "line": line_no, "reason": "invalid_row"})
                continue
            if hashes.get(row["file"]) != row["file_sha256"]:
                index.problems.append({"run": name, "line": line_no, "reason": "sha256_mismatch"})
                continue
            by_variant = index.pages.setdefault((row["file"], row["file_sha256"], row["page"]), {})
            if row["variant"] in by_variant:
                index.problems.append({"run": name, "line": line_no, "reason": "duplicate_row"})
                continue
            dpi = row.get("dpi") if isinstance(row.get("dpi"), int) else None
            langs = row.get("langs") if isinstance(row.get("langs"), str) else None
            by_variant[row["variant"]] = OcrPage(run=header["run_id"], engine=header["engine"], file=row["file"],
                                                 file_sha256=row["file_sha256"], page=row["page"],
                                                 variant=row["variant"], dpi=dpi, langs=langs, text=row["text"])
    return index
