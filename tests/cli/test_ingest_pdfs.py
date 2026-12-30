"""End-to-end tests for appai/cli/ingest_pdfs.py with synthetic PDFs and a fake read-only Looma database.

Checks plumbing, cleaning and metadata together, the review gate, dry-run, atomic output, determinism and
fault injection (missing file, path outside the content folder, damaged PDF, unknown chapter, bad config).
Run: python -m unittest discover -s tests -t .   (offline; the fake database raises on any write)
"""

import hashlib
import json
import os
import unittest
from unittest import mock

import fitz
from bson import ObjectId

from appai.cli import ingest_pdfs
from appai.common.activity import is_scanned_page
from appai.common.ocr_text import OCR_SCHEMA
from tests.support import FakeDb, WriteAttempted, make_pdf, temp_dir, write_file, write_transcript_run

FOOTER = "Science and Technology, Grade 10"
TEXTBOOK = {"prefix": "10S", "fp": "textbooks/Class10/Science/", "fn": "Science_10_0016.pdf",
            "nfn": "Science_10_Nepali_0020.pdf"}
CHAPTER_ROW = {"_id": "10S04", "pn": 4, "len": 3, "npn": 4, "nlen": 3, "dn": "Heredity"}
CHAPTER_ITEM = {"_id": ObjectId("66cfa53deffa289e1ea97541"), "ft": "chapter", "ID": "10S04", "dn": "Heredity",
                "ndn": "वंशानुक्रम", "key1": "Science", "key2": "Biology", "lang": "en"}
GUIDE = {"_id": ObjectId("5dd481b75c9304f25c311abd"), "ft": "pdf", "fp": "../content/PhET/", "fn": "guide.pdf",
         "dn": "Gene Expression Guide", "cl_lo": 9, "cl_hi": 10, "lang": "en", "ch_id": ["10S04", "8S03"]}
MISSING_WORKSHEET = {"_id": ObjectId("000000000000000000000001"), "ft": "worksheet", "fp": "../content/worksheets/",
                     "fn": "missing.pdf", "dn": "Missing", "lang": "en", "ch_id": ["10S04"]}
NEPALI_PDF = {"_id": ObjectId("000000000000000000000002"), "ft": "pdf", "fp": "../content/PhET/", "fn": "np.pdf",
              "dn": "Nepali guide", "lang": "np", "ch_id": "10S04"}


HEADINGS = ["Living things", "Cell division", "Heredity", "Mendel crossed peas", "Sex determination", "Genetics"]
BODIES = ["Plants grow", "Mitosis copies cells", "Offspring resemble parents", "Traits appear in ratios",
          "Gametes carry chromosomes", "Genes code proteins"]


def textbook_pdf() -> bytes:
    """6 pages; the chapter is PDF pages 4-6, printed page = PDF page - 2, with an OCR-style footer.

    (Pages 4-6 because a printed number below half its PDF page doesn't vote: page_metadata.MIN_PRINTED_SHARE.)
    """
    return make_pdf([[HEADINGS[n], f"{BODIES[n]}; humans have 46 (2×23) chromosomes.", f"{FOOTER} {n - 1}"]
                     for n in range(6)])


def guide_pdf() -> bytes:
    lines = ["Gene expression starts here.", "Transcription factors bind.", "Proteins are made."]
    return make_pdf([[line, "Rouinfar & Dalton, December 2017"] for line in lines])


def scanned(pdf: bytes) -> bytes:
    """The same PDF with a picture over each whole page, as in Looma's scanned books: scan plus an OCR text layer."""
    document = fitz.open(stream=pdf, filetype="pdf")
    picture = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 8, 8))
    picture.clear_with(255)
    for page in document:
        page.insert_image(page.rect, pixmap=picture, keep_proportion=False, overlay=False)
    return document.tobytes()


class IngestCliTest(unittest.TestCase):
    def setUp(self):
        self.content = temp_dir(self)
        self.out = temp_dir(self)
        self.textbook_bytes = textbook_pdf()
        write_file(self.content, "textbooks/Class10/Science/Science_10_0016.pdf", self.textbook_bytes)
        self.guide_bytes = guide_pdf()
        write_file(self.content, "PhET/guide.pdf", self.guide_bytes)
        self.db = FakeDb(activities=[CHAPTER_ITEM, GUIDE, MISSING_WORKSHEET, NEPALI_PDF],
                         chapters=[CHAPTER_ROW], textbooks=[TEXTBOOK])

    def run_cli(self, *extra: str, db: FakeDb | None = None, run_id: str = "pdfingest-test") -> int:
        argv = ["--content-dir", self.content, "--out", self.out, "--run-id", run_id, *extra]
        return ingest_pdfs.run(ingest_pdfs.parse_args(argv), db or self.db)

    def read_run(self, run_id: str = "pdfingest-test") -> tuple[list[dict], dict]:
        folder = os.path.join(self.out, run_id)
        with open(os.path.join(folder, "pages.jsonl"), encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
            return records, json.load(handle)

    def test_dry_run_writes_nothing(self):
        code = self.run_cli("--ch-id", "10S04", "--linked")
        self.assertEqual(code, 1)  # the missing worksheet is a failure
        self.assertEqual(os.listdir(self.out), [])

    def test_write_produces_cleaned_records_with_metadata_for_the_chapter_and_its_pdfs(self):
        code = self.run_cli("--ch-id", "10S04", "--linked", "--write")
        records, report = self.read_run()
        self.assertEqual(code, 1)
        self.assertEqual(len(records), 6)  # chapter pages 3-5 + 3 guide pages
        chapter_pages = [r for r in records if r["source"]["ft"] == "chapter"]
        self.assertEqual([r["source"]["pdf_page"] for r in chapter_pages], [4, 5, 6])
        self.assertEqual([r["source"]["printed_page"] for r in chapter_pages], [2, 3, 4])
        self.assertTrue(all(r["source"]["printed_page_source"] == "footer_offset" for r in chapter_pages))
        self.assertTrue(all(FOOTER not in r["text"] and "Rouinfar" not in r["text"] for r in records))
        self.assertTrue(all("2×23" in r["text"] for r in chapter_pages))
        self.assertEqual(chapter_pages[0]["source"]["file_sha256"], hashlib.sha256(self.textbook_bytes).hexdigest())
        self.assertEqual(chapter_pages[0]["looma"]["grade"], {"lo": 10, "hi": 10, "source": "chapter_id", "raw": {},
                                                              "conflict": False})
        guide = [r for r in records if r["source"]["ft"] == "pdf"]
        self.assertEqual(guide[0]["looma"]["ch_id"], ["10S04", "8S03"])
        self.assertEqual(guide[0]["looma"]["grade"]["source"], "activity_cl")
        self.assertTrue(all(r["text_method"] == "text_layer" and not r["checked"] for r in records))
        reasons = report["counts"]["item_reasons"]
        self.assertEqual((reasons["missing_file"], reasons["language_not_in_scope"]), (1, 1))
        self.assertEqual(report["counts"]["items"], {"ok": 2, "failed": 1, "skipped": 1})
        self.assertEqual(report["counts"]["lines_removed"]["running_line"], 6)
        self.assertEqual(report["records"], 6)

    def transcript_run(self, review: str) -> str:
        header = {"run": f"T-{review}", "method": {"model": "test-model", "review_status": review},
                  "inputs": [{"file": "PhET/guide.pdf", "sha256": hashlib.sha256(self.guide_bytes).hexdigest()}]}
        rows = [{"file": "PhET/guide.pdf", "page": 2, "text": "Guide [Figure 1: Gene machine] text",
                 "printed_page": None}]  # page 2 of the guide only; pages 1 and 3 keep the text layer
        return write_transcript_run(temp_dir(self), header, rows)

    def test_unreviewed_transcript_is_used_only_with_the_flag(self):
        run_dir = self.transcript_run("unreviewed")
        self.run_cli("--ch-id", "10S04", "--linked", "--write", "--transcripts", run_dir, run_id="a")
        self.run_cli("--ch-id", "10S04", "--linked", "--write", "--transcripts", run_dir, "--allow-unreviewed",
                     run_id="b")
        default_page = [r for r in self.read_run("a")[0] if r["source"]["file"] == "PhET/guide.pdf"][1]
        allowed_page = [r for r in self.read_run("b")[0] if r["source"]["file"] == "PhET/guide.pdf"][1]
        self.assertEqual((default_page["text_method"], default_page["fallback_reason"]),
                         ("text_layer", "transcript_unreviewed"))
        self.assertEqual((allowed_page["text_method"], allowed_page["text"]), ("transcript", "Guide Figure 1 Gene machine text"))
        self.assertEqual(allowed_page["transcript"]["model"], "test-model")
        self.assertEqual(allowed_page["cleaning"]["markers"], {"figure_caption": 1})

    def test_tables_are_recorded_and_a_continued_one_gets_its_header_from_the_page_before(self):
        header = {"run": "T-tables", "method": {"model": "test-model", "review_status": "approved"},
                  "inputs": [{"file": "PhET/guide.pdf", "sha256": hashlib.sha256(self.guide_bytes).hexdigest()}]}
        texts = {1: "Elements\n[Table]\nNo | Name\n9 | Fluorine\n[End table]",
                 2: "[Table]\n10 | Neon\n11 | Sodium\n[End table]\nEnd."}  # page 3 keeps the text layer
        rows = [{"file": "PhET/guide.pdf", "page": n, "text": t, "printed_page": None} for n, t in texts.items()]
        self.run_cli("--ch-id", "10S04", "--linked", "--write", "--transcripts",
                     write_transcript_run(temp_dir(self), header, rows))
        records, report = self.read_run()
        first, second, third = [r for r in records if r["source"]["file"] == "PhET/guide.pdf"]
        self.assertEqual(first["tables"], [{"start": 9, "end": 29, "rows": 2, "columns": 2, "header": "No; Name",
                                            "header_source": "first_row"}])
        self.assertEqual(first["text"][9:29], "No; Name\n9; Fluorine")
        self.assertEqual((second["tables"][0]["header"], second["tables"][0]["header_source"]),
                         ("No; Name", "previous_page"))
        self.assertIsNone(third["tables"])  # a text layer doesn't mark tables, so they are unknown, not absent
        self.assertEqual(report["counts"]["tables"], {"first_row": 1, "previous_page": 1})

    def test_approved_transcript_is_checked(self):
        self.run_cli("--ch-id", "10S04", "--linked", "--write", "--transcripts", self.transcript_run("approved"))
        page = [r for r in self.read_run()[0] if r["source"]["file"] == "PhET/guide.pdf"][1]
        self.assertEqual((page["text_method"], page["review_status"], page["checked"]), ("transcript", "approved", True))

    # First lines of the three answer sheets used on 2026-12-26 (names removed).
    PASSED_SHEET = "Reviewed 2026-12-26\n24 correct, 0 wrong, 24 of 24 marked\n1. p3: yes\n"

    def sample_check_run(self, sheet: str | None, run: str = "T-unreviewed") -> int:
        path = os.path.join(temp_dir(self), "answers.txt")
        if sheet is not None:
            write_file(os.path.dirname(path), "answers.txt", sheet.encode("utf-8"))
        return self.run_cli("--ch-id", "10S04", "--linked", "--write", "--allow-unreviewed", "--transcripts",
                            self.transcript_run("unreviewed"), "--sample-check", f"{run}={path}")

    def test_a_sample_check_is_recorded_on_the_runs_pages_without_marking_them_checked(self):
        self.sample_check_run(self.PASSED_SHEET)
        records, report = self.read_run()
        guide = [r for r in records if r["source"]["file"] == "PhET/guide.pdf"]
        self.assertEqual(guide[1]["sample_check"], {
            "run": "T-unreviewed", "pages_checked": 24, "pages_correct": 24, "passed": True, "evidence": "answers.txt",
            "evidence_sha256": hashlib.sha256(self.PASSED_SHEET.encode()).hexdigest()})
        self.assertEqual((guide[1]["review_status"], guide[1]["checked"]), ("unreviewed", False))
        self.assertIsNone(guide[0]["sample_check"])  # a text-layer page is not part of the transcript run
        self.assertEqual(report["counts"]["sample_check"], {"passed": 1, "none": 5})
        self.assertEqual(report["sample_checks"][0]["run"], "T-unreviewed")

    def test_a_sample_below_the_pass_mark_is_recorded_as_failed(self):
        for sheet, passed in (("24 of 24 marked: 22 correct, 2 wrong", True),
                              ("13 of 13 marked: 12 correct, 1 wrong", True),
                              ("24 of 24 marked: 21 correct, 3 wrong", False)):
            with self.subTest(sheet):
                self.out = temp_dir(self)
                self.sample_check_run(sheet)
                checks = [r["sample_check"] for r in self.read_run()[0] if r["sample_check"]]
                self.assertEqual([c["passed"] for c in checks], [passed])

    def test_an_unusable_sample_check_stops_the_run(self):
        cases = {"no result line": ("looks good to me", "T-unreviewed"), "missing file": (None, "T-unreviewed"),
                 "unfinished": ("20 of 24 marked: 20 correct, 0 wrong", "T-unreviewed"),
                 "nothing checked": ("0 of 0 marked: 0 correct, 0 wrong", "T-unreviewed"),
                 "run not loaded": (self.PASSED_SHEET, "another-run")}
        for name, (sheet, run) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.sample_check_run(sheet, run), 2)
        self.assertEqual(self.run_cli("--ch-id", "10S04", "--sample-check", "no-equals-sign"), 2)
        self.assertEqual(os.listdir(self.out), [])

    def test_same_input_gives_the_same_content_hash(self):
        self.run_cli("--ch-id", "10S04", "--linked", "--write", run_id="one")
        self.run_cli("--ch-id", "10S04", "--linked", "--write", run_id="two")
        self.assertEqual(self.read_run("one")[1]["content_sha256"], self.read_run("two")[1]["content_sha256"])

    def test_an_existing_run_folder_is_never_overwritten(self):
        self.run_cli("--ch-id", "10S04", "--write")
        self.assertEqual(self.run_cli("--ch-id", "10S04", "--write"), 2)

    def test_path_outside_the_content_folder_is_refused(self):
        item = dict(GUIDE, _id=ObjectId("000000000000000000000003"), fp="../content/../../", fn="etc/passwd")
        db = FakeDb(activities=[item], chapters=[CHAPTER_ROW], textbooks=[TEXTBOOK])
        self.assertEqual(self.run_cli("--all", "--write", db=db), 1)
        self.assertEqual(self.read_run()[1]["counts"]["item_reasons"], {"path_outside_content_dir": 1})

    def test_damaged_pdf_is_reported_and_other_items_continue(self):
        write_file(self.content, "PhET/guide.pdf", self.guide_bytes[: len(self.guide_bytes) // 2])
        self.assertEqual(self.run_cli("--ch-id", "10S04", "--linked", "--write"), 1)
        records, report = self.read_run()
        guide = [i for i in report["items"] if i["item_id"] == str(GUIDE["_id"])][0]
        # Where the cut lands decides whether MuPDF repairs (damaged_pdf) or refuses (unreadable_pdf) the file;
        # both are failures. The repaired case is pinned in tests/common/test_activity_pages.py.
        self.assertEqual(guide["status"], "failed")
        self.assertIn(guide["reason"], ("damaged_pdf", "unreadable_pdf"))
        self.assertEqual(len(records), 3)  # the chapter's pages are still ingested

    def test_unknown_chapter_is_a_failure(self):
        self.assertEqual(self.run_cli("--ch-id", "99X01", "--write"), 1)
        self.assertEqual(self.read_run()[1]["counts"]["item_reasons"], {"chapter_activity_not_found": 1})

    def test_chapter_without_page_range_is_skipped_not_failed(self):
        db = FakeDb(activities=[CHAPTER_ITEM], chapters=[dict(CHAPTER_ROW, pn="", len="")], textbooks=[TEXTBOOK])
        self.assertEqual(self.run_cli("--ch-id", "10S04", "--write", db=db), 0)
        self.assertEqual(self.read_run()[1]["counts"]["items"], {"skipped": 1})

    def test_bad_configuration_exits_2(self):
        empty = temp_dir(self)
        cases = {"no selection": [],
                 "bad activity id": ["--activity-id", "not-an-id"],
                 "empty content folder": ["--content-dir", empty, "--all"],
                 "missing content folder": ["--content-dir", os.path.join(empty, "nope"), "--all"]}
        for name, argv in cases.items():
            with self.subTest(name):
                self.assertEqual(self.run_cli(*argv), 2)

    def test_the_fake_database_refuses_writes(self):
        with self.assertRaises(WriteAttempted):
            self.db.activities.update_one({}, {"$set": {"cl_lo": 1}})

    def test_mongo_unreachable_exits_2(self):
        with mock.patch.object(ingest_pdfs, "MONGO_TIMEOUT_MS", 300):
            code = ingest_pdfs.main(["--content-dir", self.content, "--all",
                                     "--mongo-uri", "mongodb://127.0.0.1:1/"])
        self.assertEqual(code, 2)

    def test_default_language_is_english_and_recorded(self):
        self.run_cli("--ch-id", "10S04", "--linked", "--write")
        records, report = self.read_run()
        self.assertEqual(report["config"]["lang"], ["en"])
        self.assertEqual({r["looma"]["lang"] for r in records}, {"en"})


# Latin stand-in for the Nepali footer: make_pdf's font has no Devanagari. The Devanagari rules are tested in
# tests/common/test_text_cleaning.py; here only the file, pages, language and context are checked.
NP_FOOTER = "Vigyan tatha Prabidhi Kaksha Dash"
NP_CHAPTER_ROW = dict(CHAPTER_ROW, npn=5, nlen=2)  # the Nepali edition puts the chapter on PDF pages 5-6


def nepali_textbook_pdf() -> bytes:
    """10 pages with the footer on every page; the chapter's 2 pages alone are too few to find it (C2)."""
    return make_pdf([[f"Nepali heading {n}", f"Nepali body text {n}", f"{NP_FOOTER} {n}"] for n in range(10)])


class IngestNepaliTest(unittest.TestCase):
    """--lang np: the Nepali edition of a chapter (textbooks.nfn, chapters.npn/nlen) and lang "np" PDFs."""

    def setUp(self):
        self.content = temp_dir(self)
        self.out = temp_dir(self)
        write_file(self.content, "textbooks/Class10/Science/Science_10_0016.pdf", textbook_pdf())
        write_file(self.content, "textbooks/Class10/Science/Science_10_Nepali_0020.pdf", nepali_textbook_pdf())
        write_file(self.content, "PhET/guide.pdf", guide_pdf())
        write_file(self.content, "PhET/np.pdf", make_pdf([["Nepali guide page one"], ["Nepali guide page two"]]))
        self.db = FakeDb(activities=[CHAPTER_ITEM, GUIDE, NEPALI_PDF], chapters=[NP_CHAPTER_ROW], textbooks=[TEXTBOOK])

    def run_cli(self, *extra: str) -> tuple[int, list[dict], dict]:
        argv = ["--content-dir", self.content, "--out", self.out, "--run-id", "np-test", "--write", *extra]
        code = ingest_pdfs.run(ingest_pdfs.parse_args(argv), self.db)
        folder = os.path.join(self.out, "np-test")
        with open(os.path.join(folder, "pages.jsonl"), encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
            return code, records, json.load(handle)

    def test_lang_np_reads_the_nepali_edition_and_nepali_pdfs_only(self):
        code, records, report = self.run_cli("--ch-id", "10S04", "--linked", "--lang", "np")
        self.assertEqual(code, 0)
        chapter = [r for r in records if r["source"]["ft"] == "chapter"]
        self.assertEqual([r["source"]["pdf_page"] for r in chapter], [5, 6])
        self.assertEqual(chapter[0]["source"]["file"], "textbooks/Class10/Science/Science_10_Nepali_0020.pdf")
        self.assertEqual(chapter[0]["record_id"], "66cfa53deffa289e1ea97541:np:p5")
        self.assertEqual(chapter[0]["looma"]["lang"], "np")
        self.assertEqual(chapter[0]["looma"]["ndn"], "वंशानुक्रम")
        self.assertIn("Nepali body text 4", chapter[0]["text"])
        nepali_pdf = [r for r in records if r["source"]["item_id"] == str(NEPALI_PDF["_id"])]
        self.assertEqual(len(nepali_pdf), 2)
        self.assertEqual(report["counts"]["item_reasons"], {"language_not_in_scope": 1})  # the English guide

    def test_neighbouring_pages_remove_the_footer_of_a_short_nepali_chapter(self):
        _, records, report = self.run_cli("--ch-id", "10S04", "--lang", "np")
        self.assertTrue(records and all(NP_FOOTER not in r["text"] for r in records))
        self.assertEqual(report["counts"]["lines_removed"]["running_line"], 2)

    def test_both_languages_give_both_editions_with_distinct_record_ids(self):
        _, records, report = self.run_cli("--ch-id", "10S04", "--lang", "en", "np")
        chapter = [r for r in records if r["source"]["ft"] == "chapter"]
        self.assertEqual(sorted((r["looma"]["lang"], r["source"]["pdf_page"]) for r in chapter),
                         [("en", 4), ("en", 5), ("en", 6), ("np", 5), ("np", 6)])
        self.assertEqual(len({r["record_id"] for r in records}), len(records))
        self.assertEqual(report["counts"]["pages_by_lang"], {"en": 3, "np": 2})
        self.assertEqual(sorted(r["lang"] for r in report["items"] if r["ft"] == "chapter"), ["en", "np"])

    def test_english_output_does_not_change_when_nepali_is_added(self):
        _, english_only, _ = self.run_cli("--ch-id", "10S04", "--lang", "en")
        os.rename(os.path.join(self.out, "np-test"), os.path.join(self.out, "first"))
        _, both, _ = self.run_cli("--ch-id", "10S04", "--lang", "en", "np")
        self.assertEqual(english_only, [r for r in both if r["looma"]["lang"] == "en"])

    def test_unknown_language_is_refused_by_the_parser(self):
        with self.assertRaises(SystemExit):
            ingest_pdfs.parse_args(["--all", "--lang", "hi"])

    def test_a_page_of_ocr_scraps_keeps_its_record_but_not_its_text(self):
        scraps = ["ae", "ff", "SF", "छि"] * 6
        write_file(self.content, "PhET/np.pdf", scanned(make_pdf([["Nepali guide page one"], scraps])))
        code, records, report = self.run_cli("--activity-id", str(NEPALI_PDF["_id"]), "--lang", "np")
        self.assertEqual(code, 0)
        first, second = records
        self.assertEqual(first["text"], "Nepali guide page one")
        self.assertNotIn("ocr_fragments", first["cleaning"])
        self.assertEqual((second["text"], second["cleaning"]["ocr_fragments"]), ("", {"lines": 24, "short_lines": 24}))
        self.assertEqual(report["counts"]["ocr_fragment_pages"], 1)
        self.assertEqual(report["ocr_fragment_pages"], [{"item_id": str(NEPALI_PDF["_id"]), "pdf_page": 2,
                                                         "lines": 24, "short_lines": 24}])
        self.assertEqual(report["empty_pages"][0]["pdf_page"], 2)  # the chunker skips it like any empty page

    # A Grade 5 maths page: angle names and part letters on their own lines around real sentences (5M01, 2026-12-26).
    MATHS_PAGE = ["Find the measure of each angle given below using protractor:", *"ABCXYZPQRLMN", "a)", "b)", "c)",
                  "(i)", "(ii)", "Therefore the angle ABC is 45 degrees.", "Measure the angles and write them down.",
                  "Compare your answer with your friends."]

    def test_a_digital_maths_page_keeps_its_text_and_says_the_rule_was_not_applied(self):
        write_file(self.content, "PhET/guide.pdf", make_pdf([["Angles"], self.MATHS_PAGE]))
        code, records, report = self.run_cli("--activity-id", str(GUIDE["_id"]), "--lang", "en")
        self.assertEqual(code, 0)
        self.assertIn("Therefore the angle ABC is 45 degrees.", records[1]["text"])
        self.assertNotIn("ocr_fragments", records[1]["cleaning"])
        self.assertEqual(records[1]["cleaning"]["short_lines_kept"], {"lines": 21, "short_lines": 17})
        self.assertNotIn("short_lines_kept", records[0]["cleaning"])
        self.assertEqual((report["counts"]["ocr_fragment_pages"], report["counts"]["short_line_pages_kept"]), (0, 1))
        self.assertEqual(report["short_line_pages_kept"], [{"item_id": str(GUIDE["_id"]), "pdf_page": 2,
                                                            "lines": 21, "short_lines": 17}])

    def test_the_same_page_as_a_scan_is_still_emptied(self):
        write_file(self.content, "PhET/guide.pdf", scanned(make_pdf([["Angles"], self.MATHS_PAGE])))
        _, records, report = self.run_cli("--activity-id", str(GUIDE["_id"]), "--lang", "en")
        self.assertEqual((records[1]["text"], report["counts"]["ocr_fragment_pages"]), ("", 1))

    # Latin junk of 120 letters: on a Nepali page it is OCR of the wrong script (C6), on an English page it is text.
    LATIN_JUNK = ["bar jo nape eea ae Age baer as", "Es ft wi hacer eed iene Loner we",
                  "ay ee iT ois nd tig forge Loner be", "ie fees ger pe ter bye iCette oe ae", "Ry dr int nee ree goraps"]

    def test_a_nepali_page_in_the_wrong_script_keeps_its_record_but_not_its_text(self):
        write_file(self.content, "PhET/np.pdf", make_pdf([["Nepali guide page one"], self.LATIN_JUNK]))
        code, records, report = self.run_cli("--activity-id", str(NEPALI_PDF["_id"]), "--lang", "np")
        self.assertEqual(code, 0)
        first, second = records
        self.assertEqual(first["text"], "Nepali guide page one")  # under 100 letters: not judged
        self.assertNotIn("low_devanagari", first["cleaning"])
        self.assertEqual(second["text"], "")
        self.assertEqual(second["cleaning"]["low_devanagari"], {"letters": 120, "devanagari_share": 0.0})
        self.assertEqual(report["counts"]["low_devanagari_pages"], 1)
        self.assertEqual(report["low_devanagari_pages"], [{"item_id": str(NEPALI_PDF["_id"]), "pdf_page": 2,
                                                           "letters": 120, "devanagari_share": 0.0}])
        self.assertEqual(report["empty_pages"][0]["pdf_page"], 2)

    def test_an_english_page_is_never_judged_by_its_script(self):
        write_file(self.content, "PhET/guide.pdf", make_pdf([self.LATIN_JUNK]))
        code, records, report = self.run_cli("--activity-id", str(GUIDE["_id"]), "--lang", "en")
        self.assertEqual(code, 0)
        self.assertIn("bar jo nape", records[0]["text"])
        self.assertNotIn("low_devanagari", records[0]["cleaning"])
        self.assertEqual((report["counts"]["low_devanagari_pages"], report["low_devanagari_pages"]), (0, []))


class SingleChapterFileTest(unittest.TestCase):
    """A chapter whose whole book is absent is read from content/chapters/ (the maths chapters, 2026-12-26)."""

    def test_only_the_chapter_file_is_read_and_printed_pages_are_still_found(self):
        content, out = temp_dir(self), temp_dir(self)
        chapter = make_pdf([[f"Heredity part {n}", f"{BODIES[n]}.", f"{FOOTER} {n + 72}"] for n in range(3)])
        write_file(content, "chapters/Class10/Science/en/10S04.pdf", chapter)
        db = FakeDb(activities=[CHAPTER_ITEM], chapters=[CHAPTER_ROW], textbooks=[TEXTBOOK])
        code = ingest_pdfs.run(ingest_pdfs.parse_args(["--content-dir", content, "--out", out, "--run-id", "one",
                                                       "--ch-id", "10S04", "--write"]), db)
        with open(os.path.join(out, "one", "pages.jsonl"), encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        self.assertEqual(code, 0)
        self.assertEqual({r["source"]["file"] for r in records}, {"chapters/Class10/Science/en/10S04.pdf"})
        self.assertEqual([r["source"]["pdf_page"] for r in records], [1, 2, 3])  # pages of that file, for links
        self.assertEqual([r["source"]["printed_page"] for r in records], [72, 73, 74])
        self.assertTrue(all(FOOTER not in r["text"] for r in records))


class ScannedPageTest(unittest.TestCase):
    """is_scanned_page: a page-size picture or Tesseract's invisible font; anything else is a digital page."""

    def test_a_plain_text_page_is_digital(self):
        self.assertFalse(is_scanned_page(make_pdf([["Angles"]]), 1))

    def test_a_page_size_picture_means_scanned(self):
        self.assertTrue(is_scanned_page(scanned(make_pdf([["Angles"]])), 1))

    def test_the_invisible_ocr_font_means_scanned(self):
        document = fitz.open(stream=make_pdf([["Angles"]]), filetype="pdf")
        document.xref_set_key(document[0].get_fonts()[0][0], "BaseFont", "/GlyphLessFont")
        self.assertTrue(is_scanned_page(document.tobytes(), 1))

    def test_a_figure_on_a_digital_page_does_not_make_it_a_scan(self):
        document = fitz.open(stream=make_pdf([["Angles"]]), filetype="pdf")
        picture = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 8, 8))
        picture.clear_with(255)
        document[0].insert_image(fitz.Rect(72, 200, 400, 500), pixmap=picture, keep_proportion=False)
        self.assertFalse(is_scanned_page(document.tobytes(), 1))


# 25 distinct words: pages 1 and 3 of the plants guide hold all of them in different lines, so they form the
# English lexicon (a word on 2+ pages) without becoming a running line; page 2 is a picture with no text layer.
VOCAB = ("photosynthesis chlorophyll sunlight carbon dioxide oxygen glucose leaves stomata energy plants water roots "
         "stems flowers seeds pollen insects animals forest rivers mountains valleys clouds weather").split()
PLANTS = {"_id": ObjectId("000000000000000000000004"), "ft": "pdf", "fp": "../content/PhET/", "fn": "plants.pdf",
          "dn": "Plants Guide", "cl_lo": 10, "cl_hi": 10, "lang": "en", "ch_id": ["10S04"], "key1": "Science"}


def plants_pdf() -> bytes:
    lines = [" ".join(VOCAB[n:n + 5]) for n in range(0, 25, 5)]
    backwards = [" ".join(VOCAB[::-1][n:n + 5]) for n in range(0, 25, 5)]
    return make_pdf([lines, [], backwards])


class IngestFixesTest(unittest.TestCase):
    """Phase 2 Requirement 1 fixes: OCR fallback (6), grade set (1), language (2), subject (5), duplicates (4)."""

    def setUp(self):
        self.content = temp_dir(self)
        self.out = temp_dir(self)
        self.plants = plants_pdf()
        write_file(self.content, "PhET/plants.pdf", self.plants)
        write_file(self.content, "PhET/guide.pdf", guide_pdf())
        write_file(self.content, "textbooks/Class10/Science/Science_10_0016.pdf", textbook_pdf())
        self.db = FakeDb(activities=[CHAPTER_ITEM, GUIDE, PLANTS], chapters=[CHAPTER_ROW],
                         textbooks=[dict(TEXTBOOK, subject="science")])

    def run_cli(self, *extra: str, db: FakeDb | None = None) -> tuple[int, list[dict], dict]:
        argv = ["--content-dir", self.content, "--out", self.out, "--run-id", "fix-test", "--write", *extra]
        code = ingest_pdfs.run(ingest_pdfs.parse_args(argv), db or self.db)
        folder = os.path.join(self.out, "fix-test")
        with open(os.path.join(folder, "pages.jsonl"), encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
            return code, records, json.load(handle)

    def ocr_run(self) -> str:
        sha = hashlib.sha256(self.plants).hexdigest()
        folder = os.path.join(temp_dir(self), "ocr-test")
        os.makedirs(folder)
        header = {"schema": OCR_SCHEMA, "run_id": "ocr-test", "engine": {"name": "tesseract", "version": "5.5.0"},
                  "inputs": [{"file": "PhET/plants.pdf", "sha256": sha}]}
        row = {"file": "PhET/plants.pdf", "file_sha256": sha, "langs": "eng"}
        rows = [dict(row, page=1, variant="300dpi", dpi=300, text="zz qq"),          # healthy page: never replaced
                dict(row, page=2, variant="300dpi", dpi=300, text=" ".join(VOCAB)),  # 25 known words: used
                dict(row, page=2, variant="150dpi", dpi=150, text=" ".join(VOCAB[:22])),
                dict(row, page=3, variant="300dpi", dpi=300, file_sha256="0" * 64, text=" ".join(VOCAB))]
        with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(header, handle)
        with open(os.path.join(folder, "pages.jsonl"), "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in rows)
        return folder

    def test_ocr_fills_only_the_page_whose_text_layer_fails(self):
        code, records, report = self.run_cli("--activity-id", str(PLANTS["_id"]), "--ocr", self.ocr_run())
        self.assertEqual(code, 0)
        first, picture, third = records
        self.assertEqual((first["text_method"], first["text_check"]["reason"]), ("text_layer", "text_layer_ok"))
        self.assertEqual(first["text"].split(), VOCAB)
        self.assertEqual((picture["text"], picture["text_method"]), (" ".join(VOCAB), "ocr"))
        check = picture["text_check"]
        self.assertEqual((check["trigger"], check["used"], check["variant"], check["reason"]),
                         ("empty", True, "300dpi", "ocr_used"))
        self.assertEqual(check["ocr_source"], {"run": "ocr-test", "engine": {"name": "tesseract", "version": "5.5.0"},
                                               "variant": "300dpi", "dpi": 300, "langs": "eng"})
        self.assertEqual(check["ocr"]["150dpi"]["stats"]["known"], 22)
        self.assertEqual((picture["checked"], picture["validation"]["flags"]), (False, ["ocr_text"]))
        self.assertEqual(third["text_method"], "text_layer")  # its OCR row names another version of the file
        self.assertEqual(report["counts"]["pages_by_method"], {"text_layer": 2, "ocr": 1})
        self.assertEqual((report["empty_pages"], report["counts"]["empty_pages"]), ([], 0))
        self.assertEqual([p["reason"] for p in report["ocr_problems"]], ["sha256_mismatch"])
        self.assertEqual(report["counts"]["text_check"], {"text_layer_ok": 2, "ocr_used": 1})
        self.assertEqual(report["lexicons"]["en"]["words"], 25)

    def test_without_ocr_the_empty_page_stays_empty_and_flagged(self):
        _, records, report = self.run_cli("--activity-id", str(PLANTS["_id"]))
        picture = records[1]
        self.assertEqual((picture["text"], picture["text_check"]["reason"]), ("", "no_ocr"))
        self.assertEqual(picture["validation"], {"status": "flagged", "flags": ["empty_text"]})
        self.assertEqual(report["counts"]["validation"], {"passed": 2, "flagged": 1})

    def test_grade_set_and_subjects_are_added_and_the_curation_issue_reported(self):
        _, records, report = self.run_cli("--ch-id", "10S04", "--linked")
        chapter = [r for r in records if r["source"]["ft"] == "chapter"][0]["looma"]
        guide = [r for r in records if r["source"]["item_id"] == str(GUIDE["_id"])][0]["looma"]
        self.assertEqual((chapter["subjects"], chapter["subject_source"], chapter["grades"]),
                         (["science"], "chapter_id", [10]))
        self.assertEqual((guide["grade"]["lo"], guide["grade"]["hi"], guide["grades"]), (9, 10, [8, 9, 10]))
        # GUIDE has no key1-key4 in the fixture, so that is reported too; its subject still comes from 10S04.
        expected = ["curated_grade_excludes_linked_chapter", "subject_keys_empty"]
        self.assertEqual((guide["subjects"], guide["issues"]), (["science"], expected))
        issues = {i["item_id"]: i for i in report["metadata_issues"]}
        self.assertEqual((issues[str(GUIDE["_id"])]["issues"], list(issues)), (expected, [str(GUIDE["_id"])]))
        self.assertEqual(issues[str(GUIDE["_id"])]["linked_chapter_grades"], [8, 10])
        self.assertEqual(report["counts"]["item_issues"], {"curated_grade_excludes_linked_chapter": 1,
                                                           "subject_keys_empty": 1})

    def test_derived_fields_reach_the_records_and_the_report(self):
        book = dict(TEXTBOOK, subject="science", dn="Grade 10  Science", ndn="कक्षा 10 बिज्ञान")
        guide_item = dict(GUIDE, key1="Mathematics", key2="Electroagnetism", src="PhET")
        db = FakeDb(activities=[CHAPTER_ITEM, guide_item], chapters=[CHAPTER_ROW], textbooks=[book])
        _, records, report = self.run_cli("--ch-id", "10S04", "--linked", db=db)
        chapter = [r for r in records if r["source"]["ft"] == "chapter"][0]["derived"]
        guide = [r for r in records if r["source"]["ft"] == "pdf"][0]
        self.assertEqual((chapter["book_title_en"], chapter["book_title_np"], chapter["chapter_no"]),
                         ("Grade 10 Science", "कक्षा 10 बिज्ञान", 4))
        self.assertEqual((guide["derived"]["main_subject"], guide["looma"]["subjects"]), ("math", ["science"]))
        self.assertEqual((guide["derived"]["topics"], guide["looma"]["subject"]["key2"]),
                         (["Electromagnetism"], "Electroagnetism"))
        self.assertEqual(report["counts"]["main_subject"], {"science": 3, "math": 3})
        self.assertEqual(report["counts"]["main_subject_source"], {"chapter_id": 3, "key1": 3})
        issue = [i for i in report["metadata_issues"] if i["item_id"] == str(GUIDE["_id"])][0]
        self.assertIn("topic_misspelled", issue["issues"])
        self.assertEqual((issue["ndn"], issue["main_subject"]), (None, "math"))

    def test_a_pdf_without_lang_gets_the_language_of_its_script(self):
        item = dict(PLANTS, lang=None)
        _, records, report = self.run_cli("--activity-id", str(PLANTS["_id"]),
                                          db=FakeDb(activities=[item], chapters=[CHAPTER_ROW], textbooks=[TEXTBOOK]))
        looma = records[0]["looma"]
        self.assertEqual((looma["lang"], looma["lang_source"], looma["lang_raw"]), ("en", "detected_script", None))
        self.assertEqual(records[0]["record_id"], str(PLANTS["_id"]) + ":en:p1")
        self.assertIn("lang_missing", looma["issues"])
        self.assertEqual(report["counts"]["lang_source"], {"detected_script": 3})

    def test_identical_pdfs_share_a_duplicate_group(self):
        write_file(self.content, "PhET/guide_copy.pdf", guide_pdf())
        copy_item = dict(GUIDE, _id=ObjectId("000000000000000000000005"), fn="guide_copy.pdf")
        db = FakeDb(activities=[GUIDE, copy_item, PLANTS], chapters=[CHAPTER_ROW], textbooks=[TEXTBOOK])
        _, records, report = self.run_cli("--activity-id", str(GUIDE["_id"]), "--activity-id", str(copy_item["_id"]),
                                          "--activity-id", str(PLANTS["_id"]), db=db)
        groups = {r["source"]["item_id"]: r["duplicate_group"] for r in records}
        self.assertEqual(groups, {str(GUIDE["_id"]): "dup:en:" + str(copy_item["_id"]),
                                  str(copy_item["_id"]): "dup:en:" + str(copy_item["_id"]),
                                  str(PLANTS["_id"]): None})
        pair = report["duplicate_pairs"][0]
        self.assertEqual((pair["jaccard"], pair["containment"], report["counts"]["duplicate_groups"]), (1.0, 1.0, 1))


if __name__ == "__main__":
    unittest.main()
