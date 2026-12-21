"""Tests for the page-level plumbing added to appai/common/activity*.py (issue #2).

Covers per-page text extraction, safe paths under the content folder, Looma integer fields, and where each
item's pages are (PDF activity: whole file; chapter: textbook pages from chapters.pn/len).
Run: python -m unittest discover -s tests -t .   (offline; no Mongo, no network)
"""

import unittest

from appai.common.activity import (PageSourceError, extract_page_texts, extract_text_from_pdf,
                                   parse_looma_int, resolve_content_path)
from appai.common.activity_chapter import ChapterActivity
from appai.common.activity_pdf import PdfActivity
from tests.support import FakeDb, make_pdf, temp_dir

THREE_PAGES = make_pdf([["page one"], ["page two", "second line"], ["page three"]])


class ExtractPageTextsTest(unittest.TestCase):
    def test_returns_one_text_per_page_in_order(self):
        texts = extract_page_texts(THREE_PAGES)
        self.assertEqual(len(texts), 3)
        self.assertIn("page one", texts[0])
        self.assertIn("second line", texts[1])
        self.assertIn("page three", texts[2])

    def test_joined_pages_equal_existing_extract_text_from_pdf(self):
        self.assertEqual("".join(extract_page_texts(THREE_PAGES)), extract_text_from_pdf(THREE_PAGES))

    def test_reads_only_the_requested_one_based_range(self):
        texts = extract_page_texts(THREE_PAGES, first_page=2, last_page=3)
        self.assertEqual(len(texts), 2)
        self.assertIn("page two", texts[0])

    def test_range_past_the_end_is_out_of_bounds(self):
        with self.assertRaises(PageSourceError) as caught:
            extract_page_texts(THREE_PAGES, first_page=2, last_page=4)
        self.assertEqual(caught.exception.reason, "page_range_out_of_bounds")

    def test_first_page_after_last_page_is_out_of_bounds(self):
        with self.assertRaises(PageSourceError) as caught:
            extract_page_texts(THREE_PAGES, first_page=3, last_page=2)
        self.assertEqual(caught.exception.reason, "page_range_out_of_bounds")

    def test_truncated_file_is_damaged_not_partially_read(self):
        # Without this check MuPDF returned pages 2-3 as empty text, with no error (probe, 2026-11-27).
        for data in (THREE_PAGES[: len(THREE_PAGES) // 3] + b"garbage", THREE_PAGES[: len(THREE_PAGES) // 2]):
            with self.subTest(size=len(data)), self.assertRaises(PageSourceError) as caught:
                extract_page_texts(data)
            self.assertEqual(caught.exception.reason, "damaged_pdf")

    def test_empty_bytes_are_unreadable_pdf(self):
        with self.assertRaises(PageSourceError) as caught:
            extract_page_texts(b"")
        self.assertEqual(caught.exception.reason, "unreadable_pdf")

    def test_non_pdf_bytes_are_unreadable_pdf(self):
        with self.assertRaises(PageSourceError) as caught:
            extract_page_texts(b"PK\x03\x04 this is a zip or docx file, not a pdf")
        self.assertEqual(caught.exception.reason, "unreadable_pdf")


class ResolveContentPathTest(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)

    def test_strips_the_looma_content_prefix(self):
        path = resolve_content_path(self.root, "../content/PhET/guide.pdf")
        self.assertTrue(path.endswith("/PhET/guide.pdf"))
        self.assertTrue(path.startswith(self.root) or "/" in path)

    def test_refuses_parent_traversal(self):
        with self.assertRaises(PageSourceError) as caught:
            resolve_content_path(self.root, "../content/../../etc/passwd")
        self.assertEqual(caught.exception.reason, "path_outside_content_dir")

    def test_refuses_an_absolute_path(self):
        with self.assertRaises(PageSourceError) as caught:
            resolve_content_path(self.root, "/etc/passwd")
        self.assertEqual(caught.exception.reason, "path_outside_content_dir")


class ParseLoomaIntTest(unittest.TestCase):
    def test_accepts_int_digit_string_and_integral_double(self):
        self.assertEqual(parse_looma_int(77), 77)
        self.assertEqual(parse_looma_int(" 38 "), 38)
        self.assertEqual(parse_looma_int(9.0), 9)

    def test_rejects_empty_missing_text_fraction_and_bool(self):
        for value in ("", None, "abc", 7.5, True, [], "1e3"):
            with self.subTest(value=value):
                self.assertIsNone(parse_looma_int(value))


class PdfActivityPageSourceTest(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)

    def test_relative_path_drops_the_content_prefix_and_covers_the_whole_file(self):
        source = PdfActivity({"_id": "a", "fp": "../content/PhET/", "fn": "guide.pdf"}).page_source(None, self.root)
        self.assertEqual(source.relative_path, "PhET/guide.pdf")
        self.assertEqual((source.first_page, source.last_page), (1, None))

    def test_missing_or_null_fp_uses_the_existing_default_folder(self):
        for doc in ({"_id": "a", "fn": "x.pdf"}, {"_id": "a", "fp": None, "fn": "x.pdf"}):
            with self.subTest(doc=doc):
                self.assertEqual(PdfActivity(doc).page_source(None, self.root).relative_path, "pdfs/x.pdf")

    def test_missing_or_empty_fn_is_no_file_name(self):
        for doc in ({"_id": "a", "fp": "../content/PhET/"}, {"_id": "a", "fp": "../content/PhET/", "fn": ""}):
            with self.subTest(doc=doc), self.assertRaises(PageSourceError) as caught:
                PdfActivity(doc).page_source(None, self.root)
            self.assertEqual(caught.exception.reason, "no_file_name")


TEXTBOOK_10S = {"prefix": "10S", "fp": "textbooks/Class10/Science/", "fn": "Science_10_0016.pdf",
                "nfn": "Science_10_Nepali_0020.pdf"}
CHAPTER_ACTIVITY = {"_id": "66cfa53deffa289e1ea97541", "ft": "chapter", "ID": "10S04", "dn": "Heredity"}


def chapter_db(chapter: dict, textbook: dict | None = TEXTBOOK_10S) -> FakeDb:
    return FakeDb(chapters=[chapter], textbooks=[textbook] if textbook else [])


class ChapterActivityPageSourceTest(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)

    def source(self, db: FakeDb):
        return ChapterActivity(dict(CHAPTER_ACTIVITY)).page_source(db, self.root)

    def test_pages_come_from_pn_and_len_in_the_textbook_pdf(self):
        source = self.source(chapter_db({"_id": "10S04", "pn": 77, "len": 38}))
        self.assertEqual(source.relative_path, "textbooks/Class10/Science/Science_10_0016.pdf")
        self.assertEqual((source.first_page, source.last_page), (77, 114))

    def test_page_range_matches_split_py_arithmetic(self):
        # split.py:80-81 uses 0-based firstPage = pn - 1 and lastPage = pn + len - 2.
        for pn, length in ((77, 38), (1, 1), (5, 2), (123, 21)):
            with self.subTest(pn=pn, length=length):
                source = self.source(chapter_db({"_id": "10S04", "pn": pn, "len": length}))
                self.assertEqual((source.first_page - 1, source.last_page - 1), (pn - 1, pn + length - 2))

    def test_digit_strings_are_accepted(self):
        source = self.source(chapter_db({"_id": "10S04", "pn": "77", "len": "38"}))
        self.assertEqual((source.first_page, source.last_page), (77, 114))

    def test_empty_missing_or_zero_range_is_no_page_range(self):
        # 862 chapters hold "" and 84 have no pn/len (local looma-db, 2026-11-27); split.py:79 skips len 0.
        for chapter in ({"_id": "10S04", "pn": "", "len": ""}, {"_id": "10S04"},
                        {"_id": "10S04", "pn": 5, "len": 0}, {"_id": "10S04", "pn": 0, "len": 3}):
            with self.subTest(chapter=chapter), self.assertRaises(PageSourceError) as caught:
                self.source(chapter_db(chapter))
            self.assertEqual(caught.exception.reason, "no_page_range")

    def test_textbook_without_english_file_is_no_english_textbook(self):
        textbook = dict(TEXTBOOK_10S, fn="")
        with self.assertRaises(PageSourceError) as caught:
            self.source(chapter_db({"_id": "10S04", "pn": 77, "len": 38}, textbook))
        self.assertEqual(caught.exception.reason, "no_english_textbook")

    def test_missing_textbook_is_textbook_not_found(self):
        with self.assertRaises(PageSourceError) as caught:
            self.source(chapter_db({"_id": "10S04", "pn": 77, "len": 38}, None))
        self.assertEqual(caught.exception.reason, "textbook_not_found")

    def test_missing_chapter_row_is_chapter_not_found(self):
        with self.assertRaises(PageSourceError) as caught:
            self.source(FakeDb(textbooks=[TEXTBOOK_10S]))
        self.assertEqual(caught.exception.reason, "chapter_not_found")


class ChapterActivityNepaliPageSourceTest(unittest.TestCase):
    """The Nepali edition: textbooks.nfn and chapters.npn/nlen (5SS07.03: npn 134, nlen 6, local looma-db)."""

    def setUp(self):
        self.root = temp_dir(self)

    def source(self, db: FakeDb, lang: str = "np"):
        return ChapterActivity(dict(CHAPTER_ACTIVITY)).page_source(db, self.root, lang=lang)

    def test_nepali_pages_come_from_npn_and_nlen_in_the_nepali_file(self):
        source = self.source(chapter_db({"_id": "10S04", "pn": 70, "len": 5, "npn": 77, "nlen": 38}))
        self.assertEqual(source.relative_path, "textbooks/Class10/Science/Science_10_Nepali_0020.pdf")
        self.assertEqual((source.first_page, source.last_page), (77, 114))

    def test_a_nepali_only_book_works_without_an_english_file_or_range(self):
        textbook = {"prefix": "5SS", "fp": "textbooks/Class5/SocialStudies/", "fn": "",
                    "nfn": "SocialStudies_5_Nepali_0005.pdf"}
        activity = dict(CHAPTER_ACTIVITY, ID="5SS07.03")
        db = FakeDb(chapters=[{"_id": "5SS07.03", "pn": "", "len": "", "npn": 134, "nlen": 6}], textbooks=[textbook])
        source = ChapterActivity(activity).page_source(db, self.root, lang="np")
        self.assertEqual((source.relative_path, source.first_page, source.last_page),
                         ("textbooks/Class5/SocialStudies/SocialStudies_5_Nepali_0005.pdf", 134, 139))

    def test_textbook_without_nepali_file_is_no_nepali_textbook(self):
        textbook = dict(TEXTBOOK_10S, nfn="")
        with self.assertRaises(PageSourceError) as caught:
            self.source(chapter_db({"_id": "10S04", "npn": 77, "nlen": 38}, textbook))
        self.assertEqual(caught.exception.reason, "no_nepali_textbook")

    def test_empty_nepali_range_is_no_page_range(self):
        with self.assertRaises(PageSourceError) as caught:
            self.source(chapter_db({"_id": "10S04", "pn": 77, "len": 38, "npn": "", "nlen": ""}))
        self.assertEqual(caught.exception.reason, "no_page_range")

    def test_default_is_still_the_english_edition(self):
        source = ChapterActivity(dict(CHAPTER_ACTIVITY)).page_source(
            chapter_db({"_id": "10S04", "pn": 77, "len": 38, "npn": 1, "nlen": 2}), self.root)
        self.assertEqual(source.relative_path, "textbooks/Class10/Science/Science_10_0016.pdf")

    def test_unknown_language_is_refused(self):
        with self.assertRaises(ValueError):
            self.source(chapter_db({"_id": "10S04", "npn": 77, "nlen": 38}), lang="hi")


if __name__ == "__main__":
    unittest.main()
