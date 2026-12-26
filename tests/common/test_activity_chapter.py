"""Tests for where a chapter's pages come from: its whole textbook, or its single-chapter PDF when the book is absent.

Run: python -m unittest tests.common.test_activity_chapter   (offline; a fake read-only database and small PDFs)
"""

import unittest

from appai.common.activity import PageSourceError
from appai.common.activity_chapter import ChapterActivity
from tests.support import FakeDb, make_pdf, temp_dir, write_file

BOOK = {"prefix": "10M", "fp": "textbooks/Class10/Math/", "fn": "Math_10.pdf", "nfn": "Math_10_Nepali.pdf"}
ROW = {"_id": "10M02", "pn": 4, "len": 2, "npn": 5, "nlen": 3}
ITEM = {"_id": "66cfa53deffa289e1ea97242", "ft": "chapter", "ID": "10M02", "dn": "Compound Interest"}
ENGLISH = "chapters/Class10/Math/en/10M02.pdf"
NEPALI = "chapters/Class10/Math/np/10M02-nepali.pdf"


def pages(count: int) -> bytes:
    return make_pdf([[f"page {n}"] for n in range(1, count + 1)])


class ChapterPageSourceTest(unittest.TestCase):
    def setUp(self):
        self.content = temp_dir(self)

    def source(self, lang: str = "en", book: dict = BOOK, row: dict = ROW):
        return ChapterActivity(ITEM).page_source(FakeDb(chapters=[row], textbooks=[book]), self.content, lang=lang)

    def test_the_whole_book_is_used_when_it_is_there_even_if_a_chapter_file_exists_too(self):
        write_file(self.content, "textbooks/Class10/Math/Math_10.pdf", pages(9))
        write_file(self.content, ENGLISH, pages(2))
        source = self.source()
        self.assertEqual((source.relative_path, source.first_page, source.last_page),
                         ("textbooks/Class10/Math/Math_10.pdf", 4, 5))

    def test_a_chapter_file_is_read_from_its_first_page_when_the_book_is_absent(self):
        write_file(self.content, ENGLISH, pages(2))
        write_file(self.content, NEPALI, pages(3))
        for lang, path, last in (("en", ENGLISH, 2), ("np", NEPALI, 3)):
            with self.subTest(lang):
                source = self.source(lang)
                self.assertEqual((source.relative_path, source.first_page, source.last_page), (path, 1, last))
                self.assertTrue(source.path.endswith(path))

    def test_a_chapter_file_with_another_page_count_than_looma_is_refused(self):
        for count in (1, 3):  # an older or a wrongly split copy: some pages would be missing or foreign
            with self.subTest(count):
                write_file(self.content, ENGLISH, pages(count))
                with self.assertRaises(PageSourceError) as caught:
                    self.source()
                self.assertEqual(caught.exception.reason, "chapter_file_page_count")

    def test_an_unreadable_chapter_file_is_reported_as_unreadable(self):
        write_file(self.content, ENGLISH, b"%PDF-1.7 not really")
        with self.assertRaises(PageSourceError) as caught:
            self.source()
        self.assertIn(caught.exception.reason, ("unreadable_pdf", "damaged_pdf"))

    def test_without_either_file_the_book_is_named_so_the_run_reports_it_missing(self):
        self.assertEqual(self.source().relative_path, "textbooks/Class10/Math/Math_10.pdf")

    def test_a_book_folder_outside_textbooks_never_guesses_a_chapter_path(self):
        write_file(self.content, ENGLISH, pages(2))
        self.assertEqual(self.source(book=dict(BOOK, fp="other/Class10/Math/")).relative_path,
                         "other/Class10/Math/Math_10.pdf")


if __name__ == "__main__":
    unittest.main()
