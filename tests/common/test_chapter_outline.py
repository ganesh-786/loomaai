"""Tests for appai/common/chapter_outline.py: printed page numbers, topics of a chapter and people's answers about them.

A wrong page number sends a whole class to the wrong page, and an old approval must not cover a changed list, so both
have their own tests. Files go to temporary folders. Offline.
Run: python -m unittest tests.common.test_chapter_outline
"""

import os
import unittest
from dataclasses import replace

from appai.common.chapter_outline import (EXERCISE, TOPIC, WORD, ChapterPages, OutlineError, Row,
                                          current_outline_answers, fingerprint, make_outline_answer, nepali_page,
                                          outline_state, read_outline, read_outline_answers, read_pages, section_at,
                                          sections, topic_pages, write_pages, write_table)
from appai.common.review_log import APPROVED, CONFLICT, REJECTED, WAITING, ReviewError, append_answer
from tests.support import temp_dir

CELLS = Row("run-1", "10S04", TOPIC, 74, 74, "Cell division", "कोष विभाजन", "a-model", "proposed")
EXERCISES = replace(CELLS, kind=EXERCISE, page=86, page_np=86, title="Exercise", title_np="अभ्यास")
MENDEL = replace(CELLS, page=90, page_np=91, title="Heredity and Mendel", title_np="वंशानुक्रम र मेन्डल")
GENE = replace(CELLS, kind=WORD, page=82, page_np=82, title="gene", title_np="वंशाणु")
ROWS = [CELLS, EXERCISES, MENDEL, GENE]
# English chapter 15: the PDF holds the exercise before the lesson.
MIXED = ChapterPages((381, 390, 391, 392, 382, 383))


def answer(reviewer: str = "asha", rows: list[Row] = ROWS, **fields):
    data = {"ch_id": "10S04", "reviewer": reviewer, "verdict": "right", "wrong": [], "note": "", **fields}
    return make_outline_answer(data, {"10S04": rows}, "2026-12-27T10:00:00+00:00")


class PagesTest(unittest.TestCase):
    def test_pages_are_shown_in_printed_order_even_when_the_pdf_is_not(self):
        self.assertEqual(MIXED.numbers, (381, 382, 383, 390, 391, 392))
        self.assertEqual([MIXED.pdf_page(number) for number in MIXED.numbers], [1, 5, 6, 2, 3, 4])
        self.assertEqual([MIXED.number(pdf_page) for pdf_page in range(1, 7)], [381, 390, 391, 392, 382, 383])

    def test_a_number_the_chapter_doesn_t_have(self):
        self.assertIsNone(MIXED.pdf_page(385))
        self.assertEqual([MIXED.nearest(number) for number in (382, 385, 999, 1)], [382, 383, 392, 381])

    def test_the_file_keeps_the_order_and_stays_readable(self):
        path = os.path.join(temp_dir(self), "pages.csv")
        pages = {("10S15", "en"): MIXED, ("10S15", "np"): ChapterPages((381, 382, 383))}
        write_pages(path, pages, "run-1")
        self.assertEqual(read_pages(path), pages)
        with open(path, encoding="utf-8") as handle:
            self.assertIn("381 390-392 382-383", handle.read())

    def test_damaged_page_lists_are_refused(self):
        path = os.path.join(temp_dir(self), "pages.csv")
        for printed, message in (("5 5", "twice"), ("9-7", "9-7"), ("", "no pages"), ("a", "a"), ("0-3", "0")):
            with self.subTest(printed):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(f"run_id,ch_id,lang,printed\nrun-1,10S15,en,{printed}\n")
                with self.assertRaisesRegex(OutlineError, f"line 2.*{message}"):
                    read_pages(path)


class TopicsTest(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(temp_dir(self), "topics.csv")

    def test_a_page_belongs_to_the_last_section_that_starts_on_or_before_it(self):
        found = sections(ROWS)
        self.assertEqual([row.title for row in found], ["Cell division", "Exercise", "Heredity and Mendel"])
        english = [section_at(found, number, "en") for number in (73, 74, 85, 86, 89, 90, 110)]
        self.assertEqual(english, [0, 0, 0, 1, 1, 2, 2])
        self.assertEqual(section_at(found, 90, "np"), 1)

    def test_an_english_page_keeps_its_section_in_the_nepali_edition(self):
        """The editions differ by a page in places: Mendel starts on 90 in English and on 91 in Nepali."""
        found = sections([CELLS, EXERCISES, MENDEL, replace(MENDEL, page=94, page_np=93, title="Laws of Mendel")])
        self.assertEqual([nepali_page(found, number) for number in (74, 85, 90, 91, 92, 93, 94, 99)],
                         [74, 85, 91, 91, 92, 92, 94, 99])
        for number in (74, 90, 93, 94):
            with self.subTest(number):
                self.assertEqual(section_at(found, nepali_page(found, number), "np"), section_at(found, number, "en"))

    def test_the_pages_of_a_topic_end_where_the_next_section_starts(self):
        numbers = tuple(range(73, 93))
        self.assertEqual(topic_pages(ROWS, numbers), {0: tuple(range(73, 86)), 2: (90, 91, 92)})

    def test_a_file_reads_back_as_written_chapter_by_chapter(self):
        other = replace(CELLS, ch_id="10S05", page=111, page_np=111)
        write_table(self.path, [*ROWS, other], Row)
        self.assertEqual(read_outline(self.path), {"10S04": ROWS, "10S05": [other]})
        with self.assertRaises(FileExistsError):
            write_table(self.path, ROWS, Row)

    def test_bad_lists_are_refused_with_the_line_or_the_chapter(self):
        cases = {"line 2: unknown kind": [replace(CELLS, kind="part")],
                 "line 2: .* name in both languages": [replace(CELLS, title_np=" ")],
                 "10S04: .* no topic": [EXERCISES],
                 "10S04: .* book order": [MENDEL, CELLS],
                 "10S04: 'Exercise' .* same page": [CELLS, replace(EXERCISES, page=74)]}
        for message, rows in cases.items():
            with self.subTest(message):
                write_table(self.path, rows, Row, replace=True)
                with self.assertRaisesRegex(OutlineError, message):
                    read_outline(self.path)

    def test_a_line_with_a_missing_or_wrong_cell_is_refused(self):
        for line in ("run-1,10S04,topic,74,74,Cells\n", "run-1,10S04,topic,x,74,Cells,कोष,a,proposed\n"):
            with self.subTest(line):
                with open(self.path, "w", encoding="utf-8") as handle:
                    handle.write("run_id,ch_id,kind,page,page_np,title,title_np,made_by,status\n" + line)
                with self.assertRaisesRegex(OutlineError, "line 2"):
                    read_outline(self.path)


class AnswerTest(unittest.TestCase):
    def test_every_state_of_a_list(self):
        self.assertEqual(outline_state(ROWS, None), WAITING)
        asha, bina = answer(), answer("bina", verdict="wrong", wrong=[2])
        self.assertEqual(outline_state(ROWS, {"asha": asha}), APPROVED)
        self.assertEqual(outline_state(ROWS, {"bina": bina}), REJECTED)
        self.assertEqual(outline_state(ROWS, {"asha": asha, "bina": bina}), CONFLICT)

    def test_an_approval_does_not_cover_a_list_that_changed_later(self):
        changed = [CELLS, EXERCISES, replace(MENDEL, title="Mendel"), GENE]
        self.assertNotEqual(fingerprint(ROWS), fingerprint(changed))
        self.assertEqual(outline_state(changed, {"asha": answer()}), WAITING)
        self.assertEqual(current_outline_answers(changed, {"asha": answer()}), {})
        same = [replace(row, run_id="run-2") for row in ROWS]      # a new run with the same words changes nothing
        self.assertEqual(outline_state(same, {"asha": answer()}), APPROVED)

    def test_answers_are_stored_and_read_back(self):
        folder = os.path.join(temp_dir(self), "topics")
        given = answer(verdict="wrong", wrong=[3, 1], note="page 91")
        append_answer(folder, given)
        self.assertEqual(read_outline_answers(folder), {"10S04": {"asha": given}})
        self.assertEqual(given.wrong, (1, 3))

    def test_a_wrong_answer_is_refused(self):
        bad = [{"ch_id": "10S99"}, {"reviewer": "../x"}, {"verdict": "maybe"}, {"wrong": [1]}, {"wrong": None},
               {"verdict": "wrong"}, {"verdict": "wrong", "wrong": [5]}, {"verdict": "wrong", "wrong": [True]},
               {"verdict": "wrong", "wrong": [1, 1]}, {"note": 5}]
        for fields in bad:
            with self.subTest(fields), self.assertRaises(ReviewError):
                answer(**fields)


if __name__ == "__main__":
    unittest.main()
