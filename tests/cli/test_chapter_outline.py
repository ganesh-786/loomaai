"""Tests for appai/cli/chapter_outline.py: page numbers and questions from the book text, and the topic list check.

A small book in both editions is written as an ingest file in a temporary folder. Offline, no database, no model.
Run: python -m unittest tests.cli.test_chapter_outline
"""

import contextlib
import io
import json
import logging
import os
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from appai.cli import chapter_outline as cli
from appai.common.chapter_outline import EXERCISE, TOPIC, WORD, Row, read_pages, write_table
from appai.common.chapter_questions import Answer, read_answers, read_questions
from tests.support import temp_dir

# PDF page -> (printed number, text). As in English chapter 15, the exercise comes before the last lesson page.
ENGLISH = {1: (11, "Heredity\nCell division\nA cell divides."),
           2: (13, "Exercise\nChoose the correct option\na. How many?\ni. 1\nii. 2\niii. 3\niv. 4"),
           3: (12, "Laws of Mendel\nA gene is dominant.")}
NEPALI = {1: (11, "वंशानुक्रम\nकोष विभाजन"), 2: (12, "मेन्डलका नियमहरू\nवंशाणु"),
          3: (13, "अभ्यास\nसही विकल्प\n(क) कति ?\n(अ) १\n(आ) २\n(इ) ३\n(ई) ४")}
CELLS = Row("run-1", "10S04", TOPIC, 11, 11, "Cell division", "कोष विभाजन", "a-model", "proposed")
ROWS = [CELLS, replace(CELLS, page=12, page_np=12, title="Laws of Mendel", title_np="मेन्डलका नियम"),
        replace(CELLS, kind=EXERCISE, page=13, page_np=13, title="Exercise", title_np="अभ्यास"),
        replace(CELLS, kind=WORD, page=12, page_np=12, title="gene", title_np="वंशाणु")]


class OutlineCommandTest(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.folder = os.path.join(temp_dir(self), "book-v1")
        self.pages = os.path.join(temp_dir(self), "pages.jsonl")
        self.write_book(ENGLISH)
        write_table(os.path.join(self.folder, "topics.csv"), ROWS, Row)

    def write_book(self, english: dict) -> None:
        """Writes both editions, and one page of another PDF that the command must leave alone."""
        rows = [("chapter", lang, 70 + pdf_page, printed, text) for lang, book in (("en", english), ("np", NEPALI))
                for pdf_page, (printed, text) in book.items()]
        with open(self.pages, "w", encoding="utf-8") as handle:
            for ft, lang, pdf_page, printed, text in [*rows, ("pdf", "en", 1, None, "a guide")]:
                source = {"ft": ft, "pdf_page": pdf_page, "printed_page": printed}
                handle.write(json.dumps({"looma": {"ch_id": ["10S04"], "lang": lang}, "text": text, "source": source}) + "\n")

    def run_cli(self, *more: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["--pages", self.pages, "--book", "10S", "--outline", self.folder, "--run-id", "run-2", *more])
        return code, out.getvalue()

    def test_a_dry_run_reports_and_writes_nothing(self):
        code, out = self.run_cli()
        self.assertEqual(code, 0, out)
        self.assertIn("10S04 en: 11 13 12 (the PDF is not in book order)", out)
        self.assertIn("questions=1 complete_en=1 complete_np=1", out)
        self.assertEqual(os.listdir(self.folder), ["topics.csv"])

    def test_write_makes_the_page_and_question_files_once(self):
        self.assertEqual(self.run_cli("--write")[0], 0)
        self.assertEqual(read_pages(os.path.join(self.folder, "pages.csv"))["10S04", "en"].numbers, (11, 12, 13))
        question = read_questions(self.folder)["10S04-13-1"]
        self.assertEqual((question.text, question.b_np, question.run_id), ("How many?", "२", "run-2"))
        self.assertEqual(self.run_cli("--write")[0], 2)
        self.assertEqual(self.run_cli("--write", "--replace")[0], 0)

    def test_a_name_that_is_not_on_its_page_is_reported(self):
        write_table(os.path.join(self.folder, "topics.csv"),
                    [CELLS, replace(ROWS[1], title="Laws of Newton"), replace(ROWS[3], title_np="मकै")], Row, replace=True)
        code, out = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("10S04 page 12: 'Laws of Newton' is not on the English page", out)
        self.assertIn("10S04 page 12: 'मकै' is not on the Nepali page", out)

    def test_wrong_settings_and_files_stop_the_run(self):
        self.write_book({**ENGLISH, 3: (None, "no number")})
        self.assertEqual(self.run_cli()[0], 2)
        self.write_book({**ENGLISH, 3: (11, "a number twice")})
        self.assertEqual(self.run_cli()[0], 2)
        self.write_book(ENGLISH)
        self.assertEqual(self.run_cli("--explain", "runs/x_embeddinggemma-2-int8")[0], 2)      # no --models-dir

    def test_the_page_that_explains_an_answer_is_a_page_that_teaches_it(self):
        self.run_cli("--write")
        chunks = [{"text": "A cell divides.", "pdf_pages": [71]}, {"text": "A gene is dominant.", "pdf_pages": [73]}]
        vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
        asked = []

        class Model:
            def __init__(self, *_):
                pass

            def get(self, texts):
                asked.extend(texts)
                return np.array([[0, 1]], dtype=np.float32)

        for answer, text in ((2, "How many? 2"), (0, "How many?")):     # 0: the model has no answer, the page still helps
            with self.subTest(answer=answer), mock.patch.object(cli, "ItemVectors", Model), \
                    mock.patch.object(cli, "chapter_vectors", return_value=([chunks], [vectors])):
                write_table(os.path.join(self.folder, "answers.csv"),
                            [Answer("run-1", "10S04-13-1", answer, 2, 0, 0, "a-model", "proposed", "")], Answer, replace=True)
                asked.clear()
                code, out = self.run_cli("--explain", "runs/x_embeddinggemma-2-int8", "--models-dir", "m", "--write",
                                         "--replace")
                self.assertEqual(code, 0, out)
                self.assertEqual(asked, [text])
                found = read_answers(self.folder, read_questions(self.folder))["10S04-13-1"]
                self.assertEqual((found.answer, found.page, found.page_np, found.made_by),
                                 (answer, 12, 12, "a-model; page: embeddinggemma-2-int8"))

    def test_a_page_that_was_corrected_is_never_looked_up_again(self):
        self.run_cli("--write")
        corrected = Answer("run-1", "10S04-13-1", 2, 2, 11, 12, "a-model; page: read", "proposed", "")
        write_table(os.path.join(self.folder, "answers.csv"), [corrected], Answer)
        with mock.patch.object(cli, "chapter_vectors", side_effect=AssertionError("nothing to look up")):
            code, out = self.run_cli("--explain", "runs/x_embeddinggemma-2-int8", "--models-dir", "m", "--write", "--replace")
        self.assertEqual(code, 0, out)
        self.assertEqual(read_answers(self.folder, read_questions(self.folder))["10S04-13-1"], corrected)


class NameTest(unittest.TestCase):
    def test_words_may_carry_endings_and_marks_but_must_be_there(self):
        self.assertTrue(cli.on_page("Laws of Mendel", "Mendel's law: the laws ..."))
        self.assertTrue(cli.on_page("मेन्डलका नियम", "मेन्डलका नियमहरू"))
        self.assertTrue(cli.on_page("हाइड्रोकार्बन", "हाइड्रोकार्बन".replace("्", "्\u200d")))
        self.assertTrue(cli.on_page("एमोनियाका गुण", "एमोनिया ग्यासका भौतिक गुणहरू"))
        self.assertFalse(cli.on_page("Laws of Mendel", "Mendel's peas"))
        self.assertFalse(cli.on_page("एमोनियाका गुण", "एमोनिया ग्यास"))


if __name__ == "__main__":
    unittest.main()
