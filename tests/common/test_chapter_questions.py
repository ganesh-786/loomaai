"""Tests for appai/common/chapter_questions.py: reading the book's questions and deciding which ones a class may see.

The page texts are shortened from the Grade 10 Science book, with its own irregular labels. A wrong answer in front of a
class is worse than no question, so every way to refuse one has a test. Offline.
Run: python -m unittest tests.common.test_chapter_questions
"""

import os
import unittest
from dataclasses import replace

from appai.common.chapter_outline import OutlineError, write_table
from appai.common.chapter_questions import (Answer, Question, current_question_answers, find_questions,
                                            make_question_answer, pair_questions, question_state, read_answers,
                                            read_question_answers, read_questions, shown)
from appai.common.review_log import APPROVED, CONFLICT, REJECTED, WAITING, ReviewError, append_answer
from tests.support import temp_dir

PEA = Question("run-1", "10S04", 107, 1, 107, 107, "no", "What plant did Mendel use?", "pea", "gram", "maize", "bean",
               "मेन्डलले कुन बिरुवा लिएका थिए ?", "चना", "केराउ", "मकै", "सिमी")
SUGGESTED = Answer("run-1", PEA.id, 1, 2, 92, 93, "a-model", "proposed", "")


def person(reviewer: str = "asha", question: Question = PEA, **fields):
    data = {"question_id": question.id, "reviewer": reviewer, "verdict": "use", "answer": 1, "answer_np": 2, "page": 92,
            "page_np": 93, "note": "", **fields}
    return make_question_answer(data, {question.id: question}, "2026-12-27T10:00:00+00:00")


class FindTest(unittest.TestCase):
    def read(self, *lines: str, lang: str = "en"):
        start = {"en": "1. Choose the correct option:", "np": "1. तलका प्रश्नको सही विकल्प छनोट गर्नुहोस् :"}[lang]
        return find_questions([(12, "\n".join(["Exercise", start, *lines]))], lang)

    def test_both_ways_the_english_book_writes_labels(self):
        for labels in (("a.", "i.", "ii.", "iii.", "iv."), ("(a)", "(i)", "(ii)", "(iii)", "(iv)")):
            with self.subTest(labels):
                found = self.read(*(f"{label} {text}" for label, text in zip(labels, ("Unit?", "N", "Pa", "kg", "J"))),
                                  "2. Give reason:", "a. Joule is a derived unit.")
                self.assertEqual([(q.text, q.options) for q in found], [("Unit?", {0: "N", 1: "Pa", 2: "kg", 3: "J"})])

    def test_the_ninth_question_is_not_taken_for_an_option(self):
        questions = [line for letter in "abcdefghi" for line in
                     (f"({letter}) {letter}?", "(i) 1", "(ii) 2", "(iii) 3", "(iv) 4")]
        found = self.read(*questions)
        self.assertEqual([q.label for q in found], list("abcdefghi"))
        self.assertEqual({len(q.options) for q in found}, {4})

    def test_a_question_runs_over_lines_and_pages(self):
        found = find_questions([(86, "Choose the best option\na. What is\nX in HCl + X?\ni. NaOH"),
                                (87, "ii. Na\niii. NaH\nmore\niv. Zn\nb. Next?\ni. 1")], "en")
        self.assertEqual((found[0].text, found[0].page, found[0].options[2]), ("What is X in HCl + X?", 86, "NaH more"))
        self.assertEqual((found[1].page, len(found[1].options)), (87, 1))

    def test_nepali_labels_and_a_label_the_book_prints_twice(self):
        found = self.read("(क) एकाइ ?", "(अ) एक", "(आ) दुई", "(इ) तीन", "(इ) चार", "(ख) अर्को ?", lang="np")
        self.assertEqual(found[0].options, {0: "एक", 1: "दुई", 2: "तीन", 3: "चार"})
        self.assertEqual(len(found), 2)

    def test_each_edition_may_use_the_other_s_labels(self):
        self.assertEqual(self.read("(a) Order?", "(अ) one", "(आ) two", "(इ) three", "(ई) four")[0].options[3], "four")
        self.assertEqual(self.read("(क) एकाइ ?", "(i) N", "(ii) Pa", "(iii) kg", "(iv) J", lang="np")[0].options[3], "J")

    def test_options_out_of_order_keep_their_own_label(self):
        self.assertEqual(self.read("(d) (d) no", "(a) (a) W?", "(i) 1", "(ii) 2", "(iv) 4", "(iii) 3")[0].options,
                         {0: "1", 1: "2", 2: "3", 3: "4"})

    def test_a_question_letter_the_book_prints_twice_still_starts_a_question(self):
        """English page 238 has a, b, c, d, d, f."""
        found = self.read(*(line for letter in "abcddf" for line in
                            (f"({letter}) Q?", "(i) 1", "(ii) 2", "(iii) 3", "(iv) 4")))
        self.assertEqual([len(q.options) for q in found], [4] * 6)

    def test_a_question_with_a_picture_or_a_table_is_marked(self):
        found = self.read("a. Which stage?Figure", "Picture: a bee in a cell.", "i. egg", "ii. larva", "iii. pupa", "iv. adult",
                          "b. On what basis?", "Order; Energy; Distance", "i; More; Less", "ii; Less; More", "iii; a; b",
                          "iv; c; d", "c. None?")
        self.assertEqual([(q.text, q.picture) for q in found],
                         [("Which stage?", True), ("On what basis?", True), ("None?", False)])
        self.assertEqual(found[1].options[0], "More; Less")

    def test_no_exercise_text_means_no_questions(self):
        self.assertEqual(find_questions([(5, "a. A list in a lesson\ni. one")], "en"), [])


class PairTest(unittest.TestCase):
    def test_the_editions_are_paired_by_order_and_gaps_are_reported(self):
        english = find_questions([(9, "Choose the correct option\na. One?\ni. 1\nii. 2\niii. 3\niv. 4\nb. Two?\ni. 1")], "en")
        nepali = find_questions([(9, "सही विकल्प\n(क) एक ?\n(अ) १\n(आ) २\n(इ) ३\n(ई) ४")], "np")
        questions, problems = pair_questions("run-1", "10S01", 9, english, nepali)
        self.assertEqual([(q.id, q.text_np, q.complete("en"), q.complete("np")) for q in questions],
                         [("10S01-9-1", "एक ?", True, True), ("10S01-9-2", "", False, False)])
        self.assertEqual(problems, ["10S01-9-2: en has 1 of 4 options", "10S01-9-2: np is missing"])
        self.assertEqual(questions[1].page_np, 0)


class FileTest(unittest.TestCase):
    def setUp(self):
        self.folder = temp_dir(self)
        write_table(os.path.join(self.folder, "questions.csv"), [PEA], Question)

    def test_files_read_back_as_written(self):
        write_table(os.path.join(self.folder, "answers.csv"), [SUGGESTED], Answer)
        questions = read_questions(self.folder)
        self.assertEqual(questions, {PEA.id: PEA})
        self.assertEqual(read_answers(self.folder, questions), {PEA.id: SUGGESTED})

    def test_wrong_files_are_refused(self):
        for answer in (replace(SUGGESTED, question_id="10S04-1-1"), replace(SUGGESTED, answer=5),
                       replace(SUGGESTED, page_np=-1)):
            with self.subTest(answer):
                write_table(os.path.join(self.folder, "answers.csv"), [answer], Answer, replace=True)
                with self.assertRaisesRegex(OutlineError, "answers.csv"):
                    read_answers(self.folder, {PEA.id: PEA})
        write_table(os.path.join(self.folder, "questions.csv"), [PEA, PEA], Question, replace=True)
        with self.assertRaisesRegex(OutlineError, "twice"):
            read_questions(self.folder)

    def test_no_files_mean_no_questions(self):
        self.assertEqual(read_questions(os.path.join(self.folder, "none")), {})
        self.assertEqual(read_answers(self.folder, {}), {})


class ApprovalTest(unittest.TestCase):
    def test_every_state_of_a_question(self):
        cases = [([], WAITING), ([person()], APPROVED), ([person(verdict="skip")], REJECTED),
                 ([person(), person("bina")], APPROVED), ([person(), person("bina", answer=3)], CONFLICT),
                 ([person(), person("bina", verdict="skip")], CONFLICT)]
        for answers, expected in cases:
            with self.subTest(expected=expected, n=len(answers)):
                self.assertEqual(question_state(PEA, {a.reviewer: a for a in answers}), expected)

    def test_an_approval_does_not_cover_a_question_that_changed_later(self):
        self.assertEqual(question_state(replace(PEA, a="gram", b="pea"), {"asha": person()}), WAITING)
        self.assertEqual(current_question_answers(replace(PEA, a="gram", b="pea"), {"asha": person()}), {})
        self.assertEqual(question_state(replace(PEA, run_id="run-2"), {"asha": person()}), APPROVED)

    def test_a_class_sees_the_person_s_answer_not_the_model_s(self):
        self.assertIsNone(shown(PEA, SUGGESTED, None))
        old, new = person(answer=3), replace(person("bina", answer=3, page=94), decided_at="2026-12-28T10:00:00+00:00")
        self.assertEqual(shown(PEA, SUGGESTED, {"asha": old, "bina": new}), (new, True))
        self.assertEqual([new.option(lang) for lang in ("en", "np")], [3, 2])
        self.assertEqual([new.explained(lang) for lang in ("en", "np")], [94, 93])      # each edition has its own page
        self.assertIsNone(shown(PEA, SUGGESTED, {"asha": person(verdict="skip")}, preview=True))

    def test_preview_shows_the_model_s_answer_as_not_reviewed(self):
        self.assertEqual(shown(PEA, SUGGESTED, None, preview=True), (SUGGESTED, False))
        self.assertIsNone(shown(PEA, None, None, preview=True))
        self.assertIsNone(shown(PEA, replace(SUGGESTED, answer=0, answer_np=0), None, preview=True))

    def test_a_wrong_answer_is_refused(self):
        bad = [{"question_id": "x"}, {"reviewer": "a b"}, {"verdict": "maybe"}, {"answer": None}, {"answer": 5},
               {"answer": True}, {"answer_np": -1}, {"page": -1}, {"page": "92"}, {"page_np": None}, {"note": "x" * 501}]
        for fields in bad:
            with self.subTest(fields), self.assertRaises(ReviewError):
                person(**fields)

    def test_one_edition_may_have_no_right_option(self):
        """Four questions of the book are like that: on page 136 the English table is misprinted, the Nepali one isn't."""
        answer = person(answer=0)
        self.assertEqual((answer.answer, answer.answer_np), (0, 2))
        self.assertEqual(question_state(PEA, {"asha": answer}), APPROVED)
        self.assertEqual(question_state(PEA, {"asha": answer, "bina": person("bina")}), CONFLICT)
        with self.assertRaisesRegex(ReviewError, "no right option"):
            person(answer=0, answer_np=0)

    def test_a_question_that_only_one_edition_has_needs_one_answer(self):
        english = replace(PEA, text_np="", a_np="", b_np="", c_np="", d_np="", page_np=0)
        self.assertEqual(person(question=english, answer_np=0).answer_np, 0)
        with self.assertRaises(ReviewError):
            person(question=english, answer_np=2)

    def test_answers_are_stored_and_read_back(self):
        folder = temp_dir(self)
        append_answer(folder, person(note="see the table"))
        self.assertEqual(read_question_answers(folder)[PEA.id]["asha"].note, "see the table")


if __name__ == "__main__":
    unittest.main()
