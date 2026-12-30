"""Tests for appai/common/review_log.py: the log of people's answers and the rule that combines them.

A review costs a person's time and decides what a class sees, so losing or misreading one must not pass silently.
Files go to temporary folders. Offline.
Run: python -m unittest tests.common.test_review_log
"""

import os
import unittest
from dataclasses import dataclass

from appai.common.review_log import (APPROVED, CONFLICT, REJECTED, WAITING, ReviewError, append_answer, check_person,
                                     combine, latest_answers, tally)
from tests.support import temp_dir


@dataclass(frozen=True)
class Vote:
    key: str
    reviewer: str
    good: bool


def build(data: dict) -> Vote:
    if type(data.get("good")) is not bool:
        raise ValueError("good must be true or false")
    return Vote(**data)


class LogTest(unittest.TestCase):
    def setUp(self):
        self.folder = os.path.join(temp_dir(self), "answers")

    def test_the_latest_answer_of_each_person_counts_and_older_ones_stay_on_file(self):
        for vote in (Vote("x", "asha", False), Vote("x", "asha", True), Vote("x", "bina", False), Vote("y", "bina", True)):
            append_answer(self.folder, vote)
        latest = latest_answers(self.folder, build)
        self.assertEqual({name: vote.good for name, vote in latest["x"].items()}, {"asha": True, "bina": False})
        self.assertEqual(set(latest), {"x", "y"})
        with open(os.path.join(self.folder, "asha.jsonl"), encoding="utf-8") as handle:
            self.assertEqual(len(handle.readlines()), 2)

    def test_no_folder_means_no_answers(self):
        self.assertEqual(latest_answers(self.folder, build), {})

    def test_other_files_and_folders_beside_the_answers_are_ignored(self):
        append_answer(self.folder, Vote("x", "asha", True))
        os.makedirs(os.path.join(self.folder, "topics"))
        with open(os.path.join(self.folder, "notes.txt"), "w", encoding="utf-8") as handle:
            handle.write("not an answer")
        self.assertEqual(set(latest_answers(self.folder, build)), {"x"})

    def test_a_damaged_or_unknown_line_is_named_not_skipped(self):
        append_answer(self.folder, Vote("x", "asha", True))
        path = os.path.join(self.folder, "asha.jsonl")
        for line in ('{"key": "x\n', '{"key": "x", "reviewer": "asha", "good": "yes"}\n', '[1]\n', '{"good": true}\n'):
            with self.subTest(line):
                with open(path, "r+", encoding="utf-8") as handle:
                    first = handle.readline()
                    handle.truncate(len(first.encode()))
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(line)
                with self.assertRaisesRegex(ReviewError, "asha.jsonl line 2"):
                    latest_answers(self.folder, build)


class PersonTest(unittest.TestCase):
    def test_a_name_is_also_a_file_name_so_nothing_else_is_allowed(self):
        self.assertEqual(check_person("asha_2", "  two \n words "), "two words")
        for name in ("../x", "", "a", "a b", "x" * 31, None, 5):
            with self.subTest(name), self.assertRaisesRegex(ReviewError, "name"):
                check_person(name, "")

    def test_a_note_has_a_limit(self):
        for note in ("x" * 501, 5, None):
            with self.subTest(str(note)[:5]), self.assertRaisesRegex(ReviewError, "note"):
                check_person("asha", note)


class CombineTest(unittest.TestCase):
    def test_every_outcome(self):
        cases = [([], WAITING), ([True], APPROVED), ([True, True], APPROVED), ([False], REJECTED),
                 ([True, False], CONFLICT)]
        for votes, expected in cases:
            with self.subTest(votes):
                self.assertEqual(combine(votes), expected)

    def test_the_counts_for_a_review_page(self):
        self.assertEqual(tally([APPROVED, WAITING, APPROVED, REJECTED, CONFLICT]),
                         {"total": 5, "reviewed": 4, "approved": 2, "rejected": 1, "conflict": 1})
        self.assertEqual(tally([])["reviewed"], 0)


if __name__ == "__main__":
    unittest.main()
