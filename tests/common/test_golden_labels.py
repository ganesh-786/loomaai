"""Unit tests for appai/common/golden_labels.py.

What: checks that reviewed labels load, that every inconsistent or mistyped file is refused with the line named, that
a changed file is refused against its frozen hash, and the agreement of two reviewers.
Why: the labels are the yardstick for every model and store choice. A silently wrong label file makes every score
wrong without an error.
How: python -m unittest tests.common.test_golden_labels
Inputs: small JSONL files written to a temporary folder.
Side effects: temporary folders only.
"""

import hashlib
import json
import os
import unittest

from appai.common.golden_eval import Query
from appai.common.golden_labels import (ANSWERABLE, NO_SOURCE, OUT_OF_SCOPE, agreement, load_labels)
from tests.support import temp_dir

QUERIES = [Query("K01", "keyword", "en", "Heredity", "10S04"),
           Query("N01", "offtopic", "en", "How do planets cook rice?", "")]
GOOD = [{"id": "K01", "lang": "en", "answer": ANSWERABLE},
        {"id": "K01", "lang": "en", "item_id": "ch", "grade": 2, "pages": [77, 78], "reviewer": "r1"},
        {"id": "K01", "lang": "en", "item_id": "video", "grade": 1},
        {"id": "K01", "lang": "en", "item_id": "other", "grade": 0},
        {"id": "N01", "lang": "en", "answer": NO_SOURCE},
        {"id": "N01", "lang": "en", "item_id": "ch", "grade": 0}]


def write(folder: str, rows: list[dict], name: str = "labels.jsonl") -> str:
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    return path


class LoadLabelsTest(unittest.TestCase):
    def test_loads_answers_grades_and_pages(self):
        folder = temp_dir(self)
        path = write(folder, GOOD)
        labels = load_labels(path, QUERIES)
        with open(path, "rb") as file:
            self.assertEqual(labels.sha256, hashlib.sha256(file.read()).hexdigest())
        k01 = labels.queries["K01", "en"]
        self.assertEqual(k01.answer, ANSWERABLE)
        self.assertEqual(k01.grades, {"ch": 2, "video": 1, "other": 0})
        self.assertEqual(k01.pages, {"ch": (77, 78)})
        self.assertEqual(labels.queries["N01", "en"].answer, NO_SOURCE)

    def test_blank_lines_are_skipped(self):
        folder = temp_dir(self)
        path = write(folder, GOOD)
        with open(path, "a", encoding="utf-8") as file:
            file.write("\n")
        self.assertEqual(len(load_labels(path, QUERIES).queries), 2)

    def test_refuses_a_file_that_differs_from_the_frozen_hash(self):
        folder = temp_dir(self)
        path = write(folder, GOOD)
        with self.assertRaisesRegex(ValueError, "frozen"):
            load_labels(path, QUERIES, expected_sha256="0" * 64)

    def refused(self, rows: list[dict], message: str) -> None:
        folder = temp_dir(self)
        with self.assertRaisesRegex(ValueError, message):
            load_labels(write(folder, rows), QUERIES)

    def test_refuses_bad_json_naming_the_line(self):
        folder = temp_dir(self)
        path = write(folder, GOOD)
        with open(path, "a", encoding="utf-8") as file:
            file.write("{not json\n")
        with self.assertRaisesRegex(ValueError, "line 7"):
            load_labels(path, QUERIES)

    def test_refuses_unknown_keys(self):
        self.refused(GOOD + [{"id": "K01", "lang": "en", "item_id": "x", "grde": 1}], "unknown keys")

    def test_refuses_a_row_with_both_or_neither_answer_and_item(self):
        self.refused(GOOD + [{"id": "K01", "lang": "en", "answer": ANSWERABLE, "item_id": "x", "grade": 1}],
                     "exactly one")
        self.refused(GOOD + [{"id": "K01", "lang": "en"}], "exactly one")

    def test_refuses_question_not_in_golden_set(self):
        self.refused(GOOD + [{"id": "Z99", "lang": "en", "answer": NO_SOURCE}], "not in the golden set")

    def test_refuses_missing_and_repeated_answers(self):
        self.refused(GOOD[:4], "no answer row")
        self.refused(GOOD + [GOOD[4]], "twice")

    def test_refuses_repeated_item(self):
        self.refused(GOOD + [GOOD[2]], "twice")

    def test_refuses_grade_outside_zero_to_two_or_not_an_integer(self):
        for grade in (3, -1, 1.5, True, "2"):
            self.refused(GOOD + [{"id": "K01", "lang": "en", "item_id": "x", "grade": grade}], "grade")

    def test_refuses_bad_pages(self):
        self.refused(GOOD + [{"id": "K01", "lang": "en", "item_id": "x", "grade": 1, "pages": [0]}], "pages")
        self.refused(GOOD + [{"id": "K01", "lang": "en", "item_id": "x", "grade": 1, "pages": "77"}], "pages")

    def test_refuses_unknown_answer(self):
        rows = [dict(GOOD[0], answer="maybe")] + GOOD[1:]
        self.refused(rows, "answer")

    def test_answerable_needs_a_relevant_item(self):
        rows = [GOOD[0], dict(GOOD[1], grade=0), dict(GOOD[2], grade=0)] + GOOD[4:]
        self.refused(rows, "no item graded 1 or 2")

    def test_no_answer_question_must_not_have_a_relevant_item(self):
        self.refused(GOOD[:5] + [dict(GOOD[5], grade=1)], "graded 1 or 2")

    def test_label_must_agree_with_golden_type(self):
        # N01 is off-topic in the golden set; labelling it answerable means the golden set must be fixed first
        rows = GOOD[:4] + [dict(GOOD[4], answer=ANSWERABLE), dict(GOOD[5], grade=2)]
        self.refused(rows, "golden set")
        rows = [dict(GOOD[0], answer=OUT_OF_SCOPE), dict(GOOD[1], grade=0), dict(GOOD[2], grade=0)] + GOOD[3:]
        self.refused(rows, "golden set")


class AgreementTest(unittest.TestCase):
    def test_kappa_over_items_both_reviewers_labelled(self):
        other = [GOOD[0], dict(GOOD[1], grade=2), dict(GOOD[2], grade=0), GOOD[3], GOOD[4], GOOD[5],
                 {"id": "N01", "lang": "en", "item_id": "only-b", "grade": 0}]
        folder = temp_dir(self)
        a = load_labels(write(folder, GOOD, "a.jsonl"), QUERIES)
        b = load_labels(write(folder, other, "b.jsonl"), QUERIES)
        kappa, pairs = agreement(a, b)
        # pairs: ch 2/2, video 1/0, other 0/0, N01 ch 0/0 -> po 3/4; marginals a {2:1,1:1,0:2}, b {2:1,0:3}
        # pe = (1*1 + 1*0 + 2*3) / 16 = 7/16; kappa = (12/16 - 7/16) / (9/16) = 5/9
        self.assertEqual(pairs, 4)
        self.assertAlmostEqual(kappa, 5 / 9)

    def test_agreement_refuses_when_no_item_is_shared(self):
        folder = temp_dir(self)
        a = load_labels(write(folder, GOOD, "a.jsonl"), QUERIES)
        only_answers = [GOOD[0], dict(GOOD[1], item_id="z"), GOOD[4]]
        b = load_labels(write(folder, only_answers, "b.jsonl"), QUERIES)
        with self.assertRaisesRegex(ValueError, "no item"):
            agreement(a, b)


if __name__ == "__main__":
    unittest.main()
