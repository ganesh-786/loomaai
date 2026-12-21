"""Unit tests for appai/cli/build_item_labels.py, which turns reviewed item-topic grades into golden-set labels.

What: checks that every question gets a grade for every item, that off-topic questions get only 0, that draft
(unreviewed) rows are refused unless asked for, and that each bad input is refused with the row it came from.
Why: these labels decide every Hit, Precision, MRR and nDCG number of the 2026-12-10 experiment; a wrong join of a
question to a topic column would give a confident wrong verdict.
How: python -m unittest tests.cli.test_build_item_labels
Inputs: small CSV files written here. Side effects: temporary folders only. No Qdrant, Mongo or network.
"""

import contextlib
import csv
import io
import json
import os
import unittest

from appai.cli import build_item_labels as bil
from appai.common.golden_eval import load_golden
from appai.common.golden_labels import ANSWERABLE, NO_SOURCE, load_labels
from tests.support import temp_dir

GOLDEN = [
    {"id": "K01", "type": "keyword", "lang": "en", "query": "Heredity", "expect_ch": "10S04"},
    {"id": "K01", "type": "keyword", "lang": "ne", "query": "वंशानुक्रम", "expect_ch": "10S04"},
    {"id": "S01", "type": "student", "lang": "en", "query": "climate of Nepal", "expect_ch": "5SS07.03"},
    {"id": "N01", "type": "offtopic", "lang": "en", "query": "how to bake bread", "expect_ch": ""},
]
FIELDS = ["item_id", "kind", "title", "title_np", "ch_id", "langs", "chunks", "heredity_10S04", "nature_5SS07_03",
          "confidence", "reason", "review", "reviewer", "review_note"]


def item(item_id: str, heredity: str, nature: str, review: str = "ok", reviewer: str = "Ganesh",
         langs: str = "en np") -> dict:
    return {"item_id": item_id, "kind": "chapter", "title": item_id, "title_np": "", "ch_id": "", "langs": langs,
            "chunks": "1", "heredity_10S04": heredity, "nature_5SS07_03": nature, "confidence": "high",
            "reason": "", "review": review, "reviewer": reviewer, "review_note": ""}


ITEMS = [item("heredity-ch", "2", "0"), item("dna-video", "1", "0"), item("nepal-ch", "0", "2"),
         item("bread-guide", "0", "0")]


def write_csv(path: str, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class BuildLabelsTest(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)
        self.golden = os.path.join(self.dir, "golden.csv")
        write_csv(self.golden, ["id", "type", "lang", "query", "expect_ch"], GOLDEN)
        self.items = os.path.join(self.dir, "items.csv")
        self.out = os.path.join(self.dir, "labels.jsonl")

    def build(self, rows: list[dict], allow_draft: bool = False) -> list[dict]:
        write_csv(self.items, FIELDS, rows)
        return bil.build_labels(load_golden(self.golden), bil.read_item_topics(self.items, allow_draft))

    def test_every_question_grades_every_item_from_its_topic_column(self):
        rows = self.build(ITEMS)
        grades = {(r["id"], r["lang"], r["item_id"]): r["grade"] for r in rows if "item_id" in r}
        self.assertEqual(len(grades), 4 * 4)
        self.assertEqual(grades[("K01", "ne", "heredity-ch")], 2)
        self.assertEqual(grades[("K01", "en", "dna-video")], 1)
        self.assertEqual(grades[("K01", "en", "nepal-ch")], 0)
        self.assertEqual(grades[("S01", "en", "nepal-ch")], 2)
        self.assertEqual(grades[("S01", "en", "heredity-ch")], 0)

    def test_offtopic_questions_are_no_relevant_source_with_every_item_at_zero(self):
        rows = self.build(ITEMS)
        answers = {(r["id"], r["lang"]): r["answer"] for r in rows if "answer" in r}
        self.assertEqual(answers[("N01", "en")], NO_SOURCE)
        self.assertEqual(answers[("K01", "en")], ANSWERABLE)
        self.assertEqual({r["grade"] for r in rows if r.get("id") == "N01" and "item_id" in r}, {0})

    def test_output_loads_with_load_labels_and_reports_its_hash(self):
        write_csv(self.items, FIELDS, ITEMS)
        with contextlib.redirect_stderr(io.StringIO()):
            code = bil.main([self.golden, self.items, "--out", self.out])
        self.assertEqual(code, 0)
        labels = load_labels(self.out, load_golden(self.golden))
        self.assertEqual(labels.queries[("K01", "en")].grades["heredity-ch"], 2)
        with open(self.out, encoding="utf-8") as file:
            reviewers = {json.loads(line).get("reviewer") for line in file}
        self.assertEqual(reviewers, {"Ganesh"})

    def test_draft_rows_are_refused_unless_allowed_and_then_marked_unreviewed(self):
        draft = [dict(row, review="", reviewer="") for row in ITEMS]
        with self.assertRaisesRegex(ValueError, "line 2: not reviewed"):
            self.build(draft)
        rows = self.build(draft, allow_draft=True)
        self.assertEqual({r["reviewer"] for r in rows}, {bil.DRAFT_REVIEWER})

    def test_reviewed_row_needs_a_reviewer_name(self):
        with self.assertRaisesRegex(ValueError, "line 3: .*reviewer"):
            self.build([ITEMS[0], dict(ITEMS[1], reviewer="")] + ITEMS[2:])

    def test_bad_grade_is_refused_with_its_line(self):
        with self.assertRaisesRegex(ValueError, "line 4: nature_5SS07_03 '3'"):
            self.build(ITEMS[:2] + [dict(ITEMS[2], nature_5SS07_03="3")] + ITEMS[3:])

    def test_bad_review_value_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 2: review 'maybe'"):
            self.build([dict(ITEMS[0], review="maybe")] + ITEMS[1:])

    def test_duplicate_item_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 6: item heredity-ch is there twice"):
            self.build(ITEMS + [ITEMS[0]])

    def test_answerable_question_without_any_relevant_item_is_refused(self):
        no_nepal = [ITEMS[0], ITEMS[1], dict(ITEMS[2], nature_5SS07_03="0"), ITEMS[3]]
        with self.assertRaisesRegex(ValueError, "S01 en .*5SS07.03.* no item graded 1 or 2"):
            self.build(no_nepal)

    def test_question_with_a_chapter_that_has_no_topic_column_is_refused(self):
        write_csv(self.golden, ["id", "type", "lang", "query", "expect_ch"],
                  GOLDEN + [{"id": "X01", "type": "keyword", "lang": "en", "query": "waves", "expect_ch": "10S10"}])
        with self.assertRaisesRegex(ValueError, "X01 en expects 10S10"):
            self.build(ITEMS)

    def test_other_language_item_is_capped_at_related_and_same_language_keeps_its_grade(self):
        rows = self.build([item("heredity-ch", "2", "0"), item("en-video", "2", "0", langs="en"),
                           item("np-video", "2", "0", langs="np"), item("nepal-ch", "0", "2", langs="np")])
        grades = {(r["id"], r["lang"], r["item_id"]): r["grade"] for r in rows if "item_id" in r}
        self.assertEqual(grades[("K01", "en", "en-video")], 2)
        self.assertEqual(grades[("K01", "ne", "en-video")], 1)  # golden "ne" is chunk language "np"
        self.assertEqual(grades[("K01", "ne", "np-video")], 2)
        self.assertEqual(grades[("K01", "en", "np-video")], 1)
        self.assertEqual(grades[("K01", "ne", "heredity-ch")], 2)  # bilingual item: no cap
        self.assertEqual(grades[("S01", "en", "nepal-ch")], 1)

    def test_unknown_item_language_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 2: langs 'fr'"):
            self.build([dict(ITEMS[0], langs="fr")] + ITEMS[1:])

    def test_missing_column_is_refused(self):
        write_csv(self.items, FIELDS[:-1], [{k: v for k, v in row.items() if k != "review_note"} for row in ITEMS])
        with self.assertRaisesRegex(ValueError, "missing columns review_note"):
            bil.read_item_topics(self.items, allow_draft=False)

    def test_cli_exit_code_2_on_bad_input_and_no_file_written(self):
        write_csv(self.items, FIELDS, [dict(ITEMS[0], review="")] + ITEMS[1:])
        with contextlib.redirect_stderr(io.StringIO()):
            code = bil.main([self.golden, self.items, "--out", self.out])
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(self.out))

    def test_cli_refuses_to_overwrite_an_existing_labels_file(self):
        write_csv(self.items, FIELDS, ITEMS)
        with open(self.out, "w", encoding="utf-8") as file:
            file.write("frozen\n")
        with contextlib.redirect_stderr(io.StringIO()):
            code = bil.main([self.golden, self.items, "--out", self.out])
        self.assertEqual(code, 2)
        with open(self.out, encoding="utf-8") as file:
            self.assertEqual(file.read(), "frozen\n")


if __name__ == "__main__":
    unittest.main()
