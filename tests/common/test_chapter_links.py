"""Tests for appai/common/chapter_links.py: the suggestion file, the decisions and the approval rule.

The approval rule decides what a class sees, so each outcome has a test. Files go to temporary folders. Offline.
Run: python -m unittest tests.common.test_chapter_links
"""

import os
import unittest
from dataclasses import replace

from appai.common.chapter_links import (LinkError, Suggestion, approval, class_list, export_rows, make_decision,
                                        progress, read_decisions, read_suggestions, write_suggestions)
from appai.common.review_log import APPROVED, CONFLICT, REJECTED, WAITING, ReviewError, append_answer
from tests.support import temp_dir

BASE = Suggestion(
    run_id="run-1", ch_id="10S04", chapter_title="Heredity", chapter_title_np="वंशानुक्रम", grade=10,
    book_en="textbooks/Class10/Science/en.pdf", first_page_en=77, pages_en=38,
    book_np="textbooks/Class10/Science/np.pdf", first_page_np=77, pages_np=38, rank=1, item_id="a1", ft="video",
    src="khan", title="Mitosis", title_np="", lang="en", file="Khan/a1.mp4", thumb="Khan/a1_thumb.jpg", grade_lo=None,
    grade_hi=None, grade_check="unknown", page=3, page_score=.71, score=.62, linked_in_looma="no", status="proposed")


def answer(reviewer: str = "asha", verdict: str = "fits", at: str = "2026-12-26T10:00:00+00:00", **fields):
    """A stored decision about BASE; fields override what the review page would send."""
    data = {"ch_id": "10S04", "item_id": "a1", "reviewer": reviewer, "verdict": verdict, "page": 3, "grade_ok": "yes",
            **fields}
    return make_decision(data, {BASE.key: BASE}, at)


class SuggestionFileTest(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(temp_dir(self), "set.csv")

    def test_a_file_reads_back_as_written(self):
        rows = [BASE, replace(BASE, item_id="a2", grade_lo=6, grade_hi=8, title='Cells, "living"')]
        write_suggestions(self.path, rows)
        self.assertEqual(read_suggestions(self.path), rows)

    def test_an_existing_file_is_not_overwritten_by_accident(self):
        write_suggestions(self.path, [BASE])
        with self.assertRaises(FileExistsError):
            write_suggestions(self.path, [])
        self.assertEqual(len(read_suggestions(self.path)), 1)

    def test_bad_files_are_refused_with_the_line(self):
        cases = {"listed twice": [BASE, BASE], "outside the content folder": [replace(BASE, file="../../etc/passwd")],
                 "not in the chapter": [replace(BASE, page=39)]}
        for message, rows in cases.items():
            with self.subTest(message):
                write_suggestions(self.path, rows, replace=True)
                with self.assertRaisesRegex(LinkError, f"line .*{message}"):
                    read_suggestions(self.path)

    def test_other_columns_are_refused(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("a,b\n1,2\n")
        with self.assertRaisesRegex(LinkError, "columns"):
            read_suggestions(self.path)


class DecisionTest(unittest.TestCase):
    def test_a_wrong_answer_is_refused(self):
        bad = [{"reviewer": "../x"}, {"reviewer": ""}, {"verdict": "maybe"}, {"page": 39}, {"page": -1}, {"page": "3"},
               {"page": True}, {"grade_ok": None}, {"note": "x" * 501}, {"note": 5}, {"item_id": "other"}]
        for fields in bad:
            with self.subTest(fields), self.assertRaises(ReviewError):
                answer(**fields)

    def test_the_page_answer_says_whether_the_suggested_page_was_right(self):
        self.assertTrue(answer().page_right)
        self.assertFalse(answer(page=5).page_right)
        self.assertFalse(answer(page=0).page_right)

    def test_a_new_answer_replaces_the_old_one_and_both_stay_on_file(self):
        folder = os.path.join(temp_dir(self), "decisions")
        append_answer(folder, answer(verdict="no"))
        append_answer(folder, answer(verdict="fits", note="ठीक छ"))
        append_answer(folder, answer("bina", "partly"))
        stored = read_decisions(folder)[BASE.key]
        self.assertEqual({name: d.verdict for name, d in stored.items()}, {"asha": "fits", "bina": "partly"})
        with open(os.path.join(folder, "asha.jsonl"), encoding="utf-8") as handle:
            self.assertEqual(len(handle.readlines()), 2)

    def test_no_folder_means_no_decisions(self):
        self.assertEqual(read_decisions(os.path.join(temp_dir(self), "none")), {})

    def test_a_damaged_line_is_reported_not_skipped(self):
        folder = temp_dir(self)
        append_answer(folder, answer())
        with open(os.path.join(folder, "asha.jsonl"), "a", encoding="utf-8") as handle:
            handle.write('{"ch_id": "10S\n')
        with self.assertRaisesRegex(ReviewError, "asha.jsonl line 2"):
            read_decisions(folder)


class ApprovalTest(unittest.TestCase):
    def test_every_outcome(self):
        cases = [
            ([], WAITING),
            ([answer()], APPROVED),
            ([answer(grade_ok="unsure")], APPROVED),
            ([answer(grade_ok="no")], REJECTED),
            ([answer(verdict="partly")], REJECTED),
            ([answer(), answer("bina")], APPROVED),
            ([answer(), answer("bina", "no")], CONFLICT),
        ]
        for decisions, expected in cases:
            with self.subTest(expected=expected, n=len(decisions)):
                self.assertEqual(approval({d.reviewer: d for d in decisions}), expected)

    def test_a_class_sees_only_approved_resources(self):
        waiting, refused = replace(BASE, item_id="a2", rank=2), replace(BASE, item_id="a3", rank=3)
        decisions = {BASE.key: {"asha": answer(page=5)}, refused.key: {"asha": answer(verdict="no")}}
        rows = [refused, waiting, BASE]
        self.assertEqual([(s.item_id, page) for s, page in class_list(rows, decisions)], [("a1", 5)])
        self.assertEqual([s.item_id for s, _ in class_list(rows, decisions, preview=True)], ["a1", "a2"])

    def test_the_newest_page_answer_is_shown(self):
        early, late = answer(page=4, at="2026-12-26T10:00:00+00:00"), answer("bina", page=6, at="2026-12-27T10:00:00+00:00")
        self.assertEqual(class_list([BASE], {BASE.key: {"bina": late, "asha": early}})[0][1], 6)

    def test_progress_counts_pages_only_for_resources_that_fit(self):
        other = replace(BASE, item_id="a2")
        decisions = {BASE.key: {"asha": answer(), "bina": answer("bina", page=9)},
                     other.key: {"asha": answer(verdict="no")}}
        self.assertEqual(progress([BASE, other], decisions), {
            "total": 2, "reviewed": 2, "approved": 1, "rejected": 1, "conflict": 0, "page_answers": 2,
            "page_right": 1})

    def test_export_keeps_every_answer(self):
        rows = export_rows([BASE], {BASE.key: {"asha": answer(note="good start"), "bina": answer("bina", "no")}})
        self.assertEqual(rows[0]["state"], CONFLICT)
        self.assertEqual(rows[0]["answers"], "asha: fits, page 3, grade yes, good start; bina: no, page 3, grade yes")


if __name__ == "__main__":
    unittest.main()
