"""Tests for appai/common/transcripts.py: reading reviewed page transcripts in place of the text layer (issue #2).

Run: python -m unittest discover -s tests -t .   (offline)
"""

import os
import unittest

from appai.common.transcripts import load_transcript_runs
from tests.support import temp_dir, write_transcript_run

SHA_A = "a" * 64
SHA_B = "b" * 64
FILE_A = "textbooks/Class10/Science/Science_10_0016.pdf"


def header(run="D", review="unreviewed: no human has checked this", inputs=None, **method):
    method_block = {"transcriber": "Claude, model id test-model", "review_status": review}
    method_block.update(method)
    return {"run": run, "method": method_block,
            "inputs": inputs if inputs is not None else [{"file": FILE_A, "sha256": SHA_A}]}


def row(page=77, text="Heredity text", **extra):
    printed = str(page - 4) if isinstance(page, int) and not isinstance(page, bool) else None
    data = {"file": FILE_A, "page": page, "text": text, "printed_page": printed}
    data.update(extra)
    return data


class TranscriptGateTest(unittest.TestCase):
    def setUp(self):
        self.parent = temp_dir(self)

    def index(self, *runs):
        return load_transcript_runs([write_transcript_run(self.parent, h, rows) for h, rows in runs])

    def test_run_d_format_binds_rows_to_the_file_sha256(self):
        choice = self.index((header(), [row()])).choose(FILE_A, SHA_A, 77, allow_unreviewed=True)
        self.assertIsNone(choice.fallback_reason)
        self.assertEqual(choice.page.text, "Heredity text")
        self.assertEqual(choice.page.file_sha256, SHA_A)
        self.assertEqual(choice.page.printed_page, "73")
        self.assertEqual(choice.page.model, "Claude, model id test-model")
        self.assertEqual(choice.page.review_status, "unreviewed")

    def test_unreviewed_rows_need_the_flag(self):
        choice = self.index((header(), [row()])).choose(FILE_A, SHA_A, 77, allow_unreviewed=False)
        self.assertIsNone(choice.page)
        self.assertEqual(choice.fallback_reason, "transcript_unreviewed")

    def test_approved_rows_are_used_without_the_flag(self):
        choice = self.index((header(review="approved"), [row()])).choose(FILE_A, SHA_A, 77, allow_unreviewed=False)
        self.assertEqual(choice.page.review_status, "approved")

    def test_rejected_rows_are_never_used(self):
        choice = self.index((header(review="rejected"), [row()])).choose(FILE_A, SHA_A, 77, allow_unreviewed=True)
        self.assertIsNone(choice.page)
        self.assertEqual(choice.fallback_reason, "transcript_rejected")

    def test_row_review_status_overrides_the_run(self):
        index = self.index((header(), [row(77, review_status="approved"), row(78, review_status="rejected")]))
        self.assertEqual(index.choose(FILE_A, SHA_A, 77, allow_unreviewed=False).page.review_status, "approved")
        self.assertEqual(index.choose(FILE_A, SHA_A, 78, allow_unreviewed=True).fallback_reason,
                         "transcript_rejected")

    def test_changed_pdf_is_reported_as_stale(self):
        choice = self.index((header(), [row()])).choose(FILE_A, SHA_B, 77, allow_unreviewed=True)
        self.assertIsNone(choice.page)
        self.assertEqual(choice.fallback_reason, "transcript_stale_sha256")

    def test_page_without_a_row_is_no_transcript(self):
        choice = self.index((header(), [row()])).choose(FILE_A, SHA_A, 80, allow_unreviewed=True)
        self.assertEqual(choice.fallback_reason, "no_transcript")

    def test_malformed_rows_are_reported_with_line_numbers_and_skipped(self):
        bad_rows = ["{not json", {"file": FILE_A, "page": 78}, row(page="x"), row(page=0), row(page=True),
                    dict(row(81), file="other.pdf"), row(82, text="   "), row(83, review_status="maybe"), row(84)]
        index = self.index((header(), bad_rows))
        self.assertEqual([p["line"] for p in index.problems], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertTrue(all(p["reason"] == "transcript_malformed" for p in index.problems))
        self.assertIsNone(index.choose(FILE_A, SHA_A, 84, allow_unreviewed=True).fallback_reason)

    def test_invalid_header_ignores_the_whole_run(self):
        for bad in (header(inputs=[]), header(review="maybe"), {"run": "D"}, header(run="")):
            with self.subTest(header=bad):
                parent = temp_dir(self)
                index = load_transcript_runs([write_transcript_run(parent, bad, [row()])])
                self.assertEqual(index.problems[0]["reason"], "transcript_header_invalid")
                self.assertEqual(index.choose(FILE_A, SHA_A, 77, allow_unreviewed=True).fallback_reason,
                                 "no_transcript")

    def test_two_different_usable_rows_are_a_conflict(self):
        index = self.index((header(run="D1"), [row(text="one")]), (header(run="D2"), [row(text="two")]))
        choice = index.choose(FILE_A, SHA_A, 77, allow_unreviewed=True)
        self.assertIsNone(choice.page)
        self.assertEqual(choice.fallback_reason, "transcript_conflict")

    def test_identical_duplicate_rows_are_not_a_conflict(self):
        index = self.index((header(run="D1"), [row()]), (header(run="D2"), [row()]))
        self.assertIsNone(index.choose(FILE_A, SHA_A, 77, allow_unreviewed=True).fallback_reason)

    def test_an_approved_row_wins_over_an_unreviewed_one(self):
        index = self.index((header(run="D1"), [row(text="draft")]),
                           (header(run="D2", review="approved"), [row(text="checked")]))
        self.assertEqual(index.choose(FILE_A, SHA_A, 77, allow_unreviewed=True).page.text, "checked")

    def test_missing_run_folder_is_reported(self):
        index = load_transcript_runs([os.path.join(self.parent, "does-not-exist")])
        self.assertEqual(index.problems[0]["reason"], "transcript_header_invalid")

    def test_model_field_is_preferred_over_transcriber_text(self):
        index = self.index((header(model="claude-opus-5-5"), [row()]))
        self.assertEqual(index.choose(FILE_A, SHA_A, 77, allow_unreviewed=True).page.model, "claude-opus-5-5")


if __name__ == "__main__":
    unittest.main()
