"""Tests for appai/common/page_metadata.py: Looma metadata and provenance on each page record (fork issue #4).

Run: python -m unittest discover -s tests -t .   (offline)
"""

import unittest

from appai.common.page_metadata import (SCHEMA, build_page_record, chapter_grade, item_grade, normalize_ch_ids,
                                        parse_grade, printed_page_offset, resolve_printed_page)
from appai.common.transcripts import TranscriptPage

GENE_GUIDE = {"_id": "5dd481b75c9304f25c311abd", "﻿cl_lo": 9, "cl_hi": 10, "cl_lo": 9, "key1": "Science",
              "key2": "Biology", "key3": "Cells", "key4": "DNA", "ft": "pdf", "dn": "Gene Expression Guide",
              "fp": "../content/PhET/", "fn": "gene_expression_essentials_guide.pdf", "lang": "en",
              "ch_id": ["10S04", "8S03"]}
NATURAL_SELECTION = {"_id": "6426ffa474f612aec9318a2a", "cl_lo": 0, "cl_hi": 0, "ft": "pdf",
                     "dn": "Natural Selection Guide", "lang": "en", "ch_id": ["9S04", "10S04", "11SS04.01"]}
CHAPTER = {"_id": "66cfa53deffa289e1ea97541", "ft": "chapter", "ID": "10S04", "dn": "Heredity",
           "ndn": "वंशानुक्रम", "key1": "Science", "key2": "Biology", "key3": "Other Biology",
           "key4": "Evolution", "lang": "en"}


class GradeTest(unittest.TestCase):
    def test_parse_grade_accepts_looma_types_within_grades_1_to_12(self):
        self.assertEqual([parse_grade(v) for v in (9, "10", 9.0, " 3 ")], [9, 10, 9, 3])

    def test_parse_grade_treats_zero_out_of_range_and_text_as_unset(self):
        self.assertEqual([parse_grade(v) for v in (0, 13, "", None, "ten", 9.5)], [None] * 6)

    def test_chapter_grade_comes_from_the_chapter_id(self):
        self.assertEqual([chapter_grade(c) for c in ("10S04", "11SS04.01", "5SS07.03", "1EN01")], [10, 11, 5, 1])

    def test_unparseable_chapter_id_has_no_grade(self):
        self.assertEqual([chapter_grade(c) for c in ("bad", None, "")], [None, None, None])

    def test_chapter_item_uses_its_id(self):
        grade = item_grade(CHAPTER)
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (10, 10, "chapter_id"))

    def test_pdf_with_valid_grades_uses_them_and_the_bom_key_agrees(self):
        grade = item_grade(GENE_GUIDE)
        self.assertEqual((grade["lo"], grade["hi"], grade["source"], grade["conflict"]), (9, 10, "activity_cl", False))
        self.assertEqual(grade["raw"], {"cl_lo": 9, "cl_hi": 10, "﻿cl_lo": 9})

    def test_zero_grades_fall_back_to_the_linked_chapters(self):
        grade = item_grade(NATURAL_SELECTION)
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (9, 11, "linked_chapters"))
        self.assertEqual(grade["raw"], {"cl_lo": 0, "cl_hi": 0})

    def test_conflicting_plain_and_bom_keys_are_not_trusted(self):
        grade = item_grade({"ft": "pdf", "cl_lo": 5, "﻿cl_lo": 7, "cl_hi": 8})
        self.assertEqual((grade["lo"], grade["source"], grade["conflict"]), (None, "none", True))

    def test_string_grades_are_read(self):
        grade = item_grade({"ft": "worksheet", "cl_lo": "3", "cl_hi": "5"})
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (3, 5, "activity_cl"))

    def test_low_above_high_is_not_trusted(self):
        grade = item_grade({"ft": "pdf", "cl_lo": 8, "cl_hi": 3, "ch_id": "6S01"})
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (6, 6, "linked_chapters"))

    def test_no_grade_anywhere_is_none(self):
        grade = item_grade({"ft": "pdf"})
        self.assertEqual((grade["lo"], grade["hi"], grade["source"], grade["raw"]), (None, None, "none", {}))


class ChapterIdsTest(unittest.TestCase):
    def test_chapter_item_lists_its_own_id(self):
        self.assertEqual(normalize_ch_ids(CHAPTER), ["10S04"])

    def test_pdf_ch_id_string_list_duplicates_and_missing(self):
        self.assertEqual(normalize_ch_ids({"ft": "pdf", "ch_id": "8S03"}), ["8S03"])
        self.assertEqual(normalize_ch_ids({"ft": "pdf", "ch_id": ["10S04", "8S03", "10S04", 5]}), ["10S04", "8S03"])
        self.assertEqual(normalize_ch_ids({"ft": "pdf"}), [])


def footer_lines(pages_and_numbers):
    return [{"page_index": index, "line": f"Science and Technology, Grade 10 {number}", "rule": "running_line"}
            for index, number in pages_and_numbers]


class PrintedPageTest(unittest.TestCase):
    PDF_PAGES = list(range(77, 115))

    def test_offset_with_enough_agreeing_votes_is_accepted(self):
        # Pilot probe: the footer number survives OCR on a few pages only; offset 4 got 4 votes.
        removed = footer_lines([(0, 73), (19, 92), (32, 105), (37, 110)])
        removed.append({"page_index": 5, "line": "2", "rule": "page_number"})
        vote = printed_page_offset(removed, self.PDF_PAGES)
        self.assertEqual((vote["offset"], vote["votes"]), (4, 4))

    def test_a_number_on_most_footer_lines_is_footer_text_not_a_page_number(self):
        # Pilot: "Grade 10" is on all 38 footers; its 10 voted pdf_page - 10 on every page and collided with
        # OCR digit fragments, so offset 4 (4 votes) lost to a 3-vote runner-up before this rule.
        removed = footer_lines([(27, 100), (29, 102), (31, 104), (32, 105)])  # offset 4, four votes
        removed += [{"page_index": 23, "line": "Science and Technology, Grade 10", "rule": "running_line"},
                    {"page_index": 20, "line": "Science and Technology, Grade 10 7", "rule": "running_line"},
                    {"page_index": 15, "line": "2 Science and Technology, Grade 10", "rule": "running_line"}]
        # Counting the "10" too, offset 90 gets 3 votes (pdf 100 - 10, 97 - 7, 92 - 2) and offset 4 is refused.
        vote = printed_page_offset(removed, self.PDF_PAGES)
        self.assertEqual((vote["offset"], vote["votes"]), (4, 4))
        self.assertEqual(vote["ignored_numbers"], [10])

    def test_truncated_page_numbers_do_not_vote(self):
        # Catalog run, chapter "Motion and Force": OCR kept only the last digits of printed 170, 174, 177, 184
        # ("0", "m4", "7", "14"), which all voted for offset 174 and gave 26 wrong printed pages.
        pdf_pages = list(range(171, 201))
        removed = [{"page_index": p - 171, "line": line, "rule": "running_line"} for p, line in (
            (174, "0 Science and Technology, Grade 10"), (178, "m4 Science and Technology, Grade 10"),
            (181, "Science and Technology, Grade 10 7"), (188, "14 Science and Technology, Grade 10"))]
        self.assertIsNone(printed_page_offset(removed, pdf_pages)["offset"])

    def test_too_few_votes_give_no_offset(self):
        self.assertIsNone(printed_page_offset(footer_lines([(0, 73), (19, 92)]), self.PDF_PAGES)["offset"])

    def test_a_close_runner_up_gives_no_offset(self):
        removed = footer_lines([(0, 73), (1, 74), (2, 75), (3, 77), (4, 78)])  # offset 4 x3, offset 3 x2
        self.assertIsNone(printed_page_offset(removed, self.PDF_PAGES)["offset"])

    def test_transcript_page_number_wins(self):
        self.assertEqual(resolve_printed_page(77, "73", {"offset": 9}), (73, "transcript"))

    def test_footer_offset_is_used_without_a_transcript_number(self):
        self.assertEqual(resolve_printed_page(109, None, {"offset": 4}), (105, "footer_offset"))
        self.assertEqual(resolve_printed_page(109, "iv", {"offset": 4}), (105, "footer_offset"))

    def test_no_number_and_no_offset_or_a_non_positive_result_is_none(self):
        self.assertEqual(resolve_printed_page(3, None, {"offset": None}), (None, "none"))
        self.assertEqual(resolve_printed_page(3, None, {"offset": 4}), (None, "none"))


class BuildPageRecordTest(unittest.TestCase):
    def record(self, transcript=None, **overrides):
        values = dict(run_id="pdfingest-test", item=CHAPTER, base={"collection": "activities",
                      "source_id": CHAPTER["_id"], "title": "Heredity"}, lang="en",
                      relative_path="textbooks/Class10/Science/Science_10_0016.pdf", file_sha256="f" * 64,
                      pdf_page=77, printed_page=(73, "transcript"), text="Heredity text",
                      fallback_reason=None if transcript else "transcript_unreviewed", transcript=transcript,
                      cleaning={"lines_removed": 1})
        values.update(overrides)
        return build_page_record(**values)

    def test_text_layer_record_carries_source_looma_fields_and_is_unchecked(self):
        record = self.record()
        self.assertEqual(record["schema"], SCHEMA)
        self.assertEqual(record["record_id"], "66cfa53deffa289e1ea97541:en:p77")
        self.assertEqual(record["source"], {"collection": "activities", "item_id": CHAPTER["_id"], "ft": "chapter",
                                            "file": "textbooks/Class10/Science/Science_10_0016.pdf",
                                            "file_sha256": "f" * 64, "pdf_page": 77, "printed_page": 73,
                                            "printed_page_source": "transcript"})
        self.assertEqual(record["looma"]["ch_id"], ["10S04"])
        self.assertEqual(record["looma"]["subject"], {"key1": "Science", "key2": "Biology",
                                                      "key3": "Other Biology", "key4": "Evolution"})
        self.assertEqual((record["looma"]["dn"], record["looma"]["ndn"]), ("Heredity", "वंशानुक्रम"))
        self.assertEqual(record["looma"]["grade"]["source"], "chapter_id")
        self.assertEqual((record["text_method"], record["review_status"], record["checked"]),
                         ("text_layer", "unchecked", False))
        self.assertIsNone(record["transcript"])
        self.assertEqual(record["quality"], {"chars": 13, "words": 2})

    def test_approved_transcript_record_is_checked_and_traceable(self):
        page = TranscriptPage(run="D", model="claude-opus-5-5", review_status="approved", file="f.pdf",
                              file_sha256="f" * 64, page=77, text="raw", printed_page="73", line_no=1)
        record = self.record(transcript=page)
        self.assertEqual((record["text_method"], record["review_status"], record["checked"]),
                         ("transcript", "approved", True))
        self.assertEqual(record["transcript"], {"run": "D", "model": "claude-opus-5-5", "review_status": "approved",
                                                "line": 1})

    def test_unreviewed_transcript_is_not_checked(self):
        page = TranscriptPage(run="D", model=None, review_status="unreviewed", file="f.pdf", file_sha256="f" * 64,
                              page=77, text="raw", printed_page=None, line_no=3)
        self.assertFalse(self.record(transcript=page)["checked"])

    def test_missing_language_is_recorded_as_unknown_in_the_id(self):
        self.assertEqual(self.record(lang=None)["record_id"], "66cfa53deffa289e1ea97541:unknown:p77")


if __name__ == "__main__":
    unittest.main()
