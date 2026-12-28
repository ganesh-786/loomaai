"""Tests for appai/common/chunk_sources.py: gate G1 (routing input) and bad-input handling. Offline."""

import unittest

from appai.common.chunk_sources import PDF, VIDEO, load_sources
from tests.chunk_support import page_row, video_row, write_jsonl
from tests.support import temp_dir


class LoadSourcesTest(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)

    def load(self, *rows):
        return load_sources([write_jsonl(self.dir, "in.jsonl", rows)])

    def reasons(self, *rows):
        return sorted(r["reason"] for r in self.load(*rows)[1])

    def test_pdf_pages_group_into_one_item_sorted_by_page(self):
        items, rejected = self.load(page_row(79), page_row(77), page_row(78))
        self.assertEqual(rejected, [])
        self.assertEqual([(i.kind, [r["source"]["pdf_page"] for r in i.rows]) for i in items], [(PDF, [77, 78, 79])])

    def test_video_row_without_schema_is_video(self):
        items, rejected = self.load(video_row())
        self.assertEqual(([i.kind for i in items], rejected), ([VIDEO], []))

    def test_video_row_with_schema_is_video(self):
        items, _ = self.load(video_row(schema="looma.video_caption/1"))
        self.assertEqual([i.kind for i in items], [VIDEO])

    def test_mixed_file_keeps_kinds_apart(self):
        items, _ = self.load(page_row(), video_row())
        self.assertEqual(sorted(i.kind for i in items), [PDF, VIDEO])

    def test_unknown_schema_is_rejected_not_guessed(self):
        self.assertEqual(self.reasons(video_row(schema="other/9"), {"text": "x"}, ["list"]),
                         ["unknown_schema", "unknown_schema", "unknown_schema"])

    def test_row_that_looks_like_both_kinds_is_rejected(self):
        self.assertEqual(self.reasons(page_row(video_id="b" * 24, source_file="x")), ["ambiguous_kind"])

    def test_bad_json_and_bad_utf8_are_rejected_with_line_numbers(self):
        _, rejected = self.load("{not json", b"\xff\xfe", page_row())
        self.assertEqual([(r["line"], r["reason"]) for r in rejected], [(1, "bad_json"), (2, "bad_json")])

    def test_invalid_pdf_rows(self):
        bad_page = page_row(); bad_page["source"]["pdf_page"] = "77"
        bool_page = page_row(); bool_page["source"]["pdf_page"] = True
        no_text = page_row(text=None)
        no_source = page_row(); del no_source["source"]
        self.assertEqual(self.reasons(bad_page, bool_page, no_text, no_source), ["invalid_row"] * 4)

    def test_video_without_a_looma_match_is_rejected(self):
        self.assertEqual(self.reasons(video_row(video_id=None)), ["video_not_matched"])

    def test_video_without_text_is_rejected(self):
        self.assertEqual(self.reasons(video_row(text="  \n")), ["empty_text"])

    def test_duplicate_page_rejects_the_whole_item(self):
        items, rejected = self.load(page_row(77), page_row(77, text="Other text."), page_row(78))
        self.assertEqual((items, [r["reason"] for r in rejected]), ([], ["duplicate_page"]))

    def test_item_from_two_pdf_versions_is_rejected(self):
        other = page_row(78); other["source"]["file_sha256"] = "e" * 64
        items, rejected = self.load(page_row(77), other)
        self.assertEqual((items, [r["reason"] for r in rejected]), ([], ["mixed_sources"]))

    def test_duplicate_video_rejects_all_its_rows(self):
        items, rejected = self.load(video_row(), video_row(text="Other words."))
        self.assertEqual((items, [r["reason"] for r in rejected]), ([], ["duplicate_video"]))

    def test_one_bad_item_does_not_stop_the_others(self):
        items, _ = self.load(page_row(77), page_row(77), page_row(5, item_id="c" * 24))
        self.assertEqual([i.item_id for i in items], ["c" * 24])

    def test_languages_of_one_item_stay_apart(self):
        np = page_row(); np["looma"] = dict(np["looma"], lang="np")
        self.assertEqual(sorted(i.lang for i in self.load(page_row(), np)[0]), ["en", "np"])
