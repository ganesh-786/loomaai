"""Unit tests for appai/common/search_cards.py: what one search result card shows, and the order of the cards.

What: checks the passage quoted on a card (whitespace collapsed, cut at a word, Markdown shown literally), the grade
label (one grade, a range, or "Grade not set" when Looma has none), the single ranked list across videos and PDFs
(best score first, limited to the "Max results" box), the coverage line ("Searching 21 textbook chapters and
PDFs and 13 videos.") and the card built from one result.
Why: the Search page is shown to Skip as the English semantic search demo (feat/p5-15-search-demo-ux). A card must
show why it matched (the passage) and must never guess a grade it doesn't have; the list must be one ranking, not
two columns that each start at their own best.
How: python -m unittest tests.common.test_search_cards
Inputs: ItemResult objects built in memory.
Side effects: none. No Qdrant, no network.
"""

import unittest

from appai.common.chunk_sources import PDF, VIDEO
from appai.common.retrieval import ChunkResult, ItemResult
from appai.common.search_cards import (GRADE_UNKNOWN, PASSAGE_CHARS, coverage, grade_label, make_card, passage,
                                       rank_together)

CONTENT = "https://looma.website/content"


def item(item_id: str, score: float, kind: str = PDF, text: str = "text", **metadata) -> ItemResult:
    """One result with one chunk; metadata adds to or replaces the chunk's stored fields."""
    chunk = {"source_type": kind, "file": "textbooks/Class10/science/en/Science_10_ch04.pdf", "title": item_id,
             **metadata}
    if kind == VIDEO:
        chunk.update(fn="x.mp4", fp="../content/Khan/science/biology/videos/", src="khan")
    return ItemResult(item_id, item_id, score, [ChunkResult(score, text, chunk)])


class PassageTest(unittest.TestCase):
    def test_short_text_is_kept_whole_with_whitespace_collapsed(self):
        self.assertEqual(passage("  A magnet has\ntwo poles,\n\n north   and south. "),
                         "A magnet has two poles, north and south.")

    def test_long_text_is_cut_at_a_word_and_marked(self):
        text = " ".join(["magnetism"] * 60)
        quoted = passage(text)
        self.assertLessEqual(len(quoted), PASSAGE_CHARS)
        self.assertTrue(quoted.endswith("…"), quoted)
        self.assertTrue(quoted[:-1].endswith("magnetism"), "cut inside a word")

    def test_one_word_longer_than_the_limit_is_cut_hard(self):
        quoted = passage("x" * (PASSAGE_CHARS * 2))
        self.assertEqual(len(quoted), PASSAGE_CHARS)
        self.assertTrue(quoted.endswith("…"))

    def test_text_of_exactly_the_limit_is_not_marked(self):
        text = "y" * PASSAGE_CHARS
        self.assertEqual(passage(text), text)

    def test_empty_or_missing_text_gives_an_empty_passage(self):
        for text in ("", "   \n\t ", None):
            with self.subTest(text=text):
                self.assertEqual(passage(text), "")


class GradeLabelTest(unittest.TestCase):
    def test_one_grade(self):
        self.assertEqual(grade_label({"grade_lo": 10, "grade_hi": 10}), "Grade 10")

    def test_a_range_of_grades(self):
        self.assertEqual(grade_label({"grade_lo": 9, "grade_hi": 11}), "Grades 9–11")

    def test_no_grade_is_labelled_not_guessed(self):
        # 9 of the 13 videos on the eval index have no grade (checked 2026-12-03).
        for chunk in ({}, {"grade_lo": None, "grade_hi": None}):
            with self.subTest(chunk=chunk):
                self.assertEqual(grade_label(chunk), GRADE_UNKNOWN)

    def test_only_one_end_known_shows_that_grade(self):
        self.assertEqual(grade_label({"grade_lo": 8, "grade_hi": None}), "Grade 8")
        self.assertEqual(grade_label({"grade_lo": None, "grade_hi": 7}), "Grade 7")


class RankTogetherTest(unittest.TestCase):
    def test_videos_and_pdfs_form_one_list_best_first(self):
        results = {VIDEO: [item("v1", 0.90, VIDEO)], PDF: [item("p1", 0.95), item("p2", 0.50)]}
        ranked = rank_together(results, limit=10)
        self.assertEqual([(kind, result.item_id) for kind, result in ranked],
                         [(PDF, "p1"), (VIDEO, "v1"), (PDF, "p2")])

    def test_the_limit_applies_to_the_whole_list(self):
        results = {VIDEO: [item("v1", 0.9, VIDEO), item("v2", 0.8, VIDEO)], PDF: [item("p1", 0.85)]}
        self.assertEqual([result.item_id for _, result in rank_together(results, limit=2)], ["v1", "p1"])

    def test_a_kind_not_indexed_adds_nothing(self):
        results = {VIDEO: None, PDF: [item("p1", 0.4)]}
        self.assertEqual([result.item_id for _, result in rank_together(results, limit=5)], ["p1"])

    def test_nothing_found_gives_an_empty_list(self):
        self.assertEqual(rank_together({VIDEO: [], PDF: None}, limit=5), [])

    def test_equal_scores_keep_the_order_of_the_kinds_given(self):
        results = {VIDEO: [item("v1", 0.7, VIDEO)], PDF: [item("p1", 0.7)]}
        self.assertEqual([result.item_id for _, result in rank_together(results, limit=5)], ["v1", "p1"])

    def test_a_limit_below_one_is_refused(self):
        with self.assertRaises(ValueError):
            rank_together({PDF: [item("p1", 0.5)]}, limit=0)


class CoverageTest(unittest.TestCase):
    def test_both_kinds_counted(self):
        self.assertEqual(coverage({PDF: 21, VIDEO: 13}), "Searching 21 textbook chapters and PDFs and 13 videos.")

    def test_singular_counts(self):
        self.assertEqual(coverage({PDF: 1, VIDEO: 1}), "Searching 1 textbook chapter or PDF and 1 video.")

    def test_a_kind_not_indexed_is_said_plainly(self):
        self.assertEqual(coverage({VIDEO: None, PDF: 21}),
                         "Searching 21 textbook chapters and PDFs. Videos are not indexed yet.")

    def test_one_kind_only(self):
        self.assertEqual(coverage({PDF: 21}), "Searching 21 textbook chapters and PDFs.")

    def test_nothing_indexed(self):
        for counts in ({PDF: None, VIDEO: None}, {PDF: 0, VIDEO: 0}, {}):
            with self.subTest(counts=counts):
                self.assertEqual(coverage(counts), "Nothing is indexed yet.")


class MakeCardTest(unittest.TestCase):
    def test_a_pdf_card_carries_passage_grade_score_and_page(self):
        result = item("Electricity and Magnetism", 0.87, text="A magnet\nattracts iron.", grade_lo=10, grade_hi=10,
                      printed_pages=[95], pdf_pages=[314], ch_id=["10S11"],
                      subject={"key1": "Science", "key2": "Physics"})
        card = make_card(result, CONTENT)
        self.assertEqual(card.passage, "A magnet attracts iron.")
        self.assertEqual(card.grade, "Grade 10")
        self.assertEqual(card.score, 0.87)
        self.assertEqual(card.details, ["Page 95"])
        self.assertEqual(card.chapter, "Chapter 10S11")
        self.assertEqual(card.subject, "Science › Physics")
        self.assertIsNotNone(card.url)

    def test_a_video_without_grade_says_so(self):
        card = make_card(item("DNA", 0.6, VIDEO, text="Deoxyribonucleic acid"), CONTENT)
        self.assertEqual(card.grade, GRADE_UNKNOWN)
        self.assertEqual(card.details, ["khan"])
        self.assertEqual(card.passage, "Deoxyribonucleic acid")


if __name__ == "__main__":
    unittest.main()
