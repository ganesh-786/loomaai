"""Tests for appai/common/chapter_match.py: which items may be suggested, how they are ranked, and their page.

Small hand-made vectors stand in for the model, so the expected order can be worked out on paper. Offline.
Run: python -m unittest tests.common.test_chapter_match
"""

import unittest

import numpy as np

from appai.common.chapter_match import (best_page, chapter_similarity, clean_pool, content_path, grade_check, hub,
                                        hub_corrected, is_exercise, page_in_topic, pick, pick_by_topic, read_item,
                                        shortlist, teaching_chunks, title_family, topic_chunks, topic_scores)


def doc(item_id: str = "a1", **fields) -> dict:
    """A usable video entry; fields override it, and None removes a field."""
    base = {"_id": item_id, "ft": "video", "dn": "Mitosis", "fp": "../content/Khan/", "fn": f"{item_id}.mp4",
            "key1": "Science", "key2": "Biology", "cl_lo": 9, "cl_hi": 10, "src": "khan", "lang": "en"}
    return {key: value for key, value in {**base, **fields}.items() if value is not None}


def items(*documents: dict) -> list:
    return clean_pool(documents, "Science")[0]


class ReadItemTest(unittest.TestCase):
    def test_text_is_title_and_subject_path(self):
        item, reason = read_item(doc(key3="Cells"))
        self.assertIsNone(reason)
        self.assertEqual(item.text, "Mitosis. Science > Biology > Cells")

    def test_unusable_entries_say_why(self):
        cases = {"type": doc(ft="game"), "no title": doc(dn="  "), "sign-language word video": doc(src="KDDS"),
                 "no file in the content folder": doc(fn=None)}
        for reason, document in cases.items():
            with self.subTest(reason):
                self.assertEqual(read_item(document), (None, reason))

    def test_paths_stay_inside_the_content_folder(self):
        self.assertEqual(content_path("../content/TED/", "a.mp4", "video"), "TED/a.mp4")
        self.assertEqual(content_path(None, "a.pdf", "pdf"), "pdfs/a.pdf")
        for folder, name in (("../ePaath/", "a.html"), ("../content/../../etc/", "passwd"), ("../content/", "/etc/x")):
            with self.subTest(folder=folder, name=name):
                self.assertIsNone(content_path(folder, name, "html"))

    def test_thumbnail_is_the_entry_s_own_or_looma_s_naming_rule(self):
        self.assertEqual(read_item(doc())[0].thumb, "Khan/a1_thumb.jpg")
        self.assertEqual(read_item(doc(thumb="../content/W4S/t.jpg"))[0].thumb, "W4S/t.jpg")
        self.assertEqual(read_item(doc(thumb="../content/../secret.jpg"))[0].thumb, "Khan/a1_thumb.jpg")

    def test_grade_reads_the_bom_twin_and_ignores_zero(self):
        self.assertEqual(read_item(doc(cl_lo=None, **{"\ufeffcl_lo": 9}))[0].grade_lo, 9)
        self.assertIsNone(read_item(doc(cl_lo=0, cl_hi=0))[0].grade_lo)


class CleanPoolTest(unittest.TestCase):
    def test_a_file_listed_twice_is_one_item_with_all_links(self):
        pool, dropped = clean_pool([doc("a1", fn="x.mp4", ch_id=["10S04"]),
                                    doc("a2", fn="x.mp4", ch_id="8S03", nch_id=["10S05"])], "Science")
        self.assertEqual([item.linked for item in pool], [frozenset({"10S04", "8S03", "10S05"})])
        self.assertEqual(dropped["repeat of a file"], 1)

    def test_other_subjects_are_left_out_and_unknown_subject_kept(self):
        pool, dropped = clean_pool([doc("a1"), doc("a2", key1="Mathematics"), doc("a3", key1=None, key2=None)],
                                   "Science")
        self.assertEqual([item.item_id for item in pool], ["a1", "a3"])
        self.assertEqual(dropped["other subject"], 1)


class ScoreTest(unittest.TestCase):
    def test_one_passing_mention_loses_to_a_topic_the_chapter_keeps_returning_to(self):
        chapter = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=np.float32)
        x = chapter_similarity([chapter], np.eye(2, dtype=np.float32))
        self.assertLess(x[0, 0], x[0, 1])

    def test_an_item_close_to_every_chapter_drops_below_a_specific_one(self):
        x = np.array([[.80, .78], [.80, .20], [.80, .20]])     # item 0 fits everything, item 1 only chapter 0
        self.assertGreater(x[0, 0], x[0, 1])
        corrected = hub_corrected(x)
        self.assertLess(corrected[0, 0], corrected[0, 1])

    def test_a_chapter_without_text_is_an_error_not_a_zero(self):
        with self.assertRaises(ValueError):
            chapter_similarity([np.zeros((0, 2))], np.eye(2))

    def test_shortlist_joins_the_best_of_each_view(self):
        self.assertEqual(shortlist([np.array([[3, 2, 1]]), np.array([[1, 2, 3]])], 1), [[0, 2]])

    def test_pick_takes_one_per_title_family_best_first(self):
        pool = items(doc("a1", dn="pH Scale"), doc("a2", dn="pH Scale: Basics"), doc("a3", dn="Acids"))
        self.assertEqual(pick([0, 1, 2], np.array([.5, .9, .7]), pool, 2), [1, 2])

    def test_a_title_made_only_of_variant_words_keeps_a_family_of_its_own(self):
        self.assertNotEqual(title_family("Lab"), title_family("Guide"))


class PageTest(unittest.TestCase):
    CHUNKS = [{"text": "Cells divide in two ways.", "pdf_pages": [79, 80]},
              {"text": "Meiosis makes gametes.", "pdf_pages": [81]},
              {"text": "Exercise\n1. Choose the correct option\na. What is meiosis?", "pdf_pages": [92]}]

    def test_page_is_counted_inside_the_chapter(self):
        vectors = np.eye(3)
        self.assertEqual(best_page(self.CHUNKS, vectors, np.array([.2, .9, .1]), 77, 38), (5, .9))

    def test_exercise_pages_are_skipped_even_when_they_match_best(self):
        self.assertEqual(best_page(self.CHUNKS, np.eye(3), np.array([.2, .8, .9]), 77, 38)[0], 5)

    def test_a_chapter_of_only_exercises_still_gets_a_page(self):
        self.assertEqual(best_page(self.CHUNKS[2:], np.eye(1), np.array([.9]), 77, 38)[0], 16)

    def test_an_exercise_runs_on_until_a_lesson_starts(self):
        texts = ["Heat flows.", "Exercise\n1. Choose the correct option", "3. A kettle warms 2 kg of water by 40 degrees.",
                 "4.8 Genetics\nLiving things have offspring.", "Genes are made of DNA."]
        self.assertEqual(teaching_chunks([{"text": text} for text in texts]), [0, 3, 4])

    def test_questions_inside_a_lesson_leave_out_only_themselves(self):
        texts = ["Plants.", "a. Why?\nb. How?\nc. When?\nd. Where?", "Algae live in water."]
        self.assertEqual(teaching_chunks([{"text": text} for text in texts]), [0, 2])

    def test_exercise_text_is_told_from_questions_that_open_a_lesson(self):
        self.assertTrue(is_exercise("a. Why?\nb. How?\nc. When?\nd. Where?"))
        self.assertFalse(is_exercise("Look at the pictures and discuss.\ni. Do these plants bear flowers?"))


class TopicTest(unittest.TestCase):
    CHUNKS = PageTest.CHUNKS

    def test_a_topic_owns_every_chunk_that_touches_its_pages_but_no_exercise(self):
        self.assertEqual(topic_chunks(self.CHUNKS, {80, 81}), [0, 1])       # chunk 0 also belongs to the topic before
        self.assertEqual(topic_chunks(self.CHUNKS, {81, 92}), [1])
        self.assertEqual(topic_chunks(self.CHUNKS, {92}), [2])              # better than a topic without any text
        self.assertEqual(topic_chunks(self.CHUNKS, {85}), [])

    def test_the_page_is_inside_the_topic(self):
        item = np.array([.9, .2, .1])
        self.assertEqual(page_in_topic(self.CHUNKS, np.eye(3), item, [0, 1], {80, 81}), (80, .9))

    def test_hub_is_what_the_correction_takes_away(self):
        x = np.array([[.8, .2], [.6, .4]])
        np.testing.assert_allclose(hub(x), [.7, .3])
        np.testing.assert_allclose(hub_corrected(x), 2 * x - hub(x))

    def test_the_three_ways_to_score_a_topic(self):
        own, named = np.array([[.6, .5], [.4, .7]]), np.array([[.9, .1], [.2, .8]])
        closest, whole, h = np.array([[.7, .3], [.5, .9]]), np.array([.55, .65]), np.array([.5, .5])
        x = own, named, closest, whole, h
        np.testing.assert_allclose(topic_scores("topic", *x), 2 * own - h)
        np.testing.assert_allclose(topic_scores("name", *x), own + named - h)
        inf = np.inf        # "chapter": the chapter's own score, and only in the topic with the closest text
        np.testing.assert_allclose(topic_scores("chapter", *x), [[.55, -inf], [-inf, .65]])

    def test_an_item_goes_to_its_best_topic_and_nowhere_else(self):
        pool = items(doc("a1", dn="Genes"), doc("a2", dn="Mules"))
        self.assertEqual(pick_by_topic(np.array([[.9, .5], [.8, .7]]), pool, 4, 0), [(0, 0), (1, 1)])

    def test_a_topic_holds_a_few_cards_above_the_cutoff_and_one_per_title_family(self):
        pool = items(doc("a1", dn="pH Scale"), doc("a2", dn="pH Scale: Basics"), doc("a3", dn="Acids"), doc("a4", dn="Bases"))
        scores = np.array([[.5, .9, .8, .7]])
        self.assertEqual(pick_by_topic(scores, pool, 2, 0), [(0, 1), (0, 2)])       # a1 is a variant of a2, a4 is third
        self.assertEqual(pick_by_topic(scores, pool, 4, .75), [(0, 1), (0, 2)])

    def test_a_weaker_variant_does_not_open_a_second_topic(self):
        pool = items(doc("a1", dn="pH Scale"), doc("a2", dn="pH Scale: Basics"))
        self.assertEqual(pick_by_topic(np.array([[.9, .1], [.1, .8]]), pool, 4, 0), [(0, 0)])


class GradeCheckTest(unittest.TestCase):
    def test_range_against_the_chapter_grade(self):
        cases = {(9, 10): "fits", (5, 8): "near", (11, 12): "near", (1, 3): "far", (None, None): "unknown"}
        for (lo, hi), expected in cases.items():
            with self.subTest(lo=lo, hi=hi):
                self.assertEqual(grade_check(lo, hi, 10), expected)


if __name__ == "__main__":
    unittest.main()
