"""Unit tests for appai/common/near_duplicates.py: two-signal near-duplicate groups (Phase 2 Req 1, problem 4).

A pair is a near-duplicate only when both signals pass: 5-word-shingle Jaccard and containment (how much of the
smaller document is inside the larger one). Groups never cross languages. Run: python -m unittest discover -s tests -t .
"""

import unittest

from appai.common.near_duplicates import CONTAINMENT_MIN, JACCARD_MIN, duplicate_groups, shingles, similarity

BASE = ("an isotope of an element has the same number of protons but a different number of neutrons in its "
        "nucleus and so a different mass number while its chemical behaviour stays almost the same").split()


class ShingleTest(unittest.TestCase):
    def test_shingles_are_five_word_windows_ignoring_case_and_punctuation(self):
        self.assertEqual(shingles("A b, c. D e F"), {("a", "b", "c", "d", "e"), ("b", "c", "d", "e", "f")})

    def test_short_text_has_no_shingles(self):
        self.assertEqual(shingles("too short text"), set())

    def test_similarity_reports_both_signals(self):
        a, b = shingles(" ".join(BASE)), shingles(" ".join(BASE[:20]))
        result = similarity(a, b)
        self.assertEqual(result["containment"], 1.0)  # the shorter text is fully inside the longer
        self.assertLess(result["jaccard"], JACCARD_MIN)


class GroupTest(unittest.TestCase):
    def test_identical_items_in_one_language_form_a_group_named_after_the_language_and_smallest_id(self):
        groups, pairs = duplicate_groups([("b2", "en", " ".join(BASE)), ("a1", "en", " ".join(BASE)),
                                          ("c3", "en", "a completely different guide about gravity and orbits " * 3)])
        self.assertEqual(groups, {"a1": "dup:en:a1", "b2": "dup:en:a1"})  # the language keeps groups apart
        self.assertEqual([(p["a"], p["b"]) for p in pairs], [("a1", "b2")])
        self.assertEqual((pairs[0]["jaccard"], pairs[0]["containment"]), (1.0, 1.0))

    def test_the_same_text_in_two_languages_is_not_a_duplicate(self):
        groups, _ = duplicate_groups([("a1", "en", " ".join(BASE)), ("b2", "np", " ".join(BASE))])
        self.assertEqual(groups, {})

    def test_high_containment_alone_is_not_enough(self):
        groups, _ = duplicate_groups([("a1", "en", " ".join(BASE)), ("b2", "en", " ".join(BASE[:16]))])
        self.assertEqual(groups, {})

    def test_groups_are_transitive(self):
        groups, _ = duplicate_groups([(key, "en", " ".join(BASE)) for key in ("c", "a", "b")])
        self.assertEqual(set(groups.values()), {"dup:en:a"})

    def test_empty_or_short_items_are_never_grouped(self):
        groups, _ = duplicate_groups([("a1", "en", ""), ("b2", "en", ""), ("c3", "en", "one two")])
        self.assertEqual(groups, {})

    def test_thresholds_are_the_documented_ones(self):
        self.assertEqual((JACCARD_MIN, CONTAINMENT_MIN), (0.75, 0.80))


if __name__ == "__main__":
    unittest.main()
