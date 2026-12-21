"""Unit tests for appai/common/trust_checks.py.

What: checks the seeded typo rule, the dev/test split, the no-answer rates and cutoff choice, the Wilson interval,
the robustness summary, top-10 comparison, exact search and vector agreement against values worked out by hand.
Why: these functions decide pass or fail for the six-checks experiment (docs/experiments/2026-12-09-six-checks-
corpus-v2.md); a wrong rule there gives a confident wrong verdict.
How: python -m unittest tests.common.test_trust_checks
Inputs: small lists and arrays written here. Side effects: none.
"""

import unittest

import numpy as np

from appai.common import trust_checks as tc


class TypoTest(unittest.TestCase):
    def test_english_swaps_two_adjacent_interior_letters_of_the_longest_word(self):
        typo = tc.make_typo("What is heredity?", "en", "T01")
        self.assertNotEqual(typo, "What is heredity?")
        self.assertEqual(len(typo), len("What is heredity?"))
        changed = [i for i, (a, b) in enumerate(zip(typo, "What is heredity?")) if a != b]
        self.assertEqual(len(changed), 2)
        self.assertEqual(changed[1] - changed[0], 1)
        start = "What is ".__len__()
        self.assertTrue(all(start < i < start + len("heredity") - 1 for i in changed), changed)
        self.assertEqual(sorted(typo[changed[0]:changed[1] + 1]), sorted("What is heredity?"[changed[0]:changed[1] + 1]))

    def test_same_seed_same_typo_and_seed_changes_it(self):
        self.assertEqual(tc.make_typo("Mendel's experiment", "en", "K08"),
                         tc.make_typo("Mendel's experiment", "en", "K08"))
        outputs = {tc.make_typo("Describe Mendel's experiment on pea plants.", "en", seed) for seed in
                   ("a", "b", "c", "d", "e", "f")}
        self.assertGreater(len(outputs), 1)

    def test_english_short_word_still_gets_a_swap(self):
        self.assertEqual(tc.make_typo("DNA", "en", "K05"), "DAN")

    def test_english_swap_never_makes_the_same_text(self):
        # "Seed" has "ee": a swap of equal letters changes nothing, so another position must be used.
        for seed in ("1", "2", "3", "4", "5"):
            self.assertNotEqual(tc.make_typo("Seed", "en", seed), "Seed")

    def test_nepali_swaps_a_short_and_long_vowel_sign(self):
        typo = tc.make_typo("जिन भनेको के हो?", "ne", "T03")
        self.assertEqual(typo, "जीन भनेको के हो?")

    def test_nepali_without_short_or_long_pair_drops_a_vowel_sign(self):
        typo = tc.make_typo("तराई प्रदेश", "ne", "GK04")
        self.assertEqual(len(typo), len("तराई प्रदेश") - 1)
        self.assertIn(typo, {"तरई प्रदेश", "तराई प्रदश"})

    def test_text_with_nothing_to_change_is_refused(self):
        with self.assertRaises(ValueError):
            tc.make_typo("a b", "en", "x")
        with self.assertRaises(ValueError):
            tc.make_typo("कर", "ne", "x")
        with self.assertRaises(ValueError):
            tc.make_typo("hello", "fr", "x")


class SplitTest(unittest.TestCase):
    def test_half_of_each_stratum_and_fixed_by_seed(self):
        ids = {f"K{n:02}": "keyword|10S04" for n in range(1, 11)} | {f"N{n:02}": "offtopic|" for n in range(1, 21)}
        split = tc.split_dev_test(ids, seed=0)
        self.assertEqual(sum(split[i] == tc.DEV for i in ids if i.startswith("K")), 5)
        self.assertEqual(sum(split[i] == tc.DEV for i in ids if i.startswith("N")), 10)
        self.assertEqual(split, tc.split_dev_test(dict(reversed(list(ids.items()))), seed=0))
        self.assertNotEqual(split, tc.split_dev_test(ids, seed=1))

    def test_odd_stratum_puts_the_extra_id_in_test(self):
        split = tc.split_dev_test({"a": "s", "b": "s", "c": "s"}, seed=0)
        self.assertEqual(sorted(split.values()), [tc.DEV, tc.TEST, tc.TEST])


class NoAnswerTest(unittest.TestCase):
    RELEVANT_BEST = [0.9, 0.8, 0.6, None]   # the last one is a ranking miss
    OFFTOPIC_BEST = [0.85, 0.7, 0.5, 0.4]

    def test_rates_at_a_cutoff(self):
        rates = tc.no_answer_rates(self.RELEVANT_BEST, self.OFFTOPIC_BEST, 0.75)
        self.assertEqual((rates.shows, rates.off_topic), (1, 4))
        self.assertEqual((rates.silenced, rates.answerable_with_relevant, rates.ranking_misses), (1, 3, 1))
        self.assertAlmostEqual(rates.false_show, 0.25)
        self.assertAlmostEqual(rates.false_silence, 1 / 3)

    def test_score_equal_to_cutoff_is_shown(self):
        rates = tc.no_answer_rates([0.8], [0.8], 0.8)
        self.assertEqual((rates.shows, rates.silenced), (1, 0))

    def test_cutoff_minimises_the_sum_and_takes_the_middle_of_ties(self):
        # Sum is 0 for any t in (0.70, 0.80]: false show 0 needs t > 0.70, false silence 0 needs t <= 0.80.
        cutoff = tc.choose_cutoff([0.8, 0.9], [0.7, 0.6])
        self.assertAlmostEqual(cutoff, 0.75, places=3)

    def test_cutoff_needs_both_kinds(self):
        with self.assertRaises(ValueError):
            tc.choose_cutoff([None, None], [0.5])
        with self.assertRaises(ValueError):
            tc.choose_cutoff([0.5], [])

    def test_wilson_interval(self):
        low, high = tc.wilson(0, 10)
        self.assertAlmostEqual(low, 0.0, places=9)
        self.assertAlmostEqual(high, 0.2775, places=3)
        low, high = tc.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        with self.assertRaises(ValueError):
            tc.wilson(1, 0)


class RobustnessTest(unittest.TestCase):
    def test_mean_drop_and_all_variants_hit(self):
        groups = {
            "g1": {tc.ORIGINAL: (1.0, True), "typo": (0.5, True), "casual": (1.0, True)},
            "g2": {tc.ORIGINAL: (0.5, True), "typo": (0.5, False), "casual": (0.0, False)},
            "g3": {tc.ORIGINAL: (0.0, False), "typo": (0.2, True)},  # casual dropped in review
        }
        summary = tc.robustness(groups, ("typo", "casual"))
        self.assertEqual(summary["typo"]["n"], 3)
        self.assertAlmostEqual(summary["typo"]["mean_drop"], (0.5 + 0.0 - 0.2) / 3)
        self.assertEqual(summary["casual"]["n"], 2)
        self.assertAlmostEqual(summary["casual"]["mean_drop"], (0.0 + 0.5) / 2)
        self.assertEqual(summary[tc.ALL_HIT]["groups"], 2)  # g3 lacks a variant
        self.assertEqual(summary[tc.ALL_HIT]["all_hit"], 1)
        self.assertEqual(summary[tc.ALL_HIT]["incomplete"], 1)
        self.assertEqual(summary[tc.WORST], "casual")

    def test_no_groups_is_refused(self):
        with self.assertRaises(ValueError):
            tc.robustness({}, ("typo",))


class CompareTest(unittest.TestCase):
    def test_identical_set_and_tie_only_differences(self):
        a = {"q1": [("x", 0.9), ("y", 0.8)], "q2": [("x", 0.9), ("y", 0.9)], "q3": [("x", 0.9), ("y", 0.8)],
             "q4": [("x", 0.9), ("y", 0.8)]}
        b = {"q1": [("x", 0.9), ("y", 0.8)],
             "q2": [("y", 0.9), ("x", 0.9)],          # order differs between equal scores only: a tie
             "q3": [("y", 0.85), ("x", 0.8)],         # order differs, same set, real difference
             "q4": [("x", 0.9), ("z", 0.8)]}          # set differs
        result = tc.compare_rankings(a, b, k=10)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["identical"], 1)
        self.assertEqual(result["identical_set"], 3)
        self.assertEqual(result["tie_only"], 1)
        self.assertEqual(sorted(result["different"]), ["q2", "q3", "q4"])

    def test_only_top_k_is_compared(self):
        a = {"q": [("x", 1.0), ("y", 0.5)]}
        b = {"q": [("x", 1.0), ("z", 0.5)]}
        self.assertEqual(tc.compare_rankings(a, b, k=1)["identical"], 1)

    def test_different_questions_are_refused(self):
        with self.assertRaises(ValueError):
            tc.compare_rankings({"q1": []}, {"q2": []})


class ExactSearchTest(unittest.TestCase):
    def test_items_scored_by_their_best_chunk(self):
        vectors = np.array([[1, 0], [0.6, 0.8], [0, 1], [0.8, 0.6]], dtype=np.float32)
        items = ["a", "b", "c", "a"]
        ranking = tc.exact_item_ranking(np.array([1, 0], dtype=np.float32), vectors, items, k=2)
        self.assertEqual([item for item, _ in ranking], ["a", "b"])
        self.assertAlmostEqual(ranking[0][1], 1.0, places=6)
        self.assertAlmostEqual(ranking[1][1], 0.6, places=6)

    def test_vectors_are_normalised_before_scoring(self):
        vectors = np.array([[10, 0], [0, 0.5]], dtype=np.float32)
        ranking = tc.exact_item_ranking(np.array([0, 3], dtype=np.float32), vectors, ["a", "b"], k=2)
        self.assertEqual(ranking[0][0], "b")
        self.assertAlmostEqual(ranking[0][1], 1.0, places=6)

    def test_mismatched_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            tc.exact_item_ranking(np.ones(2), np.ones((2, 2)), ["a"], k=1)
        with self.assertRaises(ValueError):
            tc.exact_item_ranking(np.ones(3), np.ones((2, 2)), ["a", "b"], k=1)


class VectorAgreementTest(unittest.TestCase):
    def test_identical_and_rotated_vectors(self):
        a = np.array([[1, 0], [0, 1]], dtype=np.float32)
        b = np.array([[1, 0], [0.6, 0.8]], dtype=np.float32)
        result = tc.vector_agreement(a, b)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["bit_identical"], 1)
        self.assertAlmostEqual(result["min_cos"], 0.8, places=6)
        self.assertAlmostEqual(result["max_abs_diff"], 0.6, places=6)

    def test_shape_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            tc.vector_agreement(np.ones((2, 2)), np.ones((3, 2)))


if __name__ == "__main__":
    unittest.main()
