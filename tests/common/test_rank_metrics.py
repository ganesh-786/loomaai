"""Unit tests for appai/common/rank_metrics.py.

What: checks each ranking metric against hand-computed values, the paired statistics, Cohen's kappa and the refusals;
also Precision@k, F1@k and the bootstrap interval of a mean (definitions approved by the user on 2026-12-08).
Why: a wrong metric gives a confident wrong model choice; the values here are worked out by hand in the comments.
How: python -m unittest tests.common.test_rank_metrics
Inputs: small rankings and label dicts written here.
Side effects: none.
"""

import math
import unittest

from appai.common import rank_metrics as rm

GRADES = {"a": 2, "b": 0, "c": 1, "d": 2}  # relevant (grade >= 1): a, c, d


class RankingMetricsTest(unittest.TestCase):
    def test_recall_counts_relevant_found_in_top_k(self):
        self.assertAlmostEqual(rm.recall_at_k(["b", "a", "x"], GRADES, 2), 1 / 3)
        self.assertAlmostEqual(rm.recall_at_k(["a", "c", "d"], GRADES, 3), 1.0)

    def test_recall_with_min_grade_two_ignores_partly_relevant(self):
        self.assertAlmostEqual(rm.recall_at_k(["c", "a"], GRADES, 2, min_grade=2), 1 / 2)

    def test_metrics_are_none_when_query_has_no_relevant_item(self):
        none_relevant = {"a": 0}
        for metric in (rm.recall_at_k, rm.success_at_k, rm.reciprocal_rank, rm.ndcg_at_k):
            self.assertIsNone(metric(["a"], none_relevant, 1), metric.__name__)

    def test_success_at_one(self):
        self.assertEqual(rm.success_at_k(["a"], GRADES, 1), 1.0)
        self.assertEqual(rm.success_at_k(["b", "a"], GRADES, 1), 0.0)

    def test_reciprocal_rank_of_first_relevant_within_k(self):
        self.assertAlmostEqual(rm.reciprocal_rank(["b", "x", "c"], GRADES, 10), 1 / 3)
        self.assertEqual(rm.reciprocal_rank(["b", "x", "c"], GRADES, 2), 0.0)

    def test_ndcg_hand_computed(self):
        # ranking b(0), a(2), c(1): DCG = 0 + 3/log2(3) + 1/log2(4) = 1.8928 + 0.5
        # ideal a(2), d(2), c(1): IDCG = 3 + 3/log2(3) + 1/2 = 5.3928
        expected = (3 / math.log2(3) + 0.5) / (3 + 3 / math.log2(3) + 0.5)
        self.assertAlmostEqual(rm.ndcg_at_k(["b", "a", "c"], GRADES, 3), expected)

    def test_ndcg_perfect_ranking_is_one(self):
        self.assertAlmostEqual(rm.ndcg_at_k(["a", "d", "c", "b"], GRADES, 10), 1.0)

    def test_unjudged_items_count_as_not_relevant_and_are_counted(self):
        self.assertEqual(rm.recall_at_k(["x", "y"], GRADES, 2), 0.0)
        self.assertEqual(rm.unjudged_at_k(["x", "a", "y"], GRADES, 10), 2)

    def test_refuses_k_below_one_and_repeated_items(self):
        with self.assertRaises(ValueError):
            rm.recall_at_k(["a"], GRADES, 0)
        with self.assertRaises(ValueError):
            rm.ndcg_at_k(["a", "a"], GRADES, 2)

    def test_refuses_grades_outside_zero_to_two(self):
        with self.assertRaises(ValueError):
            rm.ndcg_at_k(["a"], {"a": 3}, 1)

    def test_empty_ranking_scores_zero(self):
        self.assertEqual(rm.recall_at_k([], GRADES, 10), 0.0)
        self.assertEqual(rm.ndcg_at_k([], GRADES, 10), 0.0)


class PairedStatisticsTest(unittest.TestCase):
    def test_bootstrap_of_constant_difference_is_that_difference(self):
        mean, low, high = rm.paired_bootstrap_ci([0.5, 0.7, 0.9], [0.4, 0.6, 0.8], resamples=500)
        for value in (mean, low, high):
            self.assertAlmostEqual(value, 0.1)

    def test_bootstrap_is_reproducible_with_a_seed(self):
        a, b = [1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 0]
        self.assertEqual(rm.paired_bootstrap_ci(a, b, seed=3), rm.paired_bootstrap_ci(a, b, seed=3))

    def test_bootstrap_interval_contains_zero_for_mixed_differences(self):
        _, low, high = rm.paired_bootstrap_ci([1, 0, 1, 0], [0, 1, 0, 1], resamples=2000)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_bootstrap_refuses_unpaired_or_empty_input(self):
        with self.assertRaises(ValueError):
            rm.paired_bootstrap_ci([1, 2], [1])
        with self.assertRaises(ValueError):
            rm.paired_bootstrap_ci([], [])

    def test_sign_test_exact_two_sided(self):
        # 5 wins, 0 losses, 1 tie: p = 2 * (1/2)^5 = 0.0625
        wins, losses, ties, p = rm.sign_test([1, 1, 1, 1, 1, 0.5], [0, 0, 0, 0, 0, 0.5])
        self.assertEqual((wins, losses, ties), (5, 0, 1))
        self.assertAlmostEqual(p, 0.0625)

    def test_sign_test_all_ties_gives_p_one(self):
        self.assertEqual(rm.sign_test([1, 2], [1, 2]), (0, 0, 2, 1.0))

    def test_sign_test_balanced_is_capped_at_one(self):
        self.assertEqual(rm.sign_test([1, 0], [0, 1])[3], 1.0)


class KappaTest(unittest.TestCase):
    def test_perfect_agreement(self):
        self.assertAlmostEqual(rm.cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]), 1.0)

    def test_hand_computed_kappa(self):
        # po = 3/4; rater x: 0 twice, 1 twice; rater y: 0 three times, 1 once
        # pe = (2/4)(3/4) + (2/4)(1/4) = 0.5; kappa = (0.75 - 0.5) / 0.5 = 0.5
        self.assertAlmostEqual(rm.cohen_kappa([0, 0, 1, 1], [0, 0, 0, 1]), 0.5)

    def test_kappa_undefined_when_both_use_one_category(self):
        self.assertIsNone(rm.cohen_kappa([1, 1], [1, 1]))

    def test_kappa_refuses_unpaired_or_empty_input(self):
        with self.assertRaises(ValueError):
            rm.cohen_kappa([1], [1, 2])
        with self.assertRaises(ValueError):
            rm.cohen_kappa([], [])


class PrecisionAndF1Test(unittest.TestCase):
    """Precision@k = relevant in the first k / k; F1@k = 2PR / (P + R) for one question, 0 when P = R = 0."""

    def test_precision_counts_relevant_in_top_k_over_k(self):
        self.assertAlmostEqual(rm.precision_at_k(["b", "a", "x"], GRADES, 2), 1 / 2)  # b(0), a(2)
        self.assertAlmostEqual(rm.precision_at_k(["a", "c", "d"], GRADES, 3), 1.0)

    def test_precision_divides_by_k_even_when_fewer_results_come_back(self):
        # 2 relevant results of 10 asked for: 2 / 10, not 2 / 2 (a short list is not rewarded)
        self.assertAlmostEqual(rm.precision_at_k(["a", "c"], GRADES, 10), 0.2)
        self.assertEqual(rm.precision_at_k([], GRADES, 5), 0.0)

    def test_precision_with_min_grade_two_ignores_partly_relevant(self):
        self.assertAlmostEqual(rm.precision_at_k(["c", "a"], GRADES, 2, min_grade=2), 1 / 2)

    def test_unjudged_results_count_as_not_relevant(self):
        self.assertEqual(rm.precision_at_k(["x", "y"], GRADES, 2), 0.0)

    def test_f1_hand_computed(self):
        # top 2 = b(0), a(2): P = 1/2, R = 1/3 (a, c, d relevant); F1 = 2 * (1/6) / (5/6) = 0.4
        self.assertAlmostEqual(rm.f1_at_k(["b", "a"], GRADES, 2), 0.4)
        self.assertAlmostEqual(rm.f1_at_k(["a", "c", "d"], GRADES, 3), 1.0)

    def test_f1_is_zero_when_precision_and_recall_are_zero(self):
        self.assertEqual(rm.f1_at_k(["b", "x"], GRADES, 2), 0.0)

    def test_new_metrics_are_none_when_query_has_no_relevant_item(self):
        for metric in (rm.precision_at_k, rm.f1_at_k):
            self.assertIsNone(metric(["a"], {"a": 0}, 1), metric.__name__)

    def test_new_metrics_refuse_k_below_one_and_repeated_items(self):
        for metric in (rm.precision_at_k, rm.f1_at_k):
            with self.assertRaises(ValueError):
                metric(["a"], GRADES, 0)
            with self.assertRaises(ValueError):
                metric(["a", "a"], GRADES, 2)


class MeanIntervalTest(unittest.TestCase):
    """mean_ci: the mean of per-question values with a 95% percentile bootstrap interval."""

    def test_constant_values_give_a_zero_width_interval(self):
        mean, low, high = rm.mean_ci([0.3] * 5, resamples=500)
        for value in (mean, low, high):
            self.assertAlmostEqual(value, 0.3)

    def test_interval_contains_the_mean_and_stays_within_the_values(self):
        mean, low, high = rm.mean_ci([0, 1, 0, 1, 1], resamples=2000)
        self.assertAlmostEqual(mean, 0.6)
        self.assertLessEqual(0, low)
        self.assertLessEqual(low, mean)
        self.assertLessEqual(mean, high)
        self.assertLessEqual(high, 1)
        self.assertLess(low, high)

    def test_same_seed_gives_the_same_interval(self):
        values = [0.1, 0.9, 0.4, 0.7, 0.0, 1.0]
        self.assertEqual(rm.mean_ci(values, seed=5), rm.mean_ci(values, seed=5))

    def test_refuses_an_empty_list(self):
        with self.assertRaises(ValueError):
            rm.mean_ci([])


if __name__ == "__main__":
    unittest.main()
