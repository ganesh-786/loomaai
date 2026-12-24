"""Ranking metrics and paired statistics for scoring search against reviewed relevance labels.

What: Recall@k, Precision@k, F1@k, Success@k (HitRate@k), reciprocal rank, nDCG@k over graded labels (0 not
relevant, 1 related, 2 answers it), a count of unjudged results, a bootstrap interval of a mean and of a paired
difference, an exact sign test and Cohen's kappa. Precision@k, F1@k and the interval of a mean follow the definitions
the user approved on 2026-12-08 for the retrieval-testing round (docs/golden-eval.md, "How results are judged").
Why: golden-set evaluation (docs/golden-eval.md) must rank models with numbers whose uncertainty is shown. With about
30 questions per language, a small gap between two models is often noise; the interval and the sign test say so.
How: imported by appai/cli/eval_golden.py and appai/common/golden_labels.py. No command of its own.
Inputs: a ranking (item ids, best first) and a dict item id -> grade for one question.
Outputs: floats, or None when a question has no relevant item (the metric is undefined, not zero).
Side effects: none.
"""

import math
import random
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence

GRADES = (0, 1, 2)


def _check(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> None:
    """Raises ValueError on k below 1, a repeated item or a grade outside 0-2."""
    if k < 1:
        raise ValueError(f"k is {k}; it must be at least 1")
    if len(set(ranked)) != len(ranked):
        raise ValueError("the ranking repeats an item")
    bad = [item for item, grade in grades.items() if grade not in GRADES or isinstance(grade, bool)]
    if bad:
        raise ValueError(f"grades must be 0, 1 or 2; wrong for {', '.join(map(str, bad[:3]))}")


def _relevant(grades: Mapping[str, int], min_grade: int) -> set[str]:
    return {item for item, grade in grades.items() if grade >= min_grade}


def recall_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = 1) -> float | None:
    """Share of the relevant items (grade >= min_grade) found in the first k. None when nothing is relevant.

    Unjudged items (not in grades) count as not relevant; see unjudged_at_k.
    """
    _check(ranked, grades, k)
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    return len(relevant & set(ranked[:k])) / len(relevant)


def precision_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = 1) -> float | None:
    """Share of the first k results that are relevant (grade >= min_grade). None when nothing is relevant.

    Always divided by k, even when fewer than k results came back: a system that returns less is not rewarded for it.
    With few relevant items per question the value is capped (2 relevant items give at most 0.2 at k=10), so read it
    next to Recall@k. Unjudged items count as not relevant; see unjudged_at_k.
    """
    _check(ranked, grades, k)
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    return len(relevant & set(ranked[:k])) / k


def f1_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = 1) -> float | None:
    """Harmonic mean of Precision@k and Recall@k for one question: 2PR / (P + R), 0.0 when both are 0.
    None when nothing is relevant. Averaged over questions by the caller (per question, then the mean)."""
    precision = precision_at_k(ranked, grades, k, min_grade)
    recall = recall_at_k(ranked, grades, k, min_grade)
    if precision is None or recall is None:
        return None
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def success_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = 1) -> float | None:
    """1.0 when a relevant item is in the first k, else 0.0. None when nothing is relevant."""
    _check(ranked, grades, k)
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], grades: Mapping[str, int], k: int = 10, min_grade: int = 1) -> float | None:
    """1 / rank of the first relevant item within the first k, 0.0 when none is there. None when nothing is relevant.
    The mean over questions is MRR@k."""
    _check(ranked, grades, k)
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    for rank, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """Normalized discounted cumulative gain with gain 2^grade - 1, so "answers it" (2) counts three times "related" (1).

    The ideal ranking is built from every labelled item of the question, not only the ones returned, so a system that
    misses relevant items is penalized. None when no item has a grade above 0.
    """
    _check(ranked, grades, k)

    def dcg(gains: Sequence[int]) -> float:
        return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(gains))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([grades.get(item, 0) for item in ranked[:k]]) / ideal


def unjudged_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> int:
    """How many of the first k results have no label. A high count means the metrics above are unreliable."""
    _check(ranked, grades, k)
    return sum(item not in grades for item in ranked[:k])


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], resamples: int = 10000, seed: int = 0,
                        confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean of a - b over paired questions, with a percentile bootstrap interval.

    Returns:
        (mean difference, interval low, interval high). An interval containing 0 means "no difference shown".

    Raises:
        ValueError: the lists differ in length or are empty.
    """
    if len(a) != len(b) or not a:
        raise ValueError(f"need two non-empty lists of the same length, got {len(a)} and {len(b)}")
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)  # fixed seed: a rerun on the same data gives the same interval
    size = len(diffs)
    means = sorted(sum(diffs[rng.randrange(size)] for _ in range(size)) / size for _ in range(resamples))
    tail = (1 - confidence) / 2
    low, high = means[int(tail * resamples)], means[min(resamples - 1, int((1 - tail) * resamples))]
    return sum(diffs) / size, low, high


def mean_ci(values: Sequence[float], resamples: int = 10000, seed: int = 0,
            confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean of per-question values, with a percentile bootstrap interval (questions resampled with replacement).

    Shows how far a mean over about 30 questions could move with a different sample of questions; it is reported next
    to every retrieval metric so a single number is never read as exact.

    Args:
        values: one value per question (for example Precision@5 of each answerable question).
        resamples: bootstrap resamples.
        seed: fixed, so a rerun on the same data gives the same interval.
        confidence: interval coverage, 0.95 by default.

    Returns:
        (mean, interval low, interval high).

    Raises:
        ValueError: the list is empty.
    """
    if not values:
        raise ValueError("need at least one value")
    rng = random.Random(seed)
    size = len(values)
    means = sorted(sum(rng.choices(values, k=size)) / size for _ in range(resamples))
    tail = (1 - confidence) / 2
    low, high = means[int(tail * resamples)], means[min(resamples - 1, int((1 - tail) * resamples))]
    return sum(values) / size, low, high


def sign_test(a: Sequence[float], b: Sequence[float]) -> tuple[int, int, int, float]:
    """Exact two-sided sign test on paired values; ties are left out.

    Returns:
        (questions where a is higher, where b is higher, ties, p value).

    Raises:
        ValueError: the lists differ in length.
    """
    if len(a) != len(b):
        raise ValueError(f"need two lists of the same length, got {len(a)} and {len(b)}")
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    ties = len(a) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, losses, ties, 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return wins, losses, ties, min(1.0, 2 * tail)


def cohen_kappa(x: Sequence[Hashable], y: Sequence[Hashable]) -> float | None:
    """Agreement of two reviewers beyond chance, from their labels of the same items in the same order.

    Returns:
        Kappa from -1 to 1, or None when it is undefined (both reviewers used one and the same category only).

    Raises:
        ValueError: the lists differ in length or are empty.
    """
    if len(x) != len(y) or not x:
        raise ValueError(f"need two non-empty lists of the same length, got {len(x)} and {len(y)}")
    n = len(x)
    observed = sum(p == q for p, q in zip(x, y)) / n
    count_x, count_y = Counter(x), Counter(y)
    expected = sum(count_x[label] * count_y[label] for label in count_x) / n ** 2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)
