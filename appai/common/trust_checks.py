"""Pure rules for the trust checks of search: no-answer handling, query-variation robustness and consistency.

What: the seeded typo rule for query variants (make_typo), the dev/test split of question ids (split_dev_test), the
false-show and false-silence rates and the cutoff chosen on dev (no_answer_rates, choose_cutoff, wilson), the
per-variant-type nDCG drop (robustness), top-k comparison of two sets of rankings (compare_rankings), exact cosine
search over stored vectors (exact_item_ranking) and the agreement of two sets of vectors (vector_agreement).
Why: the six-checks experiment (docs/experiments/2026-12-09-six-checks-corpus-v2.md) fixes these rules before any run;
keeping them here, with no Qdrant, model or file access, lets every rule be tested by hand-worked values.
How: imported by appai/cli/eval_trust.py. No command of its own.
Inputs: lists, dicts and numpy arrays. Outputs: numbers and dicts. Side effects: none.
"""

import hashlib
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .rank_metrics import paired_bootstrap_ci

DEV, TEST = "dev", "test"
ORIGINAL = "original"
ALL_HIT = "all_variants_hit@5"
WORST = "worst_type"
CUTOFF_STEP = 1000                 # cutoffs 0.000-1.000 in steps of 0.001
TIE = 1e-6                         # scores closer than this are a tie
# Nepali typos: a short and long vowel sign swapped is the most common real slip; with none, one sign is dropped.
SHORT_LONG = {"ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु"}  # ि ी ु ू
DROPPABLE = "ाेैोौ"                                                  # ा े ै ो ौ
LATIN_WORD = re.compile(r"[A-Za-z]+")


def _rng(seed: str) -> random.Random:
    """A random generator fixed by a text seed (the same on every machine and Python version)."""
    return random.Random(int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "big"))


def _swap(text: str, at: int) -> str:
    return text[:at] + text[at + 1] + text[at] + text[at + 2:]


def make_typo(text: str, lang: str, seed: str) -> str:
    """One realistic typo in a question, the same for the same seed.

    English: in the longest word (the first of equal length), two adjacent letters are swapped at a seeded position
    that keeps the first and last letter; when none differs, the last two letters are swapped, then the first two;
    then the next longest word is tried. Words under 3 letters are not changed.
    Nepali: one seeded short and long vowel sign pair is swapped (ि↔ी, ु↔ू); with none, one seeded vowel sign of
    ा े ै ो ौ is dropped.

    Args:
        text: the question.
        lang: "en" or "ne".
        seed: fixes the choice; the question id is used.

    Returns:
        The question with one typo; always different from text.

    Raises:
        ValueError: the language is not en or ne, or the text has nothing the rule can change.
    """
    rng = _rng(seed)
    if lang == "en":
        words = sorted((match for match in LATIN_WORD.finditer(text) if len(match.group()) >= 3),
                       key=lambda match: (-len(match.group()), match.start()))
        for match in words:
            word, start = match.group(), match.start()
            interior = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]
            if interior:
                return _swap(text, start + rng.choice(interior))
            for i in (len(word) - 2, 0):
                if word[i] != word[i + 1]:
                    return _swap(text, start + i)
        raise ValueError(f"no word of 3 letters or more with two different adjacent letters in {text!r}")
    if lang == "ne":
        signs = [i for i, char in enumerate(text) if char in SHORT_LONG]
        if signs:
            at = rng.choice(signs)
            return text[:at] + SHORT_LONG[text[at]] + text[at + 1:]
        signs = [i for i, char in enumerate(text) if char in DROPPABLE]
        if signs:
            at = rng.choice(signs)
            return text[:at] + text[at + 1:]
        raise ValueError(f"no vowel sign to change in {text!r}")
    raise ValueError(f"language {lang!r} is not en or ne")


def split_dev_test(strata: dict[str, str], seed: int = 0) -> dict[str, str]:
    """Splits question ids into dev and test, half and half within each stratum, fixed by the seed.

    Args:
        strata: question id -> its stratum (for example "keyword|10S04"). Give each id once, so that its English and
            Nepali versions fall on the same side.
        seed: fixes the split.

    Returns:
        Question id -> DEV or TEST. An odd stratum puts its extra id in TEST.
    """
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for question_id, stratum in strata.items():
        by_stratum[stratum].append(question_id)
    split = {}
    for stratum, ids in by_stratum.items():
        ids = sorted(ids)
        _rng(f"{seed}|{stratum}").shuffle(ids)
        half = len(ids) // 2
        split.update({question_id: DEV if place < half else TEST for place, question_id in enumerate(ids)})
    return split


@dataclass(frozen=True)
class NoAnswerRates:
    """No-answer handling at one cutoff. A rate is None when its denominator is 0."""

    cutoff: float
    shows: int                     # off-topic questions with a result at or above the cutoff
    off_topic: int
    silenced: int                  # answerable questions whose relevant results all fall below the cutoff
    answerable_with_relevant: int  # answerable questions with a relevant item in the top 10
    ranking_misses: int            # answerable questions with no relevant item in the top 10

    @property
    def false_show(self) -> float | None:
        return self.shows / self.off_topic if self.off_topic else None

    @property
    def false_silence(self) -> float | None:
        return self.silenced / self.answerable_with_relevant if self.answerable_with_relevant else None


def no_answer_rates(relevant_best: list[float | None], offtopic_best: list[float], cutoff: float) -> NoAnswerRates:
    """False-show and false-silence counts at one cutoff. A score equal to the cutoff is shown.

    Args:
        relevant_best: per answerable question, the best score of a relevant item in its top 10; None when no
            relevant item is there (a ranking miss, not a silence).
        offtopic_best: per off-topic question, its best score.
        cutoff: the minimum score shown.
    """
    with_relevant = [score for score in relevant_best if score is not None]
    return NoAnswerRates(cutoff, sum(score >= cutoff for score in offtopic_best), len(offtopic_best),
                         sum(score < cutoff for score in with_relevant), len(with_relevant),
                         len(relevant_best) - len(with_relevant))


def choose_cutoff(relevant_best: list[float | None], offtopic_best: list[float]) -> float:
    """The cutoff with the lowest false-show rate plus false-silence rate, from 0.000 to 1.000 in steps of 0.001.

    Ties go to the middle of the tied range (lowest to highest tied cutoff), rounded down to 0.001, so the cutoff
    keeps a margin on both sides. Choose it on dev questions and report it on test questions.

    Raises:
        ValueError: no off-topic question, or no answerable question with a relevant item in its top 10.
    """
    if not offtopic_best or all(score is None for score in relevant_best):
        raise ValueError("need off-topic questions and answerable questions with a relevant item in their top 10")
    sums = []
    for step in range(CUTOFF_STEP + 1):
        rates = no_answer_rates(relevant_best, offtopic_best, step / CUTOFF_STEP)
        sums.append((rates.false_show + rates.false_silence, step))
    best = min(total for total, _ in sums)
    tied = [step for total, step in sums if total - best < 1e-12]
    return ((min(tied) + max(tied)) // 2) / CUTOFF_STEP


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion; sound for small samples and rates near 0 or 1.

    Raises:
        ValueError: total is 0.
    """
    if total <= 0:
        raise ValueError("need at least one trial")
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def robustness(groups: dict[str, dict[str, tuple[float, bool]]], variant_types: tuple[str, ...]) -> dict:
    """nDCG@10 drop per variant type and the share of groups where every variant still hits the top 5.

    Args:
        groups: per original question, {ORIGINAL or variant type: (nDCG@10, a relevant item in the top 5)}. A variant
            dropped in review is simply absent.
        variant_types: the types to report, in order.

    Returns:
        {type: {n, mean_drop, low, high}} (drop = original - variant, a paired 95% bootstrap interval),
        {ALL_HIT: {groups, all_hit, incomplete}} over the groups that have every type, and {WORST: the type with the
        largest mean drop}.

    Raises:
        ValueError: no group, or a group without its original.
    """
    if not groups:
        raise ValueError("no groups")
    if any(ORIGINAL not in variants for variants in groups.values()):
        raise ValueError("every group needs its original")
    summary: dict = {}
    for variant in variant_types:
        pairs = [(variants[ORIGINAL][0], variants[variant][0]) for variants in groups.values() if variant in variants]
        if not pairs:
            summary[variant] = {"n": 0, "mean_drop": None, "low": None, "high": None}
            continue
        mean, low, high = paired_bootstrap_ci([a for a, _ in pairs], [b for _, b in pairs])
        summary[variant] = {"n": len(pairs), "mean_drop": mean, "low": low, "high": high}
    complete = [variants for variants in groups.values() if all(variant in variants for variant in variant_types)]
    summary[ALL_HIT] = {"groups": len(complete), "incomplete": len(groups) - len(complete),
                        "all_hit": sum(all(variants[name][1] for name in (ORIGINAL, *variant_types))
                                       for variants in complete)}
    measured = [(summary[variant]["mean_drop"], variant) for variant in variant_types
                if summary[variant]["mean_drop"] is not None]
    summary[WORST] = max(measured)[1] if measured else None
    return summary


def compare_rankings(a: dict[str, list[tuple[str, float]]], b: dict[str, list[tuple[str, float]]],
                     k: int = 10) -> dict:
    """Compares the top k of two sets of rankings of the same questions.

    Args:
        a, b: question key -> [(item id, score)], best first.
        k: how many results to compare.

    Returns:
        {n, identical (same items, same order), identical_set (same items), tie_only (same items, the order differs
        only between items whose scores are equal, within 1e-6, in both), different: [keys not identical]}.

    Raises:
        ValueError: the two sets cover different questions.
    """
    if set(a) != set(b):
        raise ValueError(f"the rankings cover different questions: {len(set(a) ^ set(b))} differ")
    identical = same_set = tie_only = 0
    different = []
    for key in sorted(a):
        top_a, top_b = a[key][:k], b[key][:k]
        if [item for item, _ in top_a] == [item for item, _ in top_b]:
            identical += 1
            same_set += 1
            continue
        different.append(key)
        if {item for item, _ in top_a} != {item for item, _ in top_b} or len(top_a) != len(top_b):
            continue
        same_set += 1
        scores_a, scores_b = dict(top_a), dict(top_b)
        same_scores = all(abs(scores_a[item] - scores_b[item]) <= TIE for item in scores_a)
        same_sequence = all(abs(x[1] - y[1]) <= TIE for x, y in zip(top_a, top_b))
        tie_only += same_scores and same_sequence
    return {"n": len(a), "identical": identical, "identical_set": same_set, "tie_only": tie_only,
            "different": different}


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("a vector is zero or not finite")
    return vectors / norms


def exact_item_ranking(query: np.ndarray, vectors: np.ndarray, item_ids: list[str], k: int) -> list[tuple[str, float]]:
    """The top k items by exact cosine: each item scored by its best chunk, like the search's grouping by item.

    Args:
        query: one query vector.
        vectors: chunk vectors, one row per chunk.
        item_ids: the item of each row.
        k: items returned.

    Returns:
        [(item id, score)], best first; equal scores in item id order.

    Raises:
        ValueError: the shapes don't match, or a vector is zero or not finite.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)
    if vectors.ndim != 2 or len(item_ids) != vectors.shape[0] or query.shape != (vectors.shape[1],):
        raise ValueError(f"query {query.shape}, vectors {vectors.shape} and {len(item_ids)} item ids don't match")
    scores = _unit_rows(vectors) @ (query / np.linalg.norm(query))
    best: dict[str, float] = {}
    for item, score in zip(item_ids, scores.tolist()):
        if score > best.get(item, -2.0):
            best[item] = score
    return sorted(best.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def vector_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """How far two sets of vectors for the same texts agree, row by row.

    Returns:
        {n, min_cos, mean_cos, max_abs_diff, bit_identical (rows exactly equal)}.

    Raises:
        ValueError: the shapes differ or are empty, or a vector is zero.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or not a.size:
        raise ValueError(f"shapes {a.shape} and {b.shape} differ or are empty")
    cosines = np.sum(_unit_rows(a) * _unit_rows(b), axis=1)
    return {"n": a.shape[0], "min_cos": float(cosines.min()), "mean_cos": float(cosines.mean()),
            "max_abs_diff": float(np.abs(a - b).max()), "bit_identical": int(np.sum(np.all(a == b, axis=1)))}
