"""Near-duplicate groups of ingested items (Phase 2 Requirement 1, problem 4).

What: finds items of the same language whose text is nearly the same and gives each group one id.
Why: the Phase 2 corpus holds pairs such as atomic_isotopes and isotopes_and_atomic_mass (5-word-shingle Jaccard
0.98). Indexed twice, they fill two of the top results with one answer. Nothing is deleted: both items stay, and
the group id lets search collapse them at query time. A pair needs two signals (Jaccard and containment), because
Jaccard alone joins a short guide to the longer one that quotes it only partly.
How: imported by appai/cli/ingest_pdfs.py; no command of its own.
Inputs: (key, language, text) per item. Outputs: group ids and the pairs with both scores. Side effects: none.
"""

import re
from collections import defaultdict

SHINGLE_WORDS = 5      # word 5-grams: long enough that shared stock phrases ("the number of protons") rarely match
JACCARD_MIN = 0.75     # both texts mostly the same ...
CONTAINMENT_MIN = 0.80  # ... and the smaller one nearly all inside the larger one
# Letters and digits, Devanagari vowel signs included; digits stay so "Grade 8" and "Grade 10" editions differ.
TOKEN = re.compile(r"[\u0900-\u0963\u0966-\u096F\u0971-\u097FA-Za-z0-9]+")


def shingles(text: str) -> set[tuple[str, ...]]:
    """Lower-cased word SHINGLE_WORDS-grams of a text; empty for a text shorter than that."""
    tokens = [token.lower() for token in TOKEN.findall(text)]
    return {tuple(tokens[i:i + SHINGLE_WORDS]) for i in range(len(tokens) - SHINGLE_WORDS + 1)}


def similarity(first: set, second: set) -> dict:
    """{"jaccard", "containment"} of two shingle sets, rounded to 3 places; containment uses the smaller set."""
    if not first or not second:
        return {"jaccard": 0.0, "containment": 0.0}
    shared = len(first & second)
    return {"jaccard": round(shared / len(first | second), 3),
            "containment": round(shared / min(len(first), len(second)), 3)}


def duplicate_groups(items: list[tuple[str, str, str]]) -> tuple[dict[str, str], list[dict]]:
    """Groups items whose texts pass both JACCARD_MIN and CONTAINMENT_MIN, within one language only.

    Args:
        items: (key, language, text); keys are unique within a language.

    Returns:
        ({key: "dup:<language>:<smallest key in the group>"} for grouped keys only,
        [{"a", "b", "lang", "jaccard", "containment"}] for every matching pair, sorted).
        Groups are transitive (a~b and b~c put a, b and c together); each pair is listed for review.
    """
    by_lang: dict[str, list[tuple[str, set]]] = defaultdict(list)
    for key, lang, text in items:
        found = shingles(text)
        if found:  # a text under SHINGLE_WORDS words is never called a duplicate
            by_lang[str(lang)].append((key, found))
    groups, pairs = {}, []
    for lang, members in sorted(by_lang.items()):
        members.sort(key=lambda member: member[0])
        parent = {key: key for key, _ in members}

        def root(key: str) -> str:
            while parent[key] != key:
                key = parent[key]
            return key

        for i, (key_a, set_a) in enumerate(members):
            for key_b, set_b in members[i + 1:]:
                scores = similarity(set_a, set_b)
                if scores["jaccard"] >= JACCARD_MIN and scores["containment"] >= CONTAINMENT_MIN:
                    pairs.append({"a": key_a, "b": key_b, "lang": lang, **scores})
                    low, high = sorted((root(key_a), root(key_b)))
                    parent[high] = low
        grouped = {pair[side] for pair in pairs if pair["lang"] == lang for side in ("a", "b")}
        groups.update({key: f"dup:{lang}:{root(key)}" for key in grouped})
    return groups, pairs
