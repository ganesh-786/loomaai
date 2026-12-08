"""Score search against a golden set: questions with the chapter their answer should come from.

What: load_golden() reads the golden set CSV; run_queries() searches every question with no cutoff and keeps the top
results; score() turns them into rates at one cutoff; sweep() does it for every cutoff from 0.00 to 1.00.
Why: a cutoff and a model are chosen from numbers, not from a few questions tried by hand.
How: used by appai/cli/eval_golden.py. Searching once with no cutoff and keeping every score means any cutoff can be
scored afterwards without searching again.
Inputs: a CSV with columns id, type, lang, query, expect_ch (empty for off-topic questions); Retrievers.
Outputs: Hit rows and rate dicts. Side effects: none here; reads Qdrant through the retrievers.

A result matches when expect_ch is in its chunk's ch_id. A result with no ch_id is "unlabelled": it is not counted as
right or wrong, and its share is reported, because some videos in the index have no chapter yet.
chapter_metrics() gives HitRate, Precision, Recall and F1 at K for the ranking before any cutoff; there a result with
no chapter counts as not relevant.
"""

import csv
from dataclasses import dataclass

from .retrieval import Retriever

OFFTOPIC = "offtopic"
TYPES = ("keyword", "textbook", "student", OFFTOPIC)
ALL = "all"  # videos and PDFs ranked together by score
YES, NO, UNLABELLED = "yes", "no", "unlabelled"
CUTOFFS = [round(step / 100, 2) for step in range(101)]


@dataclass(frozen=True)
class Query:
    """One row of the golden set."""

    id: str
    type: str
    lang: str
    query: str
    expect_ch: str  # empty for off-topic


@dataclass(frozen=True)
class Hit:
    """One result of one question, before any cutoff."""

    model: str
    kind: str      # video, pdf or all
    query: Query
    rank: int      # 1 is best
    score: float
    item_id: str
    title: str
    ch_id: tuple[str, ...]
    match: str     # yes, no or unlabelled; empty for off-topic


def load_golden(path: str) -> list[Query]:
    """Reads and checks the golden set. Raises ValueError naming the bad row."""
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = {"id", "type", "lang", "query", "expect_ch"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        queries, seen = [], set()
        for line, row in enumerate(reader, start=2):
            query = Query(*(row[name].strip() for name in ("id", "type", "lang", "query", "expect_ch")))
            if query.type not in TYPES:
                raise ValueError(f"{path} line {line}: type {query.type!r} is not one of {', '.join(TYPES)}")
            if not query.query or not query.id or not query.lang:
                raise ValueError(f"{path} line {line}: id, lang and query are required")
            if (query.type == OFFTOPIC) == bool(query.expect_ch):
                raise ValueError(f"{path} line {line}: expect_ch must be empty for off-topic questions and set "
                                 "for the others")
            if (query.id, query.lang) in seen:
                raise ValueError(f"{path} line {line}: {query.id} {query.lang} is there twice")
            seen.add((query.id, query.lang))
            queries.append(query)
    if not queries:
        raise ValueError(f"{path}: no questions")
    return queries


def match(query: Query, ch_id: tuple[str, ...]) -> str:
    """Whether a result is from the expected chapter."""
    if query.type == OFFTOPIC:
        return ""
    if not ch_id:
        return UNLABELLED
    return YES if query.expect_ch in ch_id else NO


def run_queries(model: str, retrievers: dict[str, Retriever], queries: list[Query], top_k: int) -> list[Hit]:
    """Searches every question in every kind with no cutoff, keeping the top_k results of each.

    Also ranks the kinds together ("all") by score: one model's scores can be compared with each other.
    """
    hits = []
    for query in queries:
        merged = []
        for kind, retriever in retrievers.items():
            items = retriever.search(query.query, min_score=-1.0, items=top_k)
            for rank, item in enumerate(items, start=1):
                ch_id = tuple(item.chunks[0].metadata.get("ch_id") or ())
                hit = Hit(model, kind, query, rank, item.score, item.item_id, item.title or "", ch_id,
                          match(query, ch_id))
                hits.append(hit)
                merged.append(hit)
        merged.sort(key=lambda hit: hit.score, reverse=True)
        hits += [Hit(model, ALL, query, rank, hit.score, hit.item_id, hit.title, hit.ch_id, hit.match)
                 for rank, hit in enumerate(merged[:top_k], start=1)]
    return hits


def score(hits: list[Hit], queries: list[Query], cutoff: float) -> dict:
    """Rates at one cutoff, for the hits of one model and kind. Each rate is a share from 0 to 1, or None.

    On-topic questions: found (any result shown); top1, top1_unlabelled, top1_wrong (the first shown is from the right
    chapter, has no chapter, is from another chapter); top3 (one of the first three is right); shown_right (share of shown, labelled results from the right chapter), unlabelled (share of shown
    results with no chapter). Off-topic questions: rejected (nothing shown). Also the counts behind them.
    """
    shown: dict[tuple[str, str], list[Hit]] = {(query.id, query.lang): [] for query in queries}
    for hit in hits:
        if hit.score >= cutoff and (hit.query.id, hit.query.lang) in shown:
            shown[hit.query.id, hit.query.lang].append(hit)
    for results in shown.values():
        results.sort(key=lambda hit: hit.rank)
    on = [shown[query.id, query.lang] for query in queries if query.type != OFFTOPIC]
    off = [shown[query.id, query.lang] for query in queries if query.type == OFFTOPIC]
    every = [hit for results in on for hit in results]
    labelled = [hit for hit in every if hit.match != UNLABELLED]

    def share(count: int, total: int) -> float | None:
        return count / total if total else None

    return {
        "on_topic": len(on), "off_topic": len(off),
        "found": share(sum(bool(results) for results in on), len(on)),
        "top1": share(sum(bool(results) and results[0].match == YES for results in on), len(on)),
        "top1_unlabelled": share(sum(bool(results) and results[0].match == UNLABELLED for results in on), len(on)),
        "top1_wrong": share(sum(bool(results) and results[0].match == NO for results in on), len(on)),
        "top3": share(sum(any(hit.match == YES for hit in results[:3]) for results in on), len(on)),
        "shown_right": share(sum(hit.match == YES for hit in labelled), len(labelled)),
        "unlabelled": share(len(every) - len(labelled), len(every)),
        "rejected": share(sum(not results for results in off), len(off)),
        "results_shown": len(every),
    }


KS = (5, 10)  # the K of HitRate@K, Precision@K, Recall@K and F1@K (Retrieval Testing & Evaluation doc, section 3)
CHAPTER_METRICS = ("hit_rate", "precision", "recall", "f1")


def query_chapter_metrics(query: Query, ranked: list[Hit], relevant_total: int, k: int) -> dict:
    """HitRate, Precision, Recall and F1 at k for one on-topic question, from its results best first.

    A result is relevant when the question's expect_ch is in its ch_id; a result with no chapter counts as not
    relevant. relevant_total is how many indexed items (videos and PDFs searched) have that chapter.

    Raises:
        ValueError: the question is off-topic, or no indexed item has its chapter (recall would be undefined).
    """
    if query.type == OFFTOPIC:
        raise ValueError(f"{query.id} {query.lang}: off-topic questions have no relevant items")
    if relevant_total < 1:
        raise ValueError(f"{query.id} {query.lang}: no indexed item has chapter {query.expect_ch}")
    relevant = sum(query.expect_ch in hit.ch_id for hit in ranked[:k])
    precision, recall = relevant / k, relevant / relevant_total
    return {"relevant_in_top_k": relevant, "relevant_total": relevant_total, "hit_rate": float(relevant > 0),
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if relevant else 0.0}


def chapter_metrics(hits: list[Hit], queries: list[Query], relevant_totals: dict[str, int], k: int) -> list[dict]:
    """query_chapter_metrics() for every on-topic question, from the hits of one model and kind, before any cutoff.

    Args:
        hits: one model's hits of one kind (use ALL: videos and PDFs ranked together, as the Search page does).
        queries: the questions to score; off-topic ones are left out.
        relevant_totals: chapter -> number of indexed items with that chapter.
        k: results looked at; the hits must hold at least k results per question (eval --top-k).

    Returns:
        One row per on-topic question: id, lang, type and the metrics.
    """
    ranked: dict[tuple[str, str], list[Hit]] = {}
    for hit in hits:
        ranked.setdefault((hit.query.id, hit.query.lang), []).append(hit)
    rows = []
    for query in queries:
        if query.type == OFFTOPIC:
            continue
        results = sorted(ranked.get((query.id, query.lang), []), key=lambda hit: hit.rank)
        rows.append({"id": query.id, "lang": query.lang, "type": query.type, "k": k,
                     **query_chapter_metrics(query, results, relevant_totals.get(query.expect_ch, 0), k)})
    return rows


def sweep(hits: list[Hit], queries: list[Query]) -> list[dict]:
    """score() at every cutoff from 0.00 to 1.00."""
    return [{"cutoff": cutoff, **score(hits, queries, cutoff)} for cutoff in CUTOFFS]


def best_cutoff(rows: list[dict]) -> tuple[float, float, float] | None:
    """The cutoff with the highest top1 + rejected, from sweep() rows: (lowest, highest, best sum).

    top1 (the first result shown is from the expected chapter), not found (anything shown): a cutoff that shows a
    wrong chapter must not score as well as one that shows the right one.
    The cutoff is chosen on the questions it is scored on, so the sum is optimistic. Choose it on a development set
    and report it on questions it was not chosen on.
    Several cutoffs often tie; the range of tied ones is returned, so the choice inside it stays with a person.
    None when the rows have no on-topic or no off-topic questions.
    """
    sums = [(row["cutoff"], row["top1"] + row["rejected"]) for row in rows
            if row["top1"] is not None and row["rejected"] is not None]
    if not sums:
        return None
    best = max(total for _, total in sums)
    tied = [cutoff for cutoff, total in sums if abs(total - best) < 1e-9]
    return min(tied), max(tied), best
