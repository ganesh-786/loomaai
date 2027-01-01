"""Run a golden set of questions through search and write a folder of scores.

What: searches every question of the golden set with each model, in videos, in PDFs and in both together, then writes
summary.md, per_question.csv, results.csv, sweep.csv and run.json to <out>/<date>_<time>_<golden set name>/.
Why: compares the models and their cutoffs on the same questions, with numbers. See docs/golden-eval.md.
With --labels (reviewed relevance labels, appai/common/golden_labels.py) it also ranks every system with nDCG@10,
Recall@5/10, MRR@10 and Success@1, reports HitRate, Precision, Recall and F1 at 5 and 10 with a 95% bootstrap
interval (the retrieval-testing metrics approved on 2026-12-08), compares each with a reference model (paired
bootstrap interval and sign test),
splits them by expected chapter, lists the ten worst questions and writes labelled_per_query.jsonl. With --regex-baseline it runs Looma's current
search (appai/common/regex_baseline.py) on the same questions as Baseline 0. Every run reports the language of each
result (that of the item's best chunk) and how many are in the question's language, records search latency and
writes checksums.sha256 of its files. Models without a cutoff yet (candidates) are scored with every result shown;
--kinds pdf limits a run to PDFs, so models indexed only on PDFs are compared on the same content.
How:
    python -m appai.cli.eval_golden <golden.csv> --models-dir <models folder> --out <results folder>
        [--kinds pdf] [--labels <labels.jsonl> --labels-sha256 <frozen hash>] [--regex-baseline]
Inputs: the golden set CSV (id, type, lang, query, expect_ch), the models folder, a vector database with the
chunks stored (--store, Qdrant by default); optionally the labels file and the local looma-db (read-only).
Outputs: one new folder of results. Nothing else is changed.
Side effects: reads local files, the vector database and (with --regex-baseline) MongoDB; writes only the
new folder. No downloads.
Exit codes: 0 done; 1 a question can't be searched; 2 a setting is wrong, the labels are refused, or the
vector database or MongoDB can't be reached.
"""

import os

# Set before any model library is imported: a missing model must fail, not be downloaded.
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import csv
import hashlib
import json
import logging
import statistics
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from ..common import rank_metrics
from ..common.chunk_index import collection_name
from ..common.chunk_sources import PDF, VIDEO
from ..common.embedding_profiles import PROFILES, Profile
from ..common.golden_eval import (ALL, OFFTOPIC, TYPES, Hit, Query, best_cutoff, load_golden, run_queries, score,
                                  sweep)
from ..common.golden_labels import ANSWERABLE, Labels, load_labels
from ..common.regex_baseline import search as regex_search
from ..common.retrieval import RetrievalError, SearchFilters, build_retrievers
from ..common.stores import DEFAULT_STORE, STORES, VectorStore, open_store, store_class
from ..common.stores.folder import STORES_DIR
from .index_chunks import TIMEOUT, set_store_url

logger = logging.getLogger(__name__)
KINDS = (VIDEO, PDF)
RATES = ("found", "top1", "top1_unlabelled", "top1_wrong", "top3", "shown_right", "unlabelled", "rejected")
REGEX = "regex"  # Baseline 0's system name in the labelled results
DEFAULT_MONGO_URI = "mongodb://localhost:47017"  # the port Looma-II publishes looma-db on (Makefile MONGO_URI)
LABELLED_METRICS = ("ndcg@10", "recall@5", "recall@10", "mrr@10", "success@1")
# The retrieval-testing table (approved 2026-12-08), in its column order. HitRate@k is Success@k under its usual name.
RETRIEVAL_METRICS = ("hitrate@5", "precision@5", "recall@5", "f1@5", "hitrate@10", "precision@10", "recall@10", "f1@10")
RETRIEVAL_HEADERS = ("HitRate@5", "Precision@5", "Recall@5", "F1@5", "HitRate@10", "Precision@10", "Recall@10", "F1@10")
WORST = 10  # questions listed per system in "worst questions"
# A golden set's question language (ISO 639-1, as docs/golden-sets.md writes it) as Looma's content language code:
# Looma's activities, pages and chunks write Nepali as "np" (appai/common/activity_chapter.py EDITIONS).
CHUNK_LANG = {"ne": "np"}
CHAPTER_METRICS = ("ndcg@10", "hitrate@10", "recall@10", "mrr@10")
CHAPTER_HEADERS = ("nDCG@10", "HitRate@10", "Recall@10", "MRR@10")
# Result languages per model: {model: {(question text, item_id): language of the item's best chunk, "" if unknown}}.
ResultLangs = dict[str, dict[tuple[str, str], str]]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Score search against a golden set of questions.")
    parser.add_argument("golden", help="golden set CSV: id, type, lang, query, expect_ch")
    parser.add_argument("--out", required=True, help="folder for results; a new folder is made inside it per run")
    parser.add_argument("--models-dir", default=os.getenv("SEARCH_MODELS_DIR"),
                        help="folder with one folder per model (default: SEARCH_MODELS_DIR)")
    parser.add_argument("--models", nargs="+", choices=sorted(PROFILES),
                        help="models to score (default: every ready model)")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS),
                        help="kinds of content to search (default: video pdf); such as --kinds pdf to compare models "
                             "that have only PDF collections")
    parser.add_argument("--top-k", type=int, default=10, help="results kept per question and kind (default 10)")
    parser.add_argument("--store", choices=sorted(STORES), default=DEFAULT_STORE,
                        help=f"vector database (default: {DEFAULT_STORE})")
    parser.add_argument("--url", default=None,
                        help="address of the database, or its folder (default: the store's own: QDRANT_URL for "
                             f"qdrant, {STORES_DIR}/<store> for the others)")
    parser.add_argument("--cutoff", action="append", default=[], metavar="MODEL[:LANG]=SCORE",
                        help="cutoff to test instead of the model's own, for this run only; repeat it, such as "
                             "--cutoff e5-small=0.84 --cutoff e5-small:ne=0.82 --cutoff mpnet=0.35")
    parser.add_argument("--labels", help="reviewed relevance labels (JSONL, docs/golden-eval.md); adds ranking metrics")
    parser.add_argument("--labels-sha256", help="the hash the labels were frozen with; a changed file is refused")
    parser.add_argument("--reference", help="model the others are compared with (default: the first model)")
    parser.add_argument("--regex-baseline", action="store_true",
                        help="also run Looma's current title search (read-only, local looma-db) as Baseline 0")
    parser.add_argument("--mongo-uri", default=os.getenv("MONGO_URI") or DEFAULT_MONGO_URI,
                        help="MongoDB for --regex-baseline (default: MONGO_URI or the local looma-db)")
    parser.add_argument("--mongo-db", default="looma", help="database for --regex-baseline (default: looma)")
    args = parser.parse_args(argv)
    args.kinds = tuple(kind for kind in KINDS if kind in args.kinds)  # fixed order, no repeats
    try:
        args.cutoffs = parse_cutoffs(args.cutoff)
    except ValueError as error:
        parser.error(str(error))
    if not args.models_dir:
        parser.error("give --models-dir or set SEARCH_MODELS_DIR")
    if args.top_k < 3:
        parser.error("--top-k must be at least 3")
    if args.labels_sha256 and not args.labels:
        parser.error("--labels-sha256 needs --labels")
    if args.reference and args.reference not in PROFILES:
        parser.error(f"--reference must be one of {', '.join(sorted(PROFILES))}")
    set_store_url(parser, args)
    return args


def parse_cutoffs(values: list[str]) -> dict[tuple[str, str | None], float]:
    """--cutoff values as {(model, lang or None): score}. Raises ValueError naming the bad one."""
    cutoffs = {}
    for value in values:
        key, _, number = value.partition("=")
        model, _, lang = key.partition(":")
        try:
            cut = float(number)
        except ValueError:
            raise ValueError(f"--cutoff {value}: need MODEL[:LANG]=SCORE") from None
        if model not in PROFILES or not -1 <= cut <= 1:
            raise ValueError(f"--cutoff {value}: need a known model ({', '.join(sorted(PROFILES))}) and a score "
                             "from -1 to 1")
        cutoffs[model, lang or None] = cut
    return cutoffs


class Cutoffs:
    """The cutoff of each model and question language: the model's own (embedding_profiles), unless --cutoff gives
    one. Only this run uses them; search and the profiles don't change."""

    def __init__(self, given: dict[tuple[str, str | None], float]):
        self.given = given

    def of(self, model: str, lang: str | None) -> float | None:
        """The cutoff for a model's questions in lang (None: the model's cutoff for any language).

        Returns None when the model has no cutoff yet (a candidate under test): every hit then counts as shown.
        """
        for key in ((model, lang), (model, None)):
            if key in self.given:
                return self.given[key]
        return PROFILES[model].min_score

    def label(self, model: str, langs: list[str]) -> str:
        """Such as "0.84 (ne 0.82)": the model's cutoff, then the languages that differ from it; "none" if not set."""
        base = self.of(model, None)
        others = [f"{lang} {cutoff_text(self.of(model, lang))}" for lang in langs if self.of(model, lang) != base]
        return cutoff_text(base) + (f" ({', '.join(others)})" if others else "")

    def keeps(self, hit: Hit) -> bool:
        """Whether a hit is at or above its cutoff. A model with no cutoff keeps every hit."""
        cutoff = self.of(hit.model, hit.query.lang)
        return cutoff is None or hit.score >= cutoff

    def shown(self, hits: list[Hit]) -> list[Hit]:
        """The hits at or above their cutoff. Score them with score(..., SHOW_ALL)."""
        return [hit for hit in hits if self.keeps(hit)]


def cutoff_text(cutoff: float | None) -> str:
    """A cutoff for the report: two decimals, or "none" for a model that has none yet."""
    return "none" if cutoff is None else f"{cutoff:.2f}"


SHOW_ALL = -1.0  # score() cutoff that keeps every hit given to it


def pct(rate: float | None) -> str:
    """A share as a percentage, or a dash when there was nothing to count."""
    return "–" if rate is None else f"{rate * 100:.0f}%"


def fraction(rate: float | None, total: int) -> str:
    """A share as 'count/total (percent)'."""
    return "–" if rate is None else f"{round(rate * total)}/{total} ({pct(rate)})"


def subset(hits: list[Hit], queries: list[Query], model: str, kind: str, lang: str | None = None,
           types: tuple[str, ...] = TYPES) -> tuple[list[Hit], list[Query]]:
    """The hits and questions of one model, kind and language (None: all) and question types."""
    chosen = [query for query in queries if (lang is None or query.lang == lang) and query.type in types]
    keys = {(query.id, query.lang) for query in chosen}
    return [hit for hit in hits if hit.model == model and hit.kind == kind
            and (hit.query.id, hit.query.lang) in keys], chosen


def top_scores(hits: list[Hit], queries: list[Query]) -> list[float]:
    """The best score of each question (questions with no result are left out)."""
    best: dict[tuple[str, str], float] = {}
    for hit in hits:
        key = (hit.query.id, hit.query.lang)
        best[key] = max(best.get(key, -1.0), hit.score)
    return [best[query.id, query.lang] for query in queries if (query.id, query.lang) in best]


def write_csv(path: str, rows: list[dict]) -> None:
    """Writes dict rows; the first row's keys are the header. Excel opens it as UTF-8 (BOM)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def chunk_lang(question_lang: str) -> str:
    """The language code chunks use for a question's language ("ne" questions match "np" chunks)."""
    return CHUNK_LANG.get(question_lang, question_lang)


def result_lang(langs: ResultLangs, hit: Hit) -> str:
    """The language of a result's best chunk, or "" when it is not known."""
    return langs.get(hit.model, {}).get((hit.query.query, hit.item_id), "")


def results_rows(hits: list[Hit], cutoffs: Cutoffs, langs: ResultLangs | None = None) -> list[dict]:
    """results.csv: every result of every question, before any cutoff, with the language of its best chunk."""
    langs = langs or {}
    return [{"model": hit.model, "kind": hit.kind, "id": hit.query.id, "type": hit.query.type, "lang": hit.query.lang,
             "query": hit.query.query, "rank": hit.rank, "score": f"{hit.score:.4f}",
             "shown_at_default": "yes" if cutoffs.keeps(hit) else "no", "match": hit.match,
             "title": hit.title, "ch_id": " ".join(hit.ch_id), "item_id": hit.item_id,
             "result_lang": result_lang(langs, hit)} for hit in hits]


def per_question_rows(hits: list[Hit], queries: list[Query], models: list[str], cutoffs: Cutoffs) -> list[dict]:
    """per_question.csv: one row per question and model, videos and PDFs together, at the model's default cutoff."""
    rows = []
    for query in queries:
        for model in models:
            ranked = sorted((hit for hit in hits if hit.model == model and hit.kind == ALL and hit.query == query),
                            key=lambda hit: hit.rank)
            shown = cutoffs.shown(ranked)
            top = ranked[0] if ranked else None
            if query.type == OFFTOPIC:
                verdict = "pass (rejected)" if not shown else "fail (shown)"
            elif not shown:
                verdict = "fail (nothing shown)"
            else:
                verdict = {"yes": "pass", "no": "fail (wrong chapter)", "unlabelled": "unknown (no chapter)"}[
                    shown[0].match]
            rows.append({"id": query.id, "type": query.type, "lang": query.lang, "query": query.query,
                         "model": model, "cutoff": cutoff_text(cutoffs.of(model, query.lang)), "verdict": verdict,
                         "shown": len(shown), "top_score": f"{top.score:.4f}" if top else "",
                         "top_kind": top.kind if top else "", "top_title": top.title if top else "",
                         "top_match": top.match if top else ""})
    return rows


def sweep_rows(hits: list[Hit], queries: list[Query], models: list[str], langs: list[str],
               kinds: tuple[str, ...] = KINDS) -> list[dict]:
    """sweep.csv: the rates at every cutoff, per model, kind searched and language ('all' = both)."""
    rows = []
    for model in models:
        for kind in (ALL, *kinds):
            for lang in (None, *langs):
                for row in sweep(*subset(hits, queries, model, kind, lang)):
                    rows.append({"model": model, "kind": kind, "lang": lang or "all", "cutoff": f"{row['cutoff']:.2f}",
                                 **{rate: "" if row[rate] is None else f"{row[rate]:.4f}" for rate in RATES},
                                 "on_topic": row["on_topic"], "off_topic": row["off_topic"],
                                 "results_shown": row["results_shown"]})
    return rows


def summary(hits: list[Hit], queries: list[Query], models: list[str], langs: list[str], cutoffs: Cutoffs,
            run: dict) -> str:
    """summary.md: the tables a person reads first."""
    lines = [f"# Golden set results: {run['golden']['name']}", "",
             f"Run {run['started']}. {len(queries)} questions ({', '.join(f'{lang} {sum(q.lang == lang for q in queries)}' for lang in langs)}), "
             f"top {run['top_k']} results kept per question; kinds searched: {', '.join(run.get('kinds', KINDS))}. Models and default cutoffs: "
             + ", ".join(f"{model} {cutoffs.label(model, langs)}" for model in models) + ". A language in brackets has "
             "its own cutoff." + (" Cutoffs given with --cutoff, for this test only: "
                                  + ", ".join(sorted(run["cutoff_args"])) + "." if run["cutoff_args"] else ""), "",
             "**How to read it.** *found*: on-topic questions that got at least one result above the cutoff. "
             "*top1 right / unlabelled / wrong*: the first result shown is from the expected chapter / has no "
             "chapter label (some videos), so it can't be judged / is from another chapter. *top3 right*: one of the "
             "first three is from the expected chapter. *rejected*: off-topic questions that got no result. "
             "*all* = videos and PDFs ranked together. A dash: nothing to count.", ""]

    lines += ["## 1. At each model's default cutoff", "",
              "| Model | Lang | Kind | found | top1 right | top1 unlabelled | top1 wrong | top3 right "
              "| rejected (off-topic) |", "|---|---|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            for kind in (ALL, *run.get("kinds", KINDS)):
                part = subset(hits, queries, model, kind, lang)
                rates = score(cutoffs.shown(part[0]), part[1], SHOW_ALL)
                on_topic = rates["on_topic"]
                lines.append(f"| {model} | {lang} | {kind} | {fraction(rates['found'], on_topic)} | "
                             f"{fraction(rates['top1'], on_topic)} | {fraction(rates['top1_unlabelled'], on_topic)} | "
                             f"{fraction(rates['top1_wrong'], on_topic)} | {fraction(rates['top3'], on_topic)} | "
                             f"{fraction(rates['rejected'], rates['off_topic'])} |")

    lines += ["", "## 2. By question type (videos and PDFs together, default cutoff)", "",
              "| Model | Lang | Type | found / rejected | top1 right | top1 unlabelled | top1 wrong | top3 right |",
              "|---|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            for kind_of in TYPES:
                hit_part, query_part = subset(hits, queries, model, ALL, lang, (kind_of,))
                rates = score(cutoffs.shown(hit_part), query_part, SHOW_ALL)
                if kind_of == OFFTOPIC:
                    lines.append(f"| {model} | {lang} | {kind_of} | {fraction(rates['rejected'], rates['off_topic'])}"
                                 " rejected | – | – | – | – |")
                else:
                    lines.append(f"| {model} | {lang} | {kind_of} | {fraction(rates['found'], rates['on_topic'])} "
                                 f"found | {fraction(rates['top1'], rates['on_topic'])} | "
                                 f"{fraction(rates['top1_unlabelled'], rates['on_topic'])} | "
                                 f"{fraction(rates['top1_wrong'], rates['on_topic'])} | "
                                 f"{fraction(rates['top3'], rates['on_topic'])} |")

    lines += ["", "## 3. Do the scores separate real questions from nonsense?", "",
              "Best score of each question (videos and PDFs together). A cutoff works cleanly only when the lowest "
              "on-topic score is above the highest off-topic score.", "",
              "| Model | Lang | on-topic lowest | on-topic median | off-topic median | off-topic highest | clean gap? |",
              "|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            hit_part, query_part = subset(hits, queries, model, ALL, lang)
            on = top_scores(hit_part, [query for query in query_part if query.type != OFFTOPIC])
            off = top_scores(hit_part, [query for query in query_part if query.type == OFFTOPIC])
            if not on or not off:
                continue
            gap = "yes" if min(on) > max(off) else f"no (overlap {max(off) - min(on):.3f})"
            lines.append(f"| {model} | {lang} | {min(on):.3f} | {statistics.median(on):.3f} | "
                         f"{statistics.median(off):.3f} | {max(off):.3f} | {gap} |")

    lines += ["", "## 4. Suggested cutoff", "",
              "The cutoff with the most *top1 right + rejected* (videos and PDFs together). Tied cutoffs are shown as "
              "a range. It is chosen on these same questions, so its rates are optimistic: choose it on development "
              "questions and report it on others. This is a starting point for a person to choose, not a decision; "
              "see sweep.csv for every cutoff.",
              "", "| Model | Lang | default | found / rejected at default | best range | found / rejected at best |",
              "|---|---|---|---|---|---|"]
    for model in models:
        for lang in (None, *langs):
            part = subset(hits, queries, model, ALL, lang)
            rows = sweep(*part)
            best = best_cutoff(rows)
            if best is None:
                continue
            low, high, _ = best
            now, at_best = score(cutoffs.shown(part[0]), part[1], SHOW_ALL), score(*part, low)
            label = cutoffs.label(model, langs) if lang is None else cutoff_text(cutoffs.of(model, lang))
            lines.append(f"| {model} | {lang or 'all'} | {label} | {pct(now['found'])} / "
                         f"{pct(now['rejected'])} | {low:.2f}–{high:.2f} | {pct(at_best['found'])} / "
                         f"{pct(at_best['rejected'])} |")

    lines += ["", "## Files", "",
              "- `per_question.csv`: one row per question and model, with pass / fail and the top result.",
              "- `results.csv`: every result kept, with its score, chapter match and language.",
              "- `sweep.csv`: the rates at every cutoff from 0.00 to 1.00, per model, kind and language.",
              "- `run.json`: what was used: golden set hash, models, database and collections, code commit.", ""]
    return "\n".join(lines)


class TimedRetriever:
    """A Retriever that records how long each search takes, in milliseconds (query embedding and database together),
    and the language of each result's best chunk.

    Search groups chunks by item, so a chapter's English and Nepali pages (or a video's two caption languages) come
    back as one item; the best chunk's language is the passage a person would see first.
    """

    def __init__(self, inner, times: list[float], langs: dict[tuple[str, str], str] | None = None):
        """Args: the retriever to wrap; the list each search time is appended to; the dict that gets
        {(question, item_id): best chunk's lang} ("" when the chunk has no lang)."""
        self._inner, self._times = inner, times
        self._langs = {} if langs is None else langs

    def search(self, question: str, filters: SearchFilters = SearchFilters(), min_score: float | None = None,
               items: int | None = None):
        """See appai.common.retrieval.Retriever."""
        start = time.perf_counter()
        try:
            results = self._inner.search(question, filters, min_score, items)
        finally:
            self._times.append((time.perf_counter() - start) * 1000)
        for result in results:
            best = result.chunks[0].metadata if result.chunks else {}
            self._langs[question, result.item_id] = best.get("lang") or ""
        return results


def percentile(values: list[float], share: float) -> float:
    """Nearest-rank percentile, such as share 0.95 for p95. With few values p95 is close to the slowest one."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def model_rankings(hits: list[Hit], model: str) -> dict[tuple[str, str], list[str]]:
    """Item ids of each question, best first, videos and PDFs together, before any cutoff."""
    ranked: dict[tuple[str, str], list[str]] = {}
    for hit in sorted((hit for hit in hits if hit.model == model and hit.kind == ALL), key=lambda hit: hit.rank):
        ranked.setdefault((hit.query.id, hit.query.lang), []).append(hit.item_id)
    return ranked


def regex_rankings(collection, queries: list[Query], top_k: int,
                   times: list[float]) -> tuple[dict[tuple[str, str], list[str]], dict[str, str]]:
    """Baseline 0: Looma's title search for each question, in Looma's order (by title). Returns rankings and titles."""
    ranked, titles = {}, {}
    for query in queries:
        start = time.perf_counter()
        found = regex_search(collection, query.query, limit=top_k)
        times.append((time.perf_counter() - start) * 1000)
        ranked[query.id, query.lang] = [hit.item_id for hit in found]
        titles.update({hit.item_id: hit.title for hit in found})
    return ranked, titles


def query_metrics(ranked: list[str], grades: dict[str, int]) -> dict:
    """The ranking metrics of one answerable question."""
    return {"ndcg@10": rank_metrics.ndcg_at_k(ranked, grades, 10),
            "recall@5": rank_metrics.recall_at_k(ranked, grades, 5),
            "recall@10": rank_metrics.recall_at_k(ranked, grades, 10),
            "mrr@10": rank_metrics.reciprocal_rank(ranked, grades, 10),
            "success@1": rank_metrics.success_at_k(ranked, grades, 1),
            "unjudged@10": rank_metrics.unjudged_at_k(ranked, grades, 10),
            "hitrate@5": rank_metrics.success_at_k(ranked, grades, 5),
            "hitrate@10": rank_metrics.success_at_k(ranked, grades, 10),
            "precision@5": rank_metrics.precision_at_k(ranked, grades, 5),
            "precision@10": rank_metrics.precision_at_k(ranked, grades, 10),
            "f1@5": rank_metrics.f1_at_k(ranked, grades, 5),
            "f1@10": rank_metrics.f1_at_k(ranked, grades, 10)}


def labelled_rows(systems: dict[str, dict[tuple[str, str], list[str]]], queries: list[Query], labels: Labels,
                  titles: dict[str, str], langs: ResultLangs | None = None) -> list[dict]:
    """labelled_per_query.jsonl: one row per system and question, with its expected chapter ("" for off-topic) and
    its first ten results with their grades and languages ("" when not known, such as Baseline 0's).
    Metrics are added for answerable questions only; for the others no relevant result exists."""
    langs = langs or {}
    rows = []
    for system, ranked in systems.items():
        for query in queries:
            label = labels.queries[query.id, query.lang]
            ranking = ranked.get((query.id, query.lang), [])
            row = {"system": system, "id": query.id, "lang": query.lang, "type": query.type, "query": query.query,
                   "chapter": query.expect_ch, "answer": label.answer,
                   "top": [{"rank": rank, "item_id": item, "title": titles.get(item, ""),
                            "grade": label.grades.get(item), "lang": langs.get(system, {}).get((query.query, item), "")}
                           for rank, item in enumerate(ranking[:10], start=1)]}
            if label.answer == ANSWERABLE:
                row.update(query_metrics(ranking, label.grades))
            rows.append(row)
    return rows


def mean(values: list[float]) -> float | None:
    """Mean, or None for an empty list."""
    return sum(values) / len(values) if values else None


def retrieval_table(answerable: list[dict], systems: list[str], langs: list[str]) -> list[str]:
    """summary.md section 5, retrieval metrics: HitRate, Precision, Recall and F1 at 5 and 10.

    Each cell is the mean over the answerable questions of that row, with a 95% bootstrap interval, so no single mean
    is read as exact. Off-topic questions have no relevant item and are left out (their rejection is in sections 1 and 3).

    Args:
        answerable: labelled rows of answerable questions only (labelled_rows output, filtered).
        systems: system names in report order.
        langs: languages in report order.

    Returns:
        Markdown lines, starting with a blank line and the subsection heading.
    """
    def cell(values: list[float]) -> str:
        if not values:
            return "–"
        average, low, high = rank_metrics.mean_ci(values)
        return f"{average:.3f} [{low:.3f}, {high:.3f}]"

    lines = ["", "### Retrieval metrics at K=5 and K=10", "",
             "Answerable questions only. Each cell is the mean over the questions of the row, with its 95% bootstrap "
             "interval in brackets (10,000 resamples, seed 0). HitRate@K: share of questions with a relevant result in "
             "the first K. Precision@K: relevant results in the first K divided by K (capped when a question has fewer "
             "than K relevant items). Recall@K: relevant results in the first K divided by all relevant items of the "
             "question. F1@K: 2PR / (P + R) per question, 0 when both are 0, then averaged.", "",
             "| System | Lang | Type | n | " + " | ".join(RETRIEVAL_HEADERS) + " |",
             "|---|---|---|---|" + "---|" * len(RETRIEVAL_HEADERS)]
    for system in systems:
        for lang in langs:
            for kind_of in (*[t for t in TYPES if t != OFFTOPIC], "all"):
                part = [row for row in answerable if row["system"] == system and row["lang"] == lang
                        and kind_of in ("all", row["type"])]
                if not part:
                    continue
                cells = [cell([row[name] for row in part if row[name] is not None]) for name in RETRIEVAL_METRICS]
                lines.append(f"| {system} | {lang} | {kind_of} | {len(part)} | {' | '.join(cells)} |")
    return lines


def interval(values: list[float]) -> str:
    """A mean with its 95% bootstrap interval, such as "0.712 [0.640, 0.781]"; a dash for no values."""
    if not values:
        return "–"
    average, low, high = rank_metrics.mean_ci(values)
    return f"{average:.3f} [{low:.3f}, {high:.3f}]"


def chapter_table(answerable: list[dict], systems: list[str], langs: list[str]) -> list[str]:
    """summary.md section 5, by expected chapter: nDCG@10, HitRate@10, Recall@10 and MRR@10 per chapter.

    A model can do well on one chapter and badly on another (an English Science chapter and a Nepali-only Social
    Studies chapter); one mean over both would hide that.

    Args:
        answerable: labelled rows of answerable questions only, each with its "chapter".
        systems: system names in report order.
        langs: languages in report order.

    Returns:
        Markdown lines, starting with a blank line and the subsection heading.
    """
    lines = ["", "### By expected chapter", "",
             "Answerable questions only, videos and PDFs together. Each cell is the mean with its 95% bootstrap "
             "interval (10,000 resamples, seed 0).", "",
             "| System | Lang | Chapter | n | " + " | ".join(CHAPTER_HEADERS) + " |",
             "|---|---|---|---|" + "---|" * len(CHAPTER_HEADERS)]
    for system in systems:
        for lang in langs:
            part = [row for row in answerable if row["system"] == system and row["lang"] == lang]
            for chapter in sorted({row.get("chapter", "") for row in part}):
                rows = [row for row in part if row.get("chapter", "") == chapter]
                cells = [interval([row[name] for row in rows if row.get(name) is not None]) for name in CHAPTER_METRICS]
                lines.append(f"| {system} | {lang} | {chapter or '–'} | {len(rows)} | {' | '.join(cells)} |")
    return lines


def language_section(hits: list[Hit], queries: list[Query], models: list[str], langs: list[str],
                     result_langs: ResultLangs) -> list[str]:
    """summary.md section 6: how many results are in the question's language.

    Counts the first top-k results of each question (videos and PDFs together, before any cutoff), all question
    types. Results whose language is not known are counted apart and left out of the share. A result in the other
    language can still be right (a Nepali question answered by the English pages of its chapter); this is a
    description of the ranking, not a pass mark.

    Args:
        hits: every hit of the run.
        queries: the golden set.
        models: model names in report order.
        langs: question languages in report order.
        result_langs: language of each result per model (TimedRetriever).

    Returns:
        Markdown lines, starting with a blank line and the section heading.
    """
    lines = ["", "## 6. Language of the results", "",
             "Language of each result's best chunk (a chapter's English and Nepali pages are one item). *same "
             "language*: results in the question's language, of those with a known language. *first result*: "
             "questions whose first result is in their language. Before any cutoff, videos and PDFs together, all "
             "question types.", "",
             "| Model | Lang | questions | results | same language | first result in its language | unknown language |",
             "|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            part, chosen = subset(hits, queries, model, ALL, lang)
            if not chosen:
                continue
            wanted = chunk_lang(lang)
            found = [result_lang(result_langs, hit) for hit in part]
            known = [value for value in found if value]
            firsts = [result_lang(result_langs, hit) for hit in part if hit.rank == 1]
            firsts = [value for value in firsts if value]
            same = sum(value == wanted for value in known) / len(known) if known else None
            first = sum(value == wanted for value in firsts) / len(firsts) if firsts else None
            lines.append(f"| {model} | {lang} | {len(chosen)} | {len(part)} | {fraction(same, len(known))} | "
                         f"{fraction(first, len(firsts))} | {len(found) - len(known)} |")
    return lines


def labelled_section(rows: list[dict], systems: list[str], reference: str, langs: list[str], labels: Labels) -> list[str]:
    """summary.md section 5: ranking quality against the reviewed labels, the paired comparison and the worst
    questions."""
    answerable = [row for row in rows if row["answer"] == ANSWERABLE]

    def fmt(value: float | None) -> str:
        return "–" if value is None else f"{value:.3f}"

    lines = ["", "## 5. Against reviewed labels", "",
             f"Labels `{os.path.basename(labels.path)}`, sha256 `{labels.sha256}`. Rankings are taken before any "
             "cutoff, videos and PDFs together, and only answerable questions are scored. Grade 2 answers the "
             "question, 1 is related; nDCG@10 uses both, the other metrics count grade 1 or 2 as relevant. "
             "*unjudged*: results with no label, counted as not relevant (a high count makes the row unreliable).", "",
             "| System | Lang | Type | n | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Success@1 | unjudged in top 10 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for system in systems:
        for lang in langs:
            for kind_of in (*[t for t in TYPES if t != OFFTOPIC], "all"):
                part = [row for row in answerable if row["system"] == system and row["lang"] == lang
                        and kind_of in ("all", row["type"])]
                if not part:
                    continue
                means = [fmt(mean([row[name] for row in part if row[name] is not None])) for name in LABELLED_METRICS]
                lines.append(f"| {system} | {lang} | {kind_of} | {len(part)} | {' | '.join(means)} | "
                             f"{sum(row['unjudged@10'] for row in part)} |")

    lines += retrieval_table(answerable, systems, langs)
    lines += chapter_table(answerable, systems, langs)

    lines += ["", f"### Compared with {reference} (nDCG@10, answerable questions)", "",
              "Paired over the same questions. The interval is a 95% bootstrap interval of the mean difference "
              "(10,000 resamples, seed 0); when it contains 0, no difference is shown at this sample size.", "",
              "| System | Lang | n | mean difference | 95% interval | higher / lower / tied | sign test p | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for system in systems:
        if system == reference:
            continue
        for lang in langs:
            ours = {row["id"]: row["ndcg@10"] for row in answerable if row["system"] == system and row["lang"] == lang}
            theirs = {row["id"]: row["ndcg@10"] for row in answerable
                      if row["system"] == reference and row["lang"] == lang}
            ids = sorted(set(ours) & set(theirs))
            if not ids:
                continue
            a, b = [ours[i] for i in ids], [theirs[i] for i in ids]
            diff, low, high = rank_metrics.paired_bootstrap_ci(a, b)
            higher, lower, tied, p = rank_metrics.sign_test(a, b)
            verdict = "higher" if low > 0 else "lower" if high < 0 else "no difference shown"
            lines.append(f"| {system} | {lang} | {len(ids)} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] | "
                         f"{higher} / {lower} / {tied} | {p:.3f} | {verdict} |")

    lines += ["", f"### {WORST} worst questions per system (nDCG@10)", "",
              "| System | Question | nDCG@10 | first three results (grade) |", "|---|---|---|---|"]
    for system in systems:
        part = sorted((row for row in answerable if row["system"] == system), key=lambda row: (row["ndcg@10"], row["id"]))
        for row in part[:WORST]:
            first = "; ".join(f"{hit['title'] or hit['item_id']} ({'unjudged' if hit['grade'] is None else hit['grade']})"
                              for hit in row["top"][:3]) or "nothing returned"
            lines.append(f"| {system} | {row['id']} {row['lang']}: {row['query']} | {fmt(row['ndcg@10'])} | {first} |")
    return lines


def latency_section(times: dict[str, list[float]]) -> list[str]:
    """summary.md section 7: search time per system. Dev-machine numbers, not Box numbers."""
    lines = ["", "## 7. Search time (this machine: not Box numbers)", "",
             "One model search embeds the question and queries one kind (videos or PDFs); one regex search is one "
             "MongoDB query. With fewer than 100 searches, p95 is close to the slowest one.", "",
             "| System | searches | p50 ms | p95 ms |", "|---|---|---|---|"]
    for system, values in times.items():
        if values:
            lines.append(f"| {system} | {len(values)} | {percentile(values, 0.5):.1f} | {percentile(values, 0.95):.1f} |")
    return lines


CHECKSUMS = "checksums.sha256"


def write_checksums(out: str) -> None:
    """checksums.sha256: the sha256 of every other file in the run folder (`sha256sum -c` format)."""
    lines = []
    for name in sorted(os.listdir(out)):
        if name == CHECKSUMS:
            continue
        with open(os.path.join(out, name), "rb") as file:
            lines.append(f"{hashlib.sha256(file.read()).hexdigest()}  {name}\n")
    with open(os.path.join(out, CHECKSUMS), "w", encoding="utf-8") as file:
        file.writelines(lines)


def code_commit() -> str:
    """The commit of this code, with -dirty when it has uncommitted changes; 'unknown' outside git."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=here, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True).stdout
        return commit + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def url_without_secrets(url: str) -> str:
    """Only the scheme, host and port of a database address: the rest can hold a user name, a password or a key.
    The folder of a database without a server is kept as it is."""
    if os.path.isdir(url):
        return url
    parts = urlsplit(url if "://" in url else f"//{url}")
    host = parts.netloc.rpartition("@")[2]
    return f"{parts.scheme}://{host}" if parts.scheme else host


def scorable_profiles(store: VectorStore, models_dir: str, kinds: tuple[str, ...] = KINDS) -> list[Profile]:
    """The models this evaluation can score, in PROFILES order: all pinned files in <models_dir>/<name> and a
    stored collection for at least one of the kinds.

    Unlike retrieval.ready_profiles(), a cutoff is not needed: candidate models are scored here before one is chosen,
    and run_queries() asks every search for all hits anyway. File hashes are checked when the model is loaded.
    """
    stored = store.collections()
    return [profile for profile in PROFILES.values()
            if all(os.path.isfile(os.path.join(models_dir, profile.name, name)) for name in profile.files)
            and any(collection_name(kind, profile) in stored for kind in kinds)]


def run(args: argparse.Namespace) -> int:
    """Searches, scores and writes the folder; returns the exit code."""
    queries = load_golden(args.golden)
    # Labels are checked before any search, so a refused file costs nothing.
    labels = load_labels(args.labels, queries, args.labels_sha256) if args.labels else None
    store = open_store(args.store, args.url, TIMEOUT)
    ready = [profile.name for profile in scorable_profiles(store, args.models_dir, args.kinds)]
    models = args.models or ready
    not_ready = [model for model in models if model not in ready]
    if not_ready or not models:
        raise ValueError(f"not ready: {', '.join(not_ready) or 'no model'}; each needs its files in "
                         f"{args.models_dir}/<model> and its chunks in {args.store}")
    reference = args.reference or models[0]
    if reference not in models:
        raise ValueError(f"--reference {reference} is not among the models scored ({', '.join(models)})")
    langs = sorted({query.lang for query in queries})
    cutoffs = Cutoffs(args.cutoffs)
    started = datetime.now(timezone.utc).astimezone()
    with open(args.golden, "rb") as file:
        golden_sha = hashlib.sha256(file.read()).hexdigest()
    name = os.path.splitext(os.path.basename(args.golden))[0]
    out = os.path.join(args.out, f"{started:%Y-%m-%d_%H%M%S}_{name}")
    os.makedirs(out)  # a new folder each run: never overwrite earlier results

    hits = []
    collections = {}
    times: dict[str, list[float]] = {}
    result_langs: ResultLangs = {}
    systems: dict[str, dict[tuple[str, str], list[str]]] = {}
    titles: dict[str, str] = {}
    regex_info = None
    if args.regex_baseline:
        mongo = MongoClient(args.mongo_uri, serverSelectionTimeoutMS=5000)
        try:
            activities = mongo[args.mongo_db]["activities"]
            times[REGEX] = []
            systems[REGEX], titles = regex_rankings(activities, queries, args.top_k, times[REGEX])
            # The URI is not recorded: it could carry a password.
            regex_info = {"mongo_db": args.mongo_db, "activities": activities.estimated_document_count(),
                          "source": "Looma-II looma-database-utilities.php:1022-1121 (default search form)"}
        finally:
            mongo.close()
    for model in models:
        logger.warning("searching %d questions with %s", len(queries), model)
        retrievers = build_retrievers(store, args.kinds, PROFILES[model], os.path.join(args.models_dir, model),
                                      min_score=SHOW_ALL, chunks_per_item=1)
        stored = store.collections()
        times[model], result_langs[model] = [], {}
        retrievers = {kind: TimedRetriever(retriever, times[model], result_langs[model])
                      for kind, retriever in retrievers.items()
                      if kind in args.kinds and collection_name(kind, PROFILES[model]) in stored}
        for kind in retrievers:
            name_in_store = collection_name(kind, PROFILES[model])
            collections[name_in_store] = store.count(name_in_store)
        hits += run_queries(model, retrievers, queries, args.top_k)

    run_info = {"started": started.isoformat(timespec="seconds"), "code_commit": code_commit(), "top_k": args.top_k, "kinds": list(args.kinds),
                "golden": {"name": name, "file": os.path.abspath(args.golden), "sha256": golden_sha,
                           "questions": len(queries)},
                "models": {model: {"repo": PROFILES[model].repo, "revision": PROFILES[model].revision,
                                   "profile_cutoff": PROFILES[model].min_score,
                                   "cutoff_by_lang": {lang: cutoffs.of(model, lang) for lang in langs}} for model in models},
                "store": {"name": args.store, "url": url_without_secrets(args.url), "collections": collections},
                "cutoff_args": args.cutoff,
                "labels": {"file": os.path.abspath(labels.path), "sha256": labels.sha256,
                           "frozen_sha256_given": bool(args.labels_sha256)} if labels else None,
                "reference": reference, "regex_baseline": regex_info,
                "latency_ms": {system: {"searches": len(values), "p50": round(percentile(values, 0.5), 2),
                                        "p95": round(percentile(values, 0.95), 2)}
                               for system, values in times.items() if values},
                "latency_note": "this machine, not Box numbers"}
    write_csv(os.path.join(out, "results.csv"), results_rows(hits, cutoffs, result_langs))
    write_csv(os.path.join(out, "per_question.csv"), per_question_rows(hits, queries, models, cutoffs))
    write_csv(os.path.join(out, "sweep.csv"), sweep_rows(hits, queries, models, langs, args.kinds))
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as file:
        json.dump(run_info, file, indent=1, ensure_ascii=False)
    text = summary(hits, queries, models, langs, cutoffs, run_info)
    if labels:
        systems = {**{model: model_rankings(hits, model) for model in models}, **systems}
        titles.update({hit.item_id: hit.title for hit in hits})
        rows = labelled_rows(systems, queries, labels, titles, result_langs)
        with open(os.path.join(out, "labelled_per_query.jsonl"), "w", encoding="utf-8") as file:
            file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        text += "\n".join(labelled_section(rows, list(systems), reference, langs, labels)) + "\n"
    elif REGEX in systems:
        regex_rows = [{"id": query.id, "lang": query.lang, "query": query.query, "rank": rank, "item_id": item,
                       "title": titles.get(item, "")}
                      for query in queries for rank, item in enumerate(systems[REGEX][query.id, query.lang], start=1)]
        if regex_rows:
            write_csv(os.path.join(out, "regex_results.csv"), regex_rows)
        else:  # no question matched any title: header only
            with open(os.path.join(out, "regex_results.csv"), "w", encoding="utf-8-sig") as file:
                file.write("id,lang,query,rank,item_id,title\n")
    text += "\n".join(language_section(hits, queries, models, langs, result_langs)) + "\n"
    text += "\n".join(latency_section(times)) + "\n"
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as file:
        file.write(text)
    write_checksums(out)
    print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    store_errors = store_class(args.store).errors
    try:
        return run(args)
    except RetrievalError as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, ImportError, PyMongoError, *store_errors) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
