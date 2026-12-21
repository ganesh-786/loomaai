"""Six checks of search per embedding model: MRR, nDCG, Precision, no-answer handling, robustness and consistency.

What: commands for the six-checks experiment (docs/experiments/2026-12-09-six-checks-corpus-v2.md):
    typos          writes the seeded typo variants of every answerable golden question (a draft to review)
    search         searches the golden set and its reviewed variants with each model; writes rankings.jsonl
    score          scores rankings against labels: MRR@10, nDCG@10, Precision@5, no-answer handling (cutoff chosen on
                   dev, rates on test), robustness per variant type; adds consistency results; writes summary.md
    compare        consistency C1/C2: the top 10 of two searches of the same questions
    embed-queries  query vectors with a small ONNX embedder (tokenizers + onnxruntime only), so the ARM search image
                   can run it; --check-repo proves it bit-identical to the repository's embedder first
    exact          consistency C3/C4: exact cosine search over the stored vectors, against a search or against query
                   vectors from another machine
    reembed        consistency C5: re-embeds seeded stored chunks and compares them with the stored vectors
Why: ranking quality alone does not make search usable in a classroom; the gates for all six are fixed in the
experiment record before any run, and every pass or fail here is computed, not written by hand.
How:
    python -m appai.cli.eval_trust typos eval/golden/golden-v2.csv --out <variants draft.csv>
    python -m appai.cli.eval_trust search <golden.csv> --variants <v.csv> --variants-sha256 <h> --models-dir <dir>
        --models e5-small ... --url <qdrant> --out <folder> [--tag repeat-1]
    python -m appai.cli.eval_trust score <golden.csv> --variants <v.csv> --variants-sha256 <h> --labels <l.jsonl>
        --labels-sha256 <h> --searches <search folder>... [--consistency <check.json>...] --out <folder>
    python -m appai.cli.eval_trust compare <search A> <search B> --check C1 --out <c1.json>
    python -m appai.cli.eval_trust embed-queries <golden.csv> --model <m> --models-dir <dir> --out <q.npz> [--check-repo]
    python -m appai.cli.eval_trust exact --model <m> --queries <q.npz> --vectors <run>... (--against-search <folder> |
        --against-queries <q2.npz>) --check C3|C4 --out <c.json>
    python -m appai.cli.eval_trust reembed --model <m> --models-dir <dir> --vectors <run> --out <c5.json>
Inputs: golden set CSV, variants CSV (id, group, lang, variant, query, review, reviewer, note), labels JSONL, model
folders, Qdrant, embedding runs. Outputs: new files and folders only; an existing output is never overwritten.
Side effects: reads files and Qdrant; writes only the outputs named. No downloads, no Mongo.
Exit codes: 0 done; 1 a check of the inputs failed (such as an unreviewed variant or a vector mismatch); 2 a setting
or file is wrong, or a service can't be reached.
"""

import os

# Set before any model library is imported: a missing model must fail, not be downloaded.
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import csv
import hashlib
import json
import logging
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from ..common import rank_metrics
from ..common import trust_checks as tc
from ..common.embedding_profiles import CLS, ONNX, PROFILES, SENTENCE, Profile, verify_model

logger = logging.getLogger(__name__)

TOP_K = 10
VARIANT_TYPES = ("typo", "keywords", "casual")
OTHER_LANGUAGE = "other_language"
ROBUSTNESS_TYPES = (*VARIANT_TYPES, OTHER_LANGUAGE)
VARIANT_COLUMNS = ("id", "group", "lang", "variant", "query", "review", "reviewer", "note")
REVIEW_OK, REVIEW_DROP = "ok", "drop"
OFFTOPIC = "offtopic"
# Gates, fixed in the experiment record (section 4) before any run.
GATE_UNJUDGED_AT_5 = 0.20      # a ranking row with more unjudged top-5 results is marked unreliable
GATE_FALSE_SHOW = 0.20
GATE_FALSE_SILENCE = 0.20
GATE_MAX_DROP = 0.10
GATE_ALL_HIT = 0.70
GATE_IDENTICAL = {"C1": 1.0, "C2": 1.0, "C3": 0.95, "C4": 1.0}
GATE_ARM_COSINE = 0.999
REEMBED_CHUNKS = 200
LABELS_NOTE = "labels: chapter stand-ins, not reviewed"


class CheckFailed(Exception):
    """An input check failed (exit code 1)."""


@dataclass(frozen=True)
class Variant:
    """One reviewed variant of an answerable golden question."""

    id: str
    group: str     # the golden question's id
    lang: str
    variant: str   # typo, keywords or casual
    query: str


def key(question_id: str, lang: str) -> str:
    """The text key of a question in the output files."""
    return f"{question_id}|{lang}"


def sha256_of(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def code_commit() -> str:
    """This code's commit (-dirty with uncommitted changes); else CODE_COMMIT from the environment, marked "given"
    (containers mount the code without its git folder); else "unknown"."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=here, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True).stdout
        return commit + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        given = os.environ.get("CODE_COMMIT", "").strip()
        return f"{given} (given)" if given else "unknown"


def new_file(path: str) -> None:
    """Refuses to overwrite an earlier output."""
    if os.path.exists(path):
        raise ValueError(f"{path} exists; outputs are never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def write_json(path: str, data) -> None:
    new_file(path)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=1, ensure_ascii=False)


def read_questions(path: str) -> list[tuple[str, str, str]]:
    """(id, lang, query) of every row of a golden or variants CSV; the light reader embed-queries needs."""
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows or not {"id", "lang", "query"} <= set(rows[0]):
        raise ValueError(f"{path}: needs columns id, lang, query and at least one row")
    return [(row["id"].strip(), row["lang"].strip(), row["query"].strip()) for row in rows]


def load_variants(path: str, golden: list, expected_sha256: str | None) -> tuple[list[Variant], int, str]:
    """Reads and checks the variants file against the golden set.

    Args:
        path: the variants CSV.
        golden: the golden set (golden_eval.load_golden()).
        expected_sha256: the hash recorded when the variants were frozen after review; None skips the check.

    Returns:
        (variants marked ok, number marked drop, the file's sha256).

    Raises:
        ValueError: the file differs from the frozen hash, or a row is malformed.
        CheckFailed: a row is not reviewed (review empty or "fix").
    """
    sha = sha256_of(path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"{path} has sha256 {sha[:12]}…, not the frozen {expected_sha256[:12]}…")
    originals = {(query.id, query.lang): query for query in golden if query.type != OFFTOPIC}
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(VARIANT_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        variants, dropped, seen, unreviewed = [], 0, set(), []
        for line, row in enumerate(reader, start=2):
            row = {name: (row[name] or "").strip() for name in VARIANT_COLUMNS}
            where = f"{path} line {line}"
            if row["variant"] not in VARIANT_TYPES:
                raise ValueError(f"{where}: variant {row['variant']!r} is not one of {', '.join(VARIANT_TYPES)}")
            original = originals.get((row["group"], row["lang"]))
            if original is None:
                raise ValueError(f"{where}: {row['group']} {row['lang']} is not an answerable golden question")
            if not row["id"] or not row["query"]:
                raise ValueError(f"{where}: id and query are required")
            if (row["id"], row["lang"]) in seen or (row["group"], row["lang"], row["variant"]) in seen:
                raise ValueError(f"{where}: {row['id']} {row['lang']} or its group and type is there twice")
            if row["query"].casefold() == original.query.casefold():
                raise ValueError(f"{where}: the variant is the original question")
            seen |= {(row["id"], row["lang"]), (row["group"], row["lang"], row["variant"])}
            if row["review"] == REVIEW_DROP:
                dropped += 1
            elif row["review"] == REVIEW_OK:
                variants.append(Variant(row["id"], row["group"], row["lang"], row["variant"], row["query"]))
            else:
                unreviewed.append(f"line {line} ({row['review'] or 'empty'})")
    if unreviewed:
        raise CheckFailed(f"{path}: {len(unreviewed)} rows are not reviewed (review must be ok or drop): "
                          f"{', '.join(unreviewed[:10])}{' …' if len(unreviewed) > 10 else ''}")
    return variants, dropped, sha


def variant_queries(variants: list[Variant], golden: list) -> list:
    """The variants as golden_eval Query objects, with their original's type and expected chapter."""
    from ..common.golden_eval import Query

    originals = {(query.id, query.lang): query for query in golden}
    return [Query(variant.id, originals[variant.group, variant.lang].type, variant.lang, variant.query,
                  originals[variant.group, variant.lang].expect_ch) for variant in variants]


# --- typos ---------------------------------------------------------------------------------------------------------

def cmd_typos(args: argparse.Namespace) -> int:
    from ..common.golden_eval import load_golden

    rows = [{"id": f"{query.id}-typo", "group": query.id, "lang": query.lang, "variant": "typo",
             "query": tc.make_typo(query.query, query.lang, query.id), "review": "", "reviewer": "",
             "note": "seeded typo rule"}
            for query in load_golden(args.golden) if query.type != OFFTOPIC]
    new_file(args.out)
    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=VARIANT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} typo rows -> {args.out}")
    return 0


# --- search --------------------------------------------------------------------------------------------------------

def cmd_search(args: argparse.Namespace) -> int:
    from qdrant_client import QdrantClient

    from ..common.chunk_index import collection_name
    from ..common.chunk_sources import PDF, VIDEO
    from ..common.golden_eval import ALL, load_golden, run_queries
    from ..common.retrieval import build_retrievers
    from .eval_golden import TimedRetriever, percentile, write_checksums
    from .index_chunks import TIMEOUT

    golden = load_golden(args.golden)
    variants, dropped, variants_sha = load_variants(args.variants, golden, args.variants_sha256)
    queries = golden + variant_queries(variants, golden)
    client = QdrantClient(url=args.url, timeout=TIMEOUT)
    started = datetime.now(timezone.utc).astimezone()
    out = os.path.join(args.out, f"{started:%Y-%m-%d_%H%M%S}_search{('_' + args.tag) if args.tag else ''}")
    os.makedirs(out)
    rows, collections, latency = [], {}, {}
    for model in args.models:
        profile = PROFILES[model]
        logger.warning("searching %d questions with %s", len(queries), model)
        retrievers = build_retrievers(client, (VIDEO, PDF), profile, os.path.join(args.models_dir, model),
                                      min_score=-1.0, chunks_per_item=1)
        times: list[float] = []
        retrievers = {kind: TimedRetriever(retriever, times) for kind, retriever in retrievers.items()}
        for kind in (VIDEO, PDF):
            name = collection_name(kind, profile)
            collections[name] = client.get_collection(name).points_count
        ranked: dict[str, list] = {}
        for hit in sorted((hit for hit in run_queries(model, retrievers, queries, TOP_K) if hit.kind == ALL),
                          key=lambda hit: hit.rank):
            ranked.setdefault(key(hit.query.id, hit.query.lang), []).append([hit.item_id, hit.score])
        rows += [{"model": model, "key": question, "items": items} for question, items in ranked.items()]
        latency[model] = {"searches": len(times), "p50": round(percentile(times, 0.5), 2),
                          "p95": round(percentile(times, 0.95), 2)}
    with open(os.path.join(out, "rankings.jsonl"), "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    run_info = {"started": started.isoformat(timespec="seconds"), "code_commit": code_commit(), "tag": args.tag,
                "golden": {"file": os.path.abspath(args.golden), "sha256": sha256_of(args.golden),
                           "questions": len(golden)},
                "variants": {"file": os.path.abspath(args.variants), "sha256": variants_sha, "used": len(variants),
                             "dropped": dropped},
                "models": {model: {"repo": PROFILES[model].repo, "revision": PROFILES[model].revision}
                           for model in args.models},
                "qdrant": {"url": args.url, "collections": collections}, "top_k": TOP_K,
                "latency_ms": latency, "latency_note": "this machine, not Box numbers"}
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as file:
        json.dump(run_info, file, indent=1, ensure_ascii=False)
    write_checksums(out)
    print(out)
    return 0


def read_rankings(folder: str) -> dict[str, dict[str, list[tuple[str, float]]]]:
    """model -> question key -> [(item id, score)] from a search folder's rankings.jsonl."""
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {}
    with open(os.path.join(folder, "rankings.jsonl"), encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            rankings.setdefault(row["model"], {})[row["key"]] = [(item, float(score)) for item, score in row["items"]]
    return rankings


# --- score ---------------------------------------------------------------------------------------------------------

def interval_text(mean: float, low: float, high: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def ranking_metrics(ranked: list[str], grades: dict[str, int]) -> dict:
    return {"ndcg@10": rank_metrics.ndcg_at_k(ranked, grades, 10),
            "mrr@10": rank_metrics.reciprocal_rank(ranked, grades, 10),
            "precision@5": rank_metrics.precision_at_k(ranked, grades, 5),
            "hit@5": rank_metrics.success_at_k(ranked, grades, 5) == 1.0,
            "unjudged@5": rank_metrics.unjudged_at_k(ranked, grades, 5)}


def score_ranking(rankings, golden, labels, models, reference, langs) -> dict:
    """Ranking checks per model and language, with the nDCG verdict against the reference."""
    from ..common.golden_labels import ANSWERABLE

    per_query = {model: {} for model in models}
    for model in models:
        for query in golden:
            label = labels.queries[query.id, query.lang]
            if label.answer == ANSWERABLE:
                ranked = [item for item, _ in rankings[model][key(query.id, query.lang)]]
                per_query[model][query.id, query.lang] = ranking_metrics(ranked, label.grades)
    result = {}
    for model in models:
        for lang in langs:
            keys = sorted(question for question in per_query[model] if question[1] == lang)
            if not keys:
                continue
            values = {name: [per_query[model][question][name] for question in keys]
                      for name in ("ndcg@10", "mrr@10", "precision@5")}
            unjudged = sum(per_query[model][question]["unjudged@5"] for question in keys)
            entry = {"n": len(keys), "unjudged@5": unjudged, "top5_slots": 5 * len(keys),
                     "unreliable": unjudged / (5 * len(keys)) > GATE_UNJUDGED_AT_5}
            for name, vals in values.items():
                entry[name] = dict(zip(("mean", "low", "high"), rank_metrics.mean_ci(vals)))
            if model != reference:
                ref = [per_query[reference][question]["ndcg@10"] for question in keys]
                diff, low, high = rank_metrics.paired_bootstrap_ci(values["ndcg@10"], ref)
                entry["ndcg_vs_reference"] = {"mean_diff": diff, "low": low, "high": high,
                                              "verdict": "better" if low > 0 else "worse" if high < 0
                                              else "no difference shown"}
            result[f"{model}|{lang}"] = entry
    return {"per_query": per_query, "summary": result}


def score_no_answer(rankings, golden, labels, models, langs, seed: int) -> dict:
    """No-answer handling per model and language: cutoff chosen on dev, rates and gate on test."""
    from ..common.golden_labels import ANSWERABLE

    strata = {}
    for query in golden:
        stratum = f"{query.type}|{query.expect_ch}"
        if strata.setdefault(query.id, stratum) != stratum:
            raise ValueError(f"{query.id} has a different type or chapter in another language")
    split = tc.split_dev_test(strata, seed)
    result = {"split": {"seed": seed, "dev": sorted(i for i, side in split.items() if side == tc.DEV),
                        "test": sorted(i for i, side in split.items() if side == tc.TEST)}}
    for model in models:
        for lang in langs:
            sides = {tc.DEV: ([], []), tc.TEST: ([], [])}
            for query in (query for query in golden if query.lang == lang):
                ranking = rankings[model][key(query.id, query.lang)]
                relevant_best, offtopic_best = sides[split[query.id]]
                if query.type == OFFTOPIC:
                    offtopic_best.append(ranking[0][1] if ranking else float("-inf"))
                elif labels.queries[query.id, query.lang].answer == ANSWERABLE:
                    grades = labels.queries[query.id, query.lang].grades
                    scores = [score for item, score in ranking if grades.get(item, 0) >= 1]
                    relevant_best.append(max(scores) if scores else None)
            cutoff = tc.choose_cutoff(*sides[tc.DEV])
            entry = {"cutoff": cutoff}
            for side in (tc.DEV, tc.TEST):
                rates = tc.no_answer_rates(*sides[side], cutoff)
                entry[side] = {"shows": rates.shows, "off_topic": rates.off_topic, "silenced": rates.silenced,
                               "answerable_with_relevant": rates.answerable_with_relevant,
                               "ranking_misses": rates.ranking_misses, "false_show": rates.false_show,
                               "false_silence": rates.false_silence,
                               "false_show_ci": tc.wilson(rates.shows, rates.off_topic),
                               "false_silence_ci": tc.wilson(rates.silenced, rates.answerable_with_relevant)}
            test = entry[tc.TEST]
            entry["pass"] = test["false_show"] <= GATE_FALSE_SHOW and test["false_silence"] <= GATE_FALSE_SILENCE
            result[f"{model}|{lang}"] = entry
    return result


def score_robustness(rankings, golden, variants, labels, models, langs) -> dict:
    """nDCG@10 drop per variant type and the all-variants-hit share, per model and original language."""
    from ..common.golden_labels import ANSWERABLE

    by_group = {}
    for variant in variants:
        by_group.setdefault((variant.group, variant.lang), {})[variant.variant] = variant.id
    langs_of = {}
    for query in golden:
        langs_of.setdefault(query.id, set()).add(query.lang)
    result = {}
    for model in models:
        for lang in langs:
            groups = {}
            for query in (query for query in golden if query.lang == lang):
                label = labels.queries[query.id, query.lang]
                if label.answer != ANSWERABLE:
                    continue

                def measure(question_id: str, question_lang: str) -> tuple[float, bool]:
                    ranked = [item for item, _ in rankings[model][key(question_id, question_lang)]]
                    metrics = ranking_metrics(ranked, label.grades)  # the original's labels: same intent
                    return metrics["ndcg@10"], metrics["hit@5"]

                entry = {tc.ORIGINAL: measure(query.id, lang)}
                for variant_type, variant_id in by_group.get((query.id, lang), {}).items():
                    entry[variant_type] = measure(variant_id, lang)
                twins = sorted(langs_of[query.id] - {lang})
                if twins:
                    entry[OTHER_LANGUAGE] = measure(query.id, twins[0])
                groups[query.id] = entry
            if not groups:
                continue
            summary = tc.robustness(groups, ROBUSTNESS_TYPES)
            all_hit = summary[tc.ALL_HIT]
            share = all_hit["all_hit"] / all_hit["groups"] if all_hit["groups"] else None
            summary["all_hit_share"] = share
            summary["pass"] = (all(summary[name]["mean_drop"] is not None and summary[name]["mean_drop"] <= GATE_MAX_DROP
                                   for name in ROBUSTNESS_TYPES) and share is not None and share >= GATE_ALL_HIT)
            result[f"{model}|{lang}"] = summary
    return result


def pass_text(passed: bool | None) -> str:
    return "n/a" if passed is None else "**pass**" if passed else "**FAIL**"


def pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def summary_text(run_info: dict, ranking: dict, no_answer: dict, robustness: dict, consistency: list[dict],
                 models: list[str], langs: list[str], reference: str) -> str:
    """summary.md: the scorecard first, then one table per check. Every number comes from metrics.json."""
    lines = [f"# Six checks: {', '.join(models)}", "",
             f"Run {run_info['started']}, code `{run_info['code_commit']}`. Golden set {run_info['golden']['questions']} "
             f"questions; {run_info['variants']['used']} reviewed variants ({run_info['variants']['dropped']} dropped "
             f"in review). Ranking and robustness use {LABELS_NOTE}. Gates: "
             "docs/experiments/2026-12-09-six-checks-corpus-v2.md section 4.", ""]
    checks = sorted({entry["check"] for entry in consistency})
    verdicts = {(entry["check"], entry.get("model")): entry["pass"] for entry in consistency}
    lines += ["## Scorecard", "", "| Model | Lang | nDCG@10 vs " + reference + " | No-answer (test) | Robustness | "
              + "".join(f"{check} | " for check in checks), "|---|---|---|---|---|" + "---|" * len(checks)]
    for model in models:
        for lang in langs:
            name = f"{model}|{lang}"
            rank = ranking["summary"].get(name)
            verdict = "reference" if model == reference else rank["ndcg_vs_reference"]["verdict"] if rank else "–"
            answer = no_answer.get(name)
            robust = robustness.get(name)
            cells = "".join(f"{pass_text(verdicts[check, model]) if (check, model) in verdicts else '–'} | "
                            for check in checks)
            lines.append(f"| {model} | {lang} | {verdict} | {pass_text(answer['pass']) if answer else '–'} | "
                         f"{pass_text(robust['pass']) if robust else '–'} | " + cells)
    lines += ["", f"## 1. Ranking (answerable questions, 95% bootstrap interval; {LABELS_NOTE})", "",
              "| Model | Lang | n | nDCG@10 | MRR@10 | Precision@5 | unjudged in top 5 | nDCG − " + reference
              + " [95%] | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            entry = ranking["summary"].get(f"{model}|{lang}")
            if not entry:
                continue
            versus = entry.get("ndcg_vs_reference")
            lines.append(
                f"| {model} | {lang} | {entry['n']} | {interval_text(**entry['ndcg@10'])} | "
                f"{interval_text(**entry['mrr@10'])} | {interval_text(**entry['precision@5'])} | "
                f"{entry['unjudged@5']}/{entry['top5_slots']}{' (unreliable)' if entry['unreliable'] else ''} | "
                + (f"{versus['mean_diff']:+.3f} [{versus['low']:+.3f}, {versus['high']:+.3f}] | {versus['verdict']} |"
                   if versus else "reference | – |"))
    split = no_answer["split"]
    lines += ["", "## 2. No-answer handling", "",
              f"Cutoff chosen on dev ({len(split['dev'])} ids), rates on test ({len(split['test'])} ids), seed "
              f"{split['seed']}. Gate on test: false show ≤ {pct(GATE_FALSE_SHOW)} and false silence ≤ "
              f"{pct(GATE_FALSE_SILENCE)}. 95% Wilson intervals.", "",
              "| Model | Lang | cutoff (dev) | false show (test) | false silence (test) | ranking misses (test) | "
              "dev: false show / silence | gate |", "|---|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            entry = no_answer.get(f"{model}|{lang}")
            if not entry:
                continue
            test, dev = entry[tc.TEST], entry[tc.DEV]
            lines.append(
                f"| {model} | {lang} | {entry['cutoff']:.3f} | {test['shows']}/{test['off_topic']} = "
                f"{pct(test['false_show'])} [{pct(test['false_show_ci'][0])}, {pct(test['false_show_ci'][1])}] | "
                f"{test['silenced']}/{test['answerable_with_relevant']} = {pct(test['false_silence'])} "
                f"[{pct(test['false_silence_ci'][0])}, {pct(test['false_silence_ci'][1])}] | {test['ranking_misses']} | "
                f"{pct(dev['false_show'])} / {pct(dev['false_silence'])} | {pass_text(entry['pass'])} |")
    lines += ["", f"## 3. Query-variation robustness ({LABELS_NOTE})", "",
              f"Drop = original nDCG@10 − variant nDCG@10 (paired 95% interval). Gate: every mean drop ≤ "
              f"{GATE_MAX_DROP:.2f} and ≥ {pct(GATE_ALL_HIT)} of groups with the original and all four variants in "
              "the top 5.", "",
              "| Model | Lang | " + " | ".join(f"{name} drop (n)" for name in ROBUSTNESS_TYPES)
              + " | all variants hit@5 | worst | gate |", "|---|---|" + "---|" * (len(ROBUSTNESS_TYPES) + 3)]
    for model in models:
        for lang in langs:
            entry = robustness.get(f"{model}|{lang}")
            if not entry:
                continue
            cells = []
            for name in ROBUSTNESS_TYPES:
                drop = entry[name]
                cells.append("–" if drop["mean_drop"] is None else
                             f"{drop['mean_drop']:+.3f} [{drop['low']:+.3f}, {drop['high']:+.3f}] ({drop['n']})")
            hit = entry[tc.ALL_HIT]
            incomplete = f" ({hit['incomplete']} incomplete)" if hit["incomplete"] else ""
            lines.append(f"| {model} | {lang} | " + " | ".join(cells) +
                         f" | {hit['all_hit']}/{hit['groups']} = {pct(entry['all_hit_share'])}{incomplete} | "
                         f"{entry[tc.WORST]} | {pass_text(entry['pass'])} |")
    lines += ["", "## 4. Consistency", "", "| Check | Model | result | gate | verdict |", "|---|---|---|---|---|"]
    for entry in sorted(consistency, key=lambda e: (e["check"], e.get("model", ""))):
        lines.append(f"| {entry['check']} | {entry.get('model', '')} | {entry['text']} | {entry['gate']} | "
                     f"{pass_text(entry['pass'])} |")
    if not consistency:
        lines.append("| – | – | not given | – | – |")
    return "\n".join(lines) + "\n"


def cmd_score(args: argparse.Namespace) -> int:
    from ..common.golden_eval import load_golden
    from ..common.golden_labels import load_labels
    from .eval_golden import write_checksums

    golden = load_golden(args.golden)
    variants, dropped, variants_sha = load_variants(args.variants, golden, args.variants_sha256)
    labels = load_labels(args.labels, golden, args.labels_sha256)
    rankings: dict = {}
    searches = {}
    for folder in args.searches:
        for model, ranked in read_rankings(folder).items():
            if model in rankings:
                raise ValueError(f"{model} is in more than one search folder")
            rankings[model] = ranked
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as file:
            info = json.load(file)
        searches[folder] = {"code_commit": info["code_commit"], "started": info["started"],
                            "variants_sha256": info["variants"]["sha256"]}
        if info["variants"]["sha256"] != variants_sha:
            raise ValueError(f"{folder} searched another variants file ({info['variants']['sha256'][:12]}…)")
    models = [model for model in PROFILES if model in rankings]
    reference = args.reference
    if reference not in models:
        raise ValueError(f"reference {reference} has no rankings")
    expected = {key(query.id, query.lang) for query in golden} | {key(v.id, v.lang) for v in variants}
    for model in models:
        missing = expected - set(rankings[model])
        if missing:
            raise ValueError(f"{model}: {len(missing)} questions have no ranking, such as {sorted(missing)[0]}")
    langs = sorted({query.lang for query in golden})
    consistency = []
    for path in args.consistency:
        with open(path, encoding="utf-8") as file:
            consistency += json.load(file)
    ranking = score_ranking(rankings, golden, labels, models, reference, langs)
    no_answer = score_no_answer(rankings, golden, labels, models, langs, args.seed)
    robustness = score_robustness(rankings, golden, variants, labels, models, langs)
    started = datetime.now(timezone.utc).astimezone()
    out = os.path.join(args.out, f"{started:%Y-%m-%d_%H%M%S}_six-checks")
    os.makedirs(out)
    run_info = {"started": started.isoformat(timespec="seconds"), "code_commit": code_commit(),
                "golden": {"file": os.path.abspath(args.golden), "sha256": sha256_of(args.golden),
                           "questions": len(golden)},
                "variants": {"file": os.path.abspath(args.variants), "sha256": variants_sha, "used": len(variants),
                             "dropped": dropped},
                "labels": {"file": os.path.abspath(args.labels), "sha256": labels.sha256, "note": LABELS_NOTE},
                "searches": searches, "consistency_files": {os.path.abspath(path): sha256_of(path)
                                                            for path in args.consistency},
                "reference": reference, "seed": args.seed}
    metrics = {"run": run_info, "ranking": ranking["summary"],
               "ranking_per_query": {f"{model}|{question[0]}|{question[1]}": values
                                     for model, rows in ranking["per_query"].items()
                                     for question, values in rows.items()},
               "no_answer": no_answer, "robustness": robustness, "consistency": consistency}
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as file:
        file.write(summary_text(run_info, ranking, no_answer, robustness, consistency, models, langs, reference))
    write_checksums(out)
    print(out)
    return 0


# --- consistency ---------------------------------------------------------------------------------------------------

def identical_entry(check: str, model: str, result: dict, extra: dict | None = None) -> dict:
    """A consistency result with its gate: the share of questions with an identical top 10."""
    share = result["identical"] / result["n"] if result["n"] else 0.0
    passed = share >= GATE_IDENTICAL[check]
    text = (f"{result['identical']}/{result['n']} identical ({pct(share)}); same items {result['identical_set']}; "
            f"tie-only order {result['tie_only']}")
    entry = {"check": check, "model": model, "identical_share": share, "result": result,
             "gate": f"≥ {pct(GATE_IDENTICAL[check])} identical", "pass": passed, "text": text}
    if extra:
        entry.update(extra)
    return entry


def cmd_compare(args: argparse.Namespace) -> int:
    first, second = read_rankings(args.first), read_rankings(args.second)
    models = [model for model in PROFILES if model in first]
    if set(models) != set(second):
        raise ValueError(f"the searches cover different models: {sorted(first)} and {sorted(second)}")
    entries = [identical_entry(args.check, model, tc.compare_rankings(first[model], second[model], TOP_K),
                               {"first": os.path.abspath(args.first), "second": os.path.abspath(args.second)})
               for model in models]
    write_json(args.out, entries)
    for entry in entries:
        print(f"{entry['check']} {entry['model']}: {entry['text']} -> {'pass' if entry['pass'] else 'FAIL'}")
    return 0


class QueryEmbedder:
    """Query vectors from an ONNX model with tokenizers and onnxruntime only.

    It repeats appai/common/chunk_embeddings.py OnnxEmbeddings._embed for queries, step for step: the search images
    for the Box (looma-search:dev, :dev-arm64) have no LangChain, which that module needs. embed-queries --check-repo
    compares the two on the same machine and stops unless every vector is bit-identical.
    """

    def __init__(self, profile: Profile, model_dir: str, threads: int = 4):
        """Raises: ValueError (not an ONNX model, or a file is not the pinned one), OSError (a file is missing)."""
        if profile.runtime != ONNX:
            raise ValueError(f"{profile.name} is not an ONNX model")
        verify_model(profile, model_dir)
        import onnxruntime
        from tokenizers import Tokenizer

        self.onnxruntime_version = onnxruntime.__version__
        self._tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(os.path.join(model_dir, profile.model_file), options,
                                                     providers=["CPUExecutionProvider"])
        self._profile = profile
        self._inputs = {entry.name for entry in self._session.get_inputs()}
        self._empty_media = {entry.name: np.zeros((0, entry.shape[-1]), dtype=np.float32)
                             for entry in self._session.get_inputs() if entry.name.endswith("_features")}

    def embed_query(self, text: str) -> list[float]:
        """Raises: ValueError for blank text, text over the limit, or a zero or non-finite vector."""
        if not text.strip():
            raise ValueError("blank text")
        ids = np.array([self._tokenizer.encode(self._profile.query_prefix + text.replace("\n", " ")).ids],
                       dtype=np.int64)
        if ids.shape[1] > self._profile.max_tokens:
            raise ValueError(f"{ids.shape[1]} tokens, over the limit {self._profile.max_tokens}")
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        feed = {name: value for name, value in feed.items() if name in self._inputs} | self._empty_media
        if self._profile.pooling == SENTENCE:
            pooled = self._session.run([SENTENCE], feed)[0][0]
        else:
            hidden = self._session.run(None, feed)[0]
            pooled = hidden[0][0] if self._profile.pooling == CLS else hidden[0].mean(axis=0)
        length = np.linalg.norm(pooled)
        if not (np.isfinite(length) and length > 0):
            raise ValueError("the model returned a zero or non-finite vector")
        return (pooled / length).astype(np.float32).tolist()


def cmd_embed_queries(args: argparse.Namespace) -> int:
    if not args.out.endswith(".npz"):
        raise ValueError(f"{args.out}: the output must end in .npz (numpy adds it otherwise)")
    profile = PROFILES[args.model]
    questions = read_questions(args.golden) + (read_questions(args.variants) if args.variants else [])
    questions = [question for question in questions if not args.langs or question[1] in args.langs]
    if not questions:
        raise ValueError("no questions to embed")
    embedder = QueryEmbedder(profile, os.path.join(args.models_dir, args.model))
    start = time.perf_counter()
    vectors = np.array([embedder.embed_query(text) for _, _, text in questions], dtype=np.float32)
    seconds = time.perf_counter() - start
    meta = {"model": args.model, "revision": profile.revision, "machine": platform.machine(),
            "onnxruntime": embedder.onnxruntime_version, "questions": len(questions), "seconds": round(seconds, 1),
            "image_id": os.environ.get("IMAGE_ID", ""), "qemu_cpu": os.environ.get("QEMU_CPU", ""),
            "code_commit": code_commit(), "golden_sha256": sha256_of(args.golden),
            "variants_sha256": sha256_of(args.variants) if args.variants else None}
    if args.check_repo:
        from ..common.chunk_embeddings import load_embeddings

        repo = load_embeddings(profile, os.path.join(args.models_dir, args.model))
        agreement = tc.vector_agreement(vectors, np.array([repo.embed_query(text) for _, _, text in questions],
                                                          dtype=np.float32))
        meta["repo_check"] = agreement
        if agreement["bit_identical"] != agreement["n"]:
            raise CheckFailed(f"the query embedder differs from the repository's: {agreement}")
    new_file(args.out)
    np.savez(args.out, keys=np.array([key(question_id, lang) for question_id, lang, _ in questions]), vectors=vectors)
    write_json(args.out + ".json", meta)
    print(json.dumps(meta, ensure_ascii=False))
    return 0


def load_query_vectors(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {str(question): vector for question, vector in zip(data["keys"], data["vectors"])}


def load_stored(model: str, folders: list[str]) -> tuple[np.ndarray, list[str]]:
    """The chunk vectors and item ids of the model's embedding runs (all kinds together)."""
    from ..common.chunk_embeddings import MANIFEST_FILE, read_vectors

    arrays, items = [], []
    for folder in folders:
        with open(os.path.join(folder, MANIFEST_FILE), encoding="utf-8") as file:
            name = json.load(file)["profile"]["name"]
        if name != model:
            raise ValueError(f"{folder} was embedded with {name}, not {model}")
        chunks, vectors = read_vectors(folder)
        arrays.append(vectors)
        items += [chunk["item_id"] for chunk in chunks]
    return np.concatenate(arrays), items


def exact_rankings(queries: dict[str, np.ndarray], vectors: np.ndarray, items: list[str]) -> dict:
    return {question: tc.exact_item_ranking(vector, vectors, items, TOP_K) for question, vector in queries.items()}


def cmd_exact(args: argparse.Namespace) -> int:
    queries = load_query_vectors(args.queries)
    vectors, items = load_stored(args.model, args.vectors)
    exact = exact_rankings(queries, vectors, items)
    if args.against_search:
        searched = read_rankings(args.against_search).get(args.model)
        if searched is None:
            raise ValueError(f"{args.against_search} has no rankings of {args.model}")
        missing = set(queries) - set(searched)
        if missing:
            raise ValueError(f"{len(missing)} questions were not searched, such as {sorted(missing)[0]}")
        result = tc.compare_rankings(exact, {question: searched[question] for question in queries}, TOP_K)
        entry = identical_entry(args.check, args.model, result, {"queries": os.path.abspath(args.queries),
                                                                 "search": os.path.abspath(args.against_search)})
    else:
        other = load_query_vectors(args.against_queries)
        if set(other) != set(queries):
            raise ValueError("the two query files cover different questions")
        order = sorted(queries)
        agreement = tc.vector_agreement(np.array([queries[q] for q in order]), np.array([other[q] for q in order]))
        result = tc.compare_rankings(exact, exact_rankings(other, vectors, items), TOP_K)
        entry = identical_entry(args.check, args.model, result,
                                {"queries": os.path.abspath(args.queries),
                                 "against_queries": os.path.abspath(args.against_queries), "vectors": agreement})
        cosine_ok = agreement["min_cos"] >= GATE_ARM_COSINE
        entry["pass"] = entry["pass"] and cosine_ok
        entry["gate"] += f" and min cosine ≥ {GATE_ARM_COSINE}"
        entry["text"] += (f"; query vectors min cosine {agreement['min_cos']:.7f}, bit-identical "
                          f"{agreement['bit_identical']}/{agreement['n']}")
    write_json(args.out, [entry])
    print(f"{entry['check']} {entry['model']}: {entry['text']} -> {'pass' if entry['pass'] else 'FAIL'}")
    return 0


def cmd_reembed(args: argparse.Namespace) -> int:
    from ..common.chunk_embeddings import load_embeddings, read_vectors

    chunks, stored = read_vectors(args.vectors)
    if args.n > len(chunks):
        raise ValueError(f"asked for {args.n} chunks; the run has {len(chunks)}")
    picked = sorted(random.Random(args.seed).sample(range(len(chunks)), args.n))
    model = load_embeddings(PROFILES[args.model], os.path.join(args.models_dir, args.model))
    fresh = np.array(model.embed_documents([chunks[i]["text"] for i in picked]), dtype=np.float32)
    agreement = tc.vector_agreement(stored[picked], fresh)
    entry = {"check": "C5", "model": args.model, "vectors": os.path.abspath(args.vectors), "seed": args.seed,
             "result": agreement, "gate": "reported, no gate", "pass": None,
             "text": (f"{agreement['bit_identical']}/{agreement['n']} bit-identical; min cosine "
                      f"{agreement['min_cos']:.7f}; max difference {agreement['max_abs_diff']:.2e}")}
    write_json(args.out, [entry])
    print(f"C5 {args.model}: {entry['text']}")
    return 0


# --- command line --------------------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    models = sorted(PROFILES)

    typos = commands.add_parser("typos", help="draft the seeded typo variants")
    typos.add_argument("golden")
    typos.add_argument("--out", required=True)

    def variants_args(command):
        command.add_argument("golden")
        command.add_argument("--variants", required=True, help="reviewed variants CSV")
        command.add_argument("--variants-sha256", required=True, help="the hash the variants were frozen with")

    search = commands.add_parser("search", help="search golden questions and variants")
    variants_args(search)
    search.add_argument("--models", nargs="+", choices=models, required=True)
    search.add_argument("--models-dir", required=True)
    search.add_argument("--url", required=True, help="Qdrant URL")
    search.add_argument("--out", required=True, help="a new folder is made inside it")
    search.add_argument("--tag", default="", help="added to the folder name, such as repeat-1 or rebuild")

    score = commands.add_parser("score", help="score searches against labels")
    variants_args(score)
    score.add_argument("--labels", required=True)
    score.add_argument("--labels-sha256", required=True)
    score.add_argument("--searches", nargs="+", required=True, help="search folders")
    score.add_argument("--consistency", nargs="*", default=[], help="JSON files of compare, exact and reembed")
    score.add_argument("--reference", default="e5-small")
    score.add_argument("--seed", type=int, default=0, help="dev/test split seed (fixed in the record: 0)")
    score.add_argument("--out", required=True)

    compare = commands.add_parser("compare", help="C1/C2: compare the top 10 of two searches")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--check", choices=("C1", "C2"), required=True)
    compare.add_argument("--out", required=True)

    embed = commands.add_parser("embed-queries", help="query vectors with the ONNX-only embedder")
    embed.add_argument("golden")
    embed.add_argument("--variants")
    embed.add_argument("--langs", nargs="*", default=[])
    embed.add_argument("--model", choices=models, required=True)
    embed.add_argument("--models-dir", required=True)
    embed.add_argument("--check-repo", action="store_true", help="also embed with the repository code; must match")
    embed.add_argument("--out", required=True, help="a .npz file; its metadata goes to <out>.json")

    exact = commands.add_parser("exact", help="C3/C4: exact search over stored vectors")
    exact.add_argument("--model", choices=models, required=True)
    exact.add_argument("--queries", required=True, help=".npz from embed-queries")
    exact.add_argument("--vectors", nargs="+", required=True, help="embedding run folders of the model")
    against = exact.add_mutually_exclusive_group(required=True)
    against.add_argument("--against-search", help="C3: a search folder")
    against.add_argument("--against-queries", help="C4: query vectors from another machine")
    exact.add_argument("--check", choices=("C3", "C4"), required=True)
    exact.add_argument("--out", required=True)

    reembed = commands.add_parser("reembed", help="C5: re-embed stored chunks")
    reembed.add_argument("--model", choices=models, required=True)
    reembed.add_argument("--models-dir", required=True)
    reembed.add_argument("--vectors", required=True, help="an embedding run folder")
    reembed.add_argument("--n", type=int, default=REEMBED_CHUNKS)
    reembed.add_argument("--seed", type=int, default=0)
    reembed.add_argument("--out", required=True)
    return parser.parse_args(argv)


COMMANDS = {"typos": cmd_typos, "search": cmd_search, "score": cmd_score, "compare": cmd_compare,
            "embed-queries": cmd_embed_queries, "exact": cmd_exact, "reembed": cmd_reembed}


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except CheckFailed as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, ImportError) as error:
        logger.error("%s", error)
        return 2
    except Exception as error:  # Qdrant client errors (ApiException, connection errors) without importing them here
        if type(error).__module__.startswith(("qdrant_client", "httpx", "httpcore", "grpc")):
            logger.error("%s", error)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
