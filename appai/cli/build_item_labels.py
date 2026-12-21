"""Turn reviewed item-topic grades into relevance labels for every question of a golden set.

What: reads one row per corpus item with a grade per topic (eval/golden/item-topics-v2.csv) and writes the labels
JSONL that eval_golden.py --labels reads: one answer row per question and one grade row per (question, item).
Why: the 2026-12-10 four-metric experiment (docs/experiments/2026-12-10-retrieval-4-metrics.md) needs labels that a
person reviewed and that don't come from the DB chapter tags, because contextual retrieval puts those tags into the
embedded text; tag-based labels would grade it with its own input. Grading 75 items per topic is a short review,
where grading every (question, item) pair took an estimated 16-32 hours.
How:
    python -m appai.cli.build_item_labels eval/golden/golden-v2.csv eval/golden/item-topics-v2.csv \
        --out data/eval-runs/<run>/labels-item-topics-v2.jsonl [--allow-draft]
Inputs: the golden set CSV (expect_ch says which topic column grades a question) and the item-topic CSV.
Outputs: a new labels JSONL (refuses to overwrite one) and its sha256 on stderr, to freeze it with.
Side effects: writes that one file. No database, Qdrant or network.
Exit codes: 0 written; 2 an input is refused (the message names the file and line).
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass

from ..common.golden_eval import OFFTOPIC, Query, load_golden
from ..common.golden_labels import ANSWERABLE, NO_SOURCE

logger = logging.getLogger(__name__)

# Which column of the item-topic file grades the questions of each expected chapter. A new chapter in the golden
# set needs its own column here and in the CSV; a question whose chapter has none is refused, never graded 0.
TOPIC_COLUMNS = {"10S04": "heredity_10S04", "5SS07.03": "nature_5SS07_03"}
REQUIRED = ("item_id", "langs", "review", "reviewer", "review_note", *TOPIC_COLUMNS.values())
# Golden-set language codes -> chunk language codes (the golden set says "ne", chunks and Looma say "np").
CHUNK_LANG = {"en": "en", "ne": "np"}
# An item with no text in the question's language helps less: a Nepali student can partly use an English video, a
# Nepali one serves better. Such an item stays relevant but counts at most as "related" (the user's decision,
# 2026-12-10). Bilingual items, such as a textbook chapter holding both editions, keep their grade.
OTHER_LANGUAGE_MAX_GRADE = 1
REVIEWED = ("ok", "changed")  # "ok": the draft grade stands; "changed": the reviewer edited a grade
DRAFT_REVIEWER = "draft-claude-unreviewed"  # marks every label of a run made with --allow-draft


@dataclass(frozen=True)
class ItemTopics:
    """One corpus item: its grade (0, 1 or 2) for each topic column, its chunk languages, and who reviewed it."""

    item_id: str
    grades: dict[str, int]
    langs: frozenset[str]
    reviewer: str


def read_item_topics(path: str, allow_draft: bool) -> list[ItemTopics]:
    """Reads and checks the item-topic file.

    Args:
        path: the CSV, one row per item.
        allow_draft: accept rows nobody reviewed yet; their labels say so (DRAFT_REVIEWER). For trial runs only.

    Returns:
        The items, in file order.

    Raises:
        ValueError: a column is missing, or a row has a bad grade, an unknown review value, no reviewer, is not
            reviewed (without allow_draft) or repeats an item. The message names the line.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = set(REQUIRED) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        items, seen = [], set()
        for line, row in enumerate(reader, start=2):
            where = f"{path} line {line}"
            item_id = row["item_id"].strip()
            if not item_id:
                raise ValueError(f"{where}: item_id is empty")
            if item_id in seen:
                raise ValueError(f"{where}: item {item_id} is there twice")
            seen.add(item_id)
            langs = frozenset(row["langs"].split())
            if not langs or not langs <= set(CHUNK_LANG.values()):
                raise ValueError(f"{where}: langs {row['langs']!r} must be one or more of "
                                 f"{', '.join(sorted(CHUNK_LANG.values()))}")
            grades = {}
            for column in TOPIC_COLUMNS.values():
                value = row[column].strip()
                if value not in ("0", "1", "2"):
                    raise ValueError(f"{where}: {column} {value!r} must be 0, 1 or 2")
                grades[column] = int(value)
            review, reviewer = row["review"].strip(), row["reviewer"].strip()
            if review and review not in REVIEWED:
                raise ValueError(f"{where}: review {review!r} must be empty, {' or '.join(REVIEWED)}")
            if not review:
                if not allow_draft:
                    raise ValueError(f"{where}: not reviewed (review is empty); review it or pass --allow-draft")
                reviewer = DRAFT_REVIEWER
            elif not reviewer:
                raise ValueError(f"{where}: reviewed rows need the reviewer's name")
            items.append(ItemTopics(item_id, grades, langs, reviewer))
    if not items:
        raise ValueError(f"{path}: no items")
    return items


def build_labels(queries: list[Query], items: list[ItemTopics]) -> list[dict]:
    """Labels every question against every item, in golden-set order.

    An answerable question takes each item's grade from the topic column of its expected chapter. An off-topic
    question is "no_relevant_source" with every item graded 0, so no result of either kind is left unjudged. An item
    with no text in the question's language is capped at OTHER_LANGUAGE_MAX_GRADE.

    Args:
        queries: the golden set (load_golden()).
        items: the reviewed items (read_item_topics()).

    Returns:
        Label rows in the format appai/common/golden_labels.py reads.

    Raises:
        ValueError: a question expects a chapter with no topic column, or an answerable question has no item
            graded 1 or 2.
    """
    # The answer row names everyone who reviewed the items, so every row of the file says who stands behind it.
    all_reviewers = "+".join(sorted({item.reviewer for item in items}))
    reviewer = {item.item_id: item.reviewer for item in items}
    rows = []
    for query in queries:
        if query.type == OFFTOPIC:
            rows.append({"id": query.id, "lang": query.lang, "answer": NO_SOURCE, "reviewer": all_reviewers})
            grade_of = {item.item_id: 0 for item in items}
        else:
            column = TOPIC_COLUMNS.get(query.expect_ch)
            if column is None:
                raise ValueError(f"{query.id} {query.lang} expects {query.expect_ch}, which has no topic column "
                                 f"(known: {', '.join(TOPIC_COLUMNS)})")
            language = CHUNK_LANG.get(query.lang)
            if language is None:
                raise ValueError(f"{query.id} {query.lang}: language must be one of {', '.join(CHUNK_LANG)}")
            grade_of = {item.item_id: item.grades[column] if language in item.langs
                        else min(item.grades[column], OTHER_LANGUAGE_MAX_GRADE) for item in items}
            if not any(grade >= 1 for grade in grade_of.values()):
                raise ValueError(f"{query.id} {query.lang} expects {query.expect_ch} ({column}), but no item graded "
                                 "1 or 2")
            rows.append({"id": query.id, "lang": query.lang, "answer": ANSWERABLE, "reviewer": all_reviewers})
        rows.extend({"id": query.id, "lang": query.lang, "item_id": item_id, "grade": grade,
                     "reviewer": reviewer[item_id]} for item_id, grade in grade_of.items())
    return rows


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("golden", help="golden set CSV: id, type, lang, query, expect_ch")
    parser.add_argument("items", help="item-topic CSV: one reviewed row per corpus item")
    parser.add_argument("--out", required=True, help="labels JSONL to write; an existing file is never overwritten")
    parser.add_argument("--allow-draft", action="store_true",
                        help=f"accept unreviewed rows; every label is then marked {DRAFT_REVIEWER}")
    args = parser.parse_args(argv)
    if os.path.exists(args.out):
        logger.error("%s exists; labels are frozen by hash, so write a new file instead", args.out)
        return 2
    try:
        rows = build_labels(load_golden(args.golden), read_item_topics(args.items, args.allow_draft))
    except (OSError, ValueError) as error:
        logger.error("refused: %s", error)
        return 2
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    with open(args.out, "xb") as file:
        file.write(data)
    answers = [row for row in rows if "answer" in row]
    logger.info("labels written: %s questions=%d (answerable %d) rows=%d draft=%s sha256=%s", args.out,
                len(answers), sum(row["answer"] == ANSWERABLE for row in answers), len(rows), args.allow_draft,
                hashlib.sha256(data).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
