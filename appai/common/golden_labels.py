"""Load and check the reviewed relevance labels of a golden set.

What: load_labels() reads a JSONL file of labels for the questions of a golden set CSV and refuses any file that is
inconsistent, mistyped or different from its frozen hash. agreement() measures how far two reviewers agree.
Why: the labels are the yardstick for choosing a model or a store (docs/golden-eval.md). They are written by two
people independently, then frozen; a silently wrong or edited file would change every score without an error.
How: imported by appai/cli/eval_golden.py (--labels). No command of its own.
Inputs: a labels JSONL file with two kinds of rows, one object per line:
    {"id": "K01", "lang": "en", "answer": "answerable"}                  one per question
    {"id": "K01", "lang": "en", "item_id": "<Looma _id>", "grade": 2,     one per judged item
     "pages": [77, 78]}                                                    (pages optional, printed page numbers)
  answer: answerable | no_relevant_source | out_of_pilot_scope. grade: 0 not relevant, 1 related, 2 answers it.
  Optional on any row: reviewer, note, title (kept out of the scores).
Outputs: a Labels object. Side effects: reads the file only.
"""

import hashlib
import json
from dataclasses import dataclass, field

from .golden_eval import OFFTOPIC, Query
from .rank_metrics import cohen_kappa

ANSWERABLE, NO_SOURCE, OUT_OF_SCOPE = "answerable", "no_relevant_source", "out_of_pilot_scope"
ANSWERS = (ANSWERABLE, NO_SOURCE, OUT_OF_SCOPE)
KEYS = {"id", "lang", "answer", "item_id", "grade", "pages", "reviewer", "note", "title"}


@dataclass(frozen=True)
class QueryLabel:
    """The labels of one question. grades: item id -> 0, 1 or 2. pages: item id -> printed pages that answer it."""

    answer: str
    grades: dict[str, int] = field(default_factory=dict)
    pages: dict[str, tuple[int, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Labels:
    """All labels of one file. queries is keyed by (question id, language)."""

    path: str
    sha256: str
    queries: dict[tuple[str, str], QueryLabel]


def _row_error(path: str, line: int, message: str) -> ValueError:
    return ValueError(f"{path} line {line}: {message}")


def load_labels(path: str, queries: list[Query], expected_sha256: str | None = None) -> Labels:
    """Reads and checks a labels file against the golden set's questions.

    Args:
        path: the labels JSONL file.
        queries: the golden set (load_golden()); every question must have exactly one answer row.
        expected_sha256: the hash recorded when the labels were frozen; None skips the check.

    Returns:
        The labels.

    Raises:
        ValueError: the file differs from the frozen hash, or a row is malformed or inconsistent (the message names
        the line or the question).
        OSError: the file can't be read.
    """
    with open(path, "rb") as file:
        raw = file.read()
    sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f"{path} has sha256 {sha256[:12]}…, not the frozen {expected_sha256[:12]}…; "
                         "the labels changed after they were frozen")
    golden = {(query.id, query.lang): query for query in queries}
    answers: dict[tuple[str, str], str] = {}
    grades: dict[tuple[str, str], dict[str, int]] = {key: {} for key in golden}
    pages: dict[tuple[str, str], dict[str, tuple[int, ...]]] = {key: {} for key in golden}

    for line, text in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as error:
            raise _row_error(path, line, f"not JSON ({error.msg})") from None
        if not isinstance(row, dict):
            raise _row_error(path, line, "not a JSON object")
        unknown = set(row) - KEYS
        if unknown:
            raise _row_error(path, line, f"unknown keys {', '.join(sorted(unknown))}")
        key = (row.get("id"), row.get("lang"))
        if key not in golden:
            raise _row_error(path, line, f"{key[0]} {key[1]} is not in the golden set")
        if ("answer" in row) == ("item_id" in row):
            raise _row_error(path, line, "a row needs exactly one of answer or item_id")
        if "answer" in row:
            if row["answer"] not in ANSWERS:
                raise _row_error(path, line, f"answer {row['answer']!r} is not one of {', '.join(ANSWERS)}")
            if key in answers:
                raise _row_error(path, line, f"{key[0]} {key[1]} has its answer twice")
            answers[key] = row["answer"]
            continue
        item, grade = row["item_id"], row.get("grade")
        if not isinstance(item, str) or not item:
            raise _row_error(path, line, "item_id must be a non-empty string")
        if isinstance(grade, bool) or grade not in (0, 1, 2) or not isinstance(grade, int):
            raise _row_error(path, line, f"grade {grade!r} must be 0, 1 or 2")
        if item in grades[key]:
            raise _row_error(path, line, f"{key[0]} {key[1]} has item {item} twice")
        grades[key][item] = grade
        if "pages" in row:
            numbers = row["pages"]
            if (not isinstance(numbers, list) or not numbers
                    or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in numbers)):
                raise _row_error(path, line, "pages must be a non-empty list of page numbers from 1")
            pages[key][item] = tuple(numbers)

    for key, query in golden.items():
        if key not in answers:
            raise ValueError(f"{path}: {key[0]} {key[1]} has no answer row")
        relevant = any(grade >= 1 for grade in grades[key].values())
        if answers[key] == ANSWERABLE and not relevant:
            raise ValueError(f"{path}: {key[0]} {key[1]} is answerable but has no item graded 1 or 2")
        if answers[key] != ANSWERABLE and relevant:
            raise ValueError(f"{path}: {key[0]} {key[1]} is {answers[key]} but has an item graded 1 or 2")
        # The golden set's type and the label must agree, so a question found answerable is fixed in the CSV first.
        if (query.type == OFFTOPIC) == (answers[key] == ANSWERABLE):
            raise ValueError(f"{path}: {key[0]} {key[1]} is {answers[key]} but has type {query.type} in the golden "
                             "set; fix one of the two")
    return Labels(path, sha256, {key: QueryLabel(answers[key], grades[key], pages[key]) for key in golden})


def agreement(a: Labels, b: Labels) -> tuple[float | None, int]:
    """Cohen's kappa of two reviewers' grades over the (question, item) pairs both judged.

    Returns:
        (kappa or None when undefined, number of pairs).

    Raises:
        ValueError: the two files share no judged item.
    """
    x, y = [], []
    for key in sorted(set(a.queries) & set(b.queries)):
        first, second = a.queries[key].grades, b.queries[key].grades
        for item in sorted(set(first) & set(second)):
            x.append(first[item])
            y.append(second[item])
    if not x:
        raise ValueError(f"{a.path} and {b.path} share no item judged by both")
    return cohen_kappa(x, y), len(x)
