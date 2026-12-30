"""The log of people's answers: one file per reviewer, one line per answer, nothing ever changed or removed.

What: stores an answer, reads back the latest answer of every reviewer, and combines them into one state.
Why: suggested resources, topic lists and check questions all follow the rule "AI output is a suggestion until a human
approves it". One tested log keeps that rule the same for all three.
How: imported by appai/common/chapter_links.py, chapter_outline.py and chapter_questions.py; no command of its own.
Inputs: answer objects: dataclasses with `reviewer` and `key` (what the answer is about).
Outputs: <folder>/<reviewer>.jsonl; the latest answers by key.
Side effects: append_answer() adds one line to a file. Standard library only, so the web server stays small.
"""

import json
import os
import re
from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import asdict
from typing import Any

APPROVED, REJECTED, CONFLICT, WAITING = "approved", "rejected", "conflict", "waiting"
REVIEWER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,29}")   # also the file name, so nothing else is allowed
MAX_NOTE = 500                                             # characters


class ReviewError(ValueError):
    """An answer or a line of the log is not valid; the message says what or where."""


def check_person(reviewer: Any, note: Any) -> str:
    """Checks a reviewer's name and note, as sent by a review page, and returns the note on one line.

    Raises:
        ReviewError: the name can't be a file name, or the note is not text or too long.
    """
    if not isinstance(reviewer, str) or not REVIEWER.fullmatch(reviewer):
        raise ReviewError("the reviewer name must be 2-30 letters, digits, - or _")
    if not isinstance(note, str) or len(note) > MAX_NOTE:
        raise ReviewError(f"the note must be text of at most {MAX_NOTE} characters")
    return " ".join(note.split())


def append_answer(folder: str, answer: Any) -> None:
    """Adds the answer (a dataclass with `reviewer`) to its reviewer's file. A new answer is a new line."""
    os.makedirs(folder, exist_ok=True)
    line = json.dumps(asdict(answer), ensure_ascii=False) + "\n"
    with open(os.path.join(folder, f"{answer.reviewer}.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())    # a review takes a person's time, so it must survive a power cut


def latest_answers(folder: str, build: Callable[[dict], Any]) -> dict[Hashable, dict[str, Any]]:
    """The latest answer of each reviewer, by what it is about. A missing folder means no answers yet.

    Args:
        folder: the folder with one .jsonl file per reviewer; other names in it are ignored.
        build: turns one stored line into an answer object; raises TypeError or ValueError when it is not valid.

    Raises:
        ReviewError: a line is damaged; the message gives the file and line.
    """
    if not os.path.isdir(folder):
        return {}
    latest: dict[Hashable, dict[str, Any]] = defaultdict(dict)
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".jsonl"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise ValueError("not an answer")
                    answer = build(data)
                except (TypeError, ValueError) as error:
                    raise ReviewError(f"{name} line {number}: {error}") from error
                latest[answer.key][answer.reviewer] = answer
    return dict(latest)


def combine(good: list[bool]) -> str:
    """The state of one thing from each reviewer's latest yes or no.

    One yes is enough and one no is enough to stop it: WAITING without answers, APPROVED when all say yes, REJECTED
    when all say no, CONFLICT when they disagree.
    """
    if not good:
        return WAITING
    return APPROVED if all(good) else CONFLICT if any(good) else REJECTED


def tally(states: list[str]) -> dict[str, int]:
    """Counts the states of many things for a review page: total, reviewed, approved, rejected and conflict."""
    return {"total": len(states), "reviewed": sum(state != WAITING for state in states),
            "approved": states.count(APPROVED), "rejected": states.count(REJECTED), "conflict": states.count(CONFLICT)}
