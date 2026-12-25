"""The quiz type: a multiple choice quiz about a Looma video, searched by its questions and right answers.

What: reads a .quiz file, {"q1": {"question": ..., "answers": {"0": ...}, "correctAnswer": "0"}, "q2": ...}.
How: used through RESOURCE_TYPES (appai/common/resource_types/__init__.py).
"""

import posixpath
import re

from ..question_text import question_lines, text_language
from .base import CleanText, ResourceFailure, ResourceType, Source, item_metadata, read_json


def accepts(record: dict) -> bool:
    return record.get("ft") == "quiz" and bool(record.get("fn"))


def sources(record: dict) -> list[Source]:
    return [Source(posixpath.join(record.get("fp") or "", record["fn"]), "quiz")]


def clean(data: bytes, path: str) -> list[CleanText]:
    """One line per question, in the quiz's order (the file has q1, q10, q2).

    A question whose correctAnswer is not one of its answers keeps its text and is counted in questions_without_answer.

    Raises:
        ResourceFailure: "unreadable_file", "bad_quiz" or "empty_text".
    """
    quiz = read_json(data, path)
    questions, unanswered = [], 0
    for name in sorted(quiz, key=lambda name: int(re.sub(r"\D", "", name) or 0)):
        item = quiz[name]
        if not (isinstance(item, dict) and isinstance(item.get("answers"), dict)):
            raise ResourceFailure("bad_quiz", f"{path}: {name} is not a question with answers")
        right = str(item.get("correctAnswer"))
        unanswered += right not in item["answers"]
        questions.append((item.get("question"), item["answers"].get(right),
                          [answer for key, answer in item["answers"].items() if key != right]))
    lines = question_lines(questions)
    if not lines:
        raise ResourceFailure("empty_text", path)
    text = "\n".join(lines)
    return [CleanText(text, text_language(text), {"questions": len(lines), "questions_without_answer": unanswered})]


def metadata(record: dict) -> dict:
    return item_metadata(record, "quiz")


QUIZ = ResourceType("quizzes", accepts, sources, clean, metadata)
