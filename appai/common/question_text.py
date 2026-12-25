"""Turns questions and their right answers into search text, for resource types made of questions (games, quizzes).

What: question_lines() gives one line per question with its right answer; text_language() tells Nepali from English.
Why: wrong answers are left out on purpose. They are false statements and other topics ("Fire", "Gas"), and would make a
question about the sun a match for them.
How: imported by appai/common/resource_types/game.py and quiz.py.
Side effects: none.
"""

import re
from collections.abc import Iterable

from .text_cleaning import DEVANAGARI, DEVANAGARI_MIN_SHARE, normalize_unicode, tidy_whitespace

NUMBER = re.compile(r"^\s*\d+\s*[.)]\s+")  # "3. What is ...": the question's place in the quiz
ALL_OF_THEM = re.compile(r"all (of )?(the|these) ?(above|answers|options)?", re.I)
SENTENCE_ENDS = "?!.:।"


def _line(text: object) -> str:
    return " ".join(tidy_whitespace(normalize_unicode("" if text is None else str(text))).split())


def question_lines(questions: Iterable[tuple[object, object, Iterable[object]]]) -> list[str]:
    """One line per question: "<question>? <right answer>", or "<term>: <right answer>" when it is not a sentence.

    Args:
        questions: (question, right answer or None, wrong answers). The wrong ones are used only when the right answer
            is "All of the above", which says nothing without them. An empty question is skipped.
    """
    lines = []
    for question, answer, others in questions:
        question, answer = NUMBER.sub("", _line(question)), _line(answer)
        if ALL_OF_THEM.fullmatch(answer.rstrip(".")):
            answer = ", ".join(_line(other) for other in others)
        if not question:
            continue
        if not answer or answer == question:  # picture matching: the word and its picture's name
            lines.append(question)
        else:
            lines.append(f"{question}{' ' if question[-1] in SENTENCE_ENDS else ': '}{answer}")
    return lines


def text_language(text: str) -> str:
    """ "np" when at least 40% of the letters are Devanagari, else "en". Looma's own lang field is often wrong here."""
    letters = [char for char in text if char.isalpha()]
    nepali = sum(DEVANAGARI[0] <= char <= DEVANAGARI[1] for char in letters)
    return "np" if letters and nepali / len(letters) >= DEVANAGARI_MIN_SHARE else "en"
