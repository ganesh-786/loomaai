"""The game type: a Looma learning game, searched by its questions and right answers.

What: reads a game from Looma's "games" collection. A multiple choice game has questions with a right and wrong answers;
a matching, picture matching or concentration game has two lists, and the items at the same place belong together.
How: used through RESOURCE_TYPES (appai/common/resource_types/__init__.py).
"""

from ..question_text import question_lines, text_language
from .base import CleanText, ResourceFailure, ResourceType, Source, document_source, item_metadata, read_json


def accepts(record: dict) -> bool:
    return record.get("ft") == "game" and bool(record.get("mongoID"))


def sources(record: dict) -> list[Source]:
    return [document_source("games", record["mongoID"])]


def _is_plain(value: object) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _questions(game: dict, path: str) -> list[tuple]:
    """The game's (question, right answer, wrong answers).

    The shape decides, not presentation_type: Looma has a matching game that is labelled "multiple choice".

    Raises:
        ResourceFailure: "bad_game".
    """
    prompts, responses = game.get("prompts"), game.get("responses")
    if isinstance(prompts, list) and all(isinstance(prompt, dict) for prompt in prompts):
        questions = []
        for number, prompt in enumerate(prompts, start=1):
            question, answer = prompt.get("question"), prompt.get("correctAns")
            if isinstance(answer, list) and len(answer) == 1:  # one Looma game has its right answer in a list
                answer = answer[0]
            if not all(_is_plain(value) and str(value).strip() for value in (question, answer)):
                raise ResourceFailure("bad_game", f"{path}: question {number} needs a text and a right answer")
            others = prompt.get("wrongAns")
            if others is None or isinstance(others, str):  # a single text is one answer, not a list of letters
                others = [others] if others and others.strip() else []
            if not (isinstance(others, list) and all(map(_is_plain, others))):
                raise ResourceFailure("bad_game", f"{path}: the wrong answers of question {number} are not a list")
            questions.append((question, answer, others))
        return questions
    if (isinstance(prompts, list) and isinstance(responses, list) and len(prompts) == len(responses)
            and all(map(_is_plain, prompts + responses))):
        return [(prompt, response, []) for prompt, response in zip(prompts, responses)]
    raise ResourceFailure("bad_game", f"{path}: needs questions, or two lists of plain values of the same length")


def clean(data: bytes, path: str) -> list[CleanText]:
    """One line per question. The language is read from the text: Looma's record says "en" for many Nepali games.

    Raises:
        ResourceFailure: "unreadable_file", "bad_game" or "empty_text".
    """
    game = read_json(data, path)
    lines = question_lines(_questions(game, path))
    if not lines:
        raise ResourceFailure("empty_text", path)
    text = "\n".join(lines)
    subject = game.get("subject")
    return [CleanText(text, text_language(text), {
        "questions": len(lines), "game_kind": game.get("presentation_type"),
        "game_subject": subject[0] if isinstance(subject, list) and subject else subject})]


def metadata(record: dict) -> dict:
    return item_metadata(record, "game")


GAME = ResourceType("games", accepts, sources, clean, metadata)
