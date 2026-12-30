"""The textbook's own multiple-choice questions, a model's suggested answers and people's answers about them.

What: finds the questions of a chapter in the page text of both editions, reads and writes the question and answer
files, and applies the approval rule that decides which questions a class may see.
Why: after a video, one question from the book shows whether the class understood it. The book has the questions but no
answers, so an AI model suggests them and a person confirms each one.
How: imported by appai/cli/chapter_outline.py and appai/web_chapters/server.py.
Inputs: page text by printed page (the PDF ingest); eval/chapter-outlines/<book>/questions.csv and answers.csv.
Outputs: Question and Answer objects; the state of a question.
Side effects: none beyond the log of review_log.py. Standard library only, because the web server imports this module.

The two editions differ. They list the options in different orders (10S13 page 360: MP3 is third in English and second
in Nepali), explain the same thing on different pages, and sometimes ask different things (10S05 page 135: the chambers
of the heart in English, its valves in Nepali). In 4 questions a misprint leaves one edition without a right option. So
every answer and its page are kept per edition.
"""

import hashlib
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import zip_longest

from .chapter_outline import LANGUAGES, OutlineError, read_table
from .review_log import APPROVED, CONFLICT, WAITING, ReviewError, check_person, combine, latest_answers

QUESTIONS_FILE, ANSWERS_FILE = "questions.csv", "answers.csv"
USE, SKIP = "use", "skip"
OPTIONS = 4
YES, NO = "yes", "no"

# How each edition writes the start of the exercise and a question.
# English: "a. Which ...?" or "(a) Which ...?". Nepali: "(क) ...".
_START = {"en": re.compile(r"choose the (?:correct|right|best) (?:option|answer)", re.I),
          "np": re.compile(r"सही (?:विकल्प|उत्तर)")}
_QUESTIONS = {"en": tuple("abcdefghijklmnopqrstuvwxyz"),
              "np": tuple("क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म".split())}
# Options are "i." or "(i)" in English and "(अ)" in Nepali, but each edition also uses the other's labels in places
# (10S07 page 191, 10S01 page 12). In a table the label ends in ";".
_OPTIONS = {label: number for labels in (("i", "ii", "iii", "iv"), ("अ", "आ", "इ", "ई"))
            for number, label in enumerate(labels)}
_LABEL = re.compile(r"^(?:\(([a-z]{1,3}|[\u0905-\u0939])\)|([a-z]{1,3})[.);]);?\s*(.*)$")
_PICTURE = re.compile(r"^(?:Picture|चित्र)\s*:", re.I)      # how the page text describes a picture
_TABLE = re.compile(r";.*;")
_NEXT_PART = re.compile(r"^(?:\d{1,2}|[B-Z])\.\s+\S")       # "2. Give reason:" ends the multiple-choice part
_LEFTOVER = re.compile(r"(?<=\?)\s*Figure$")               # a caption without its picture, 10S11 page 323


@dataclass
class Found:
    """One question as it stands in one edition."""

    label: str
    page: int                                   # printed page
    text: str
    options: dict[int, str] = field(default_factory=dict)       # 0 to 3, by the option's own label
    picture: bool = False                       # it needs the picture or table on the page


def find_questions(pages: Iterable[tuple[int, str]], lang: str) -> list[Found]:
    """Reads the multiple-choice questions of one exercise.

    Args:
        pages: (printed page, text) of the exercise, in reading order.
        lang: "en" or "np".

    Returns:
        The questions in book order. One that lacks options is returned as it is, so that the caller can report it.
    """
    questions: list[Found] = []
    started = False
    for page, text in pages:
        for line in (line.strip() for line in text.splitlines()):
            if not started:
                started = bool(_START[lang].search(line))
                continue
            if not line:
                continue
            now = questions[-1] if questions else None
            match = _LABEL.match(line)
            label, rest = (match[1] or match[2], match[3]) if match else (None, "")
            if now and label in _OPTIONS and len(now.options) < OPTIONS:
                option = _OPTIONS[label]
                if option in now.options:       # printed twice (10S02 page 53): it is the next one
                    option = min(set(range(OPTIONS)) - set(now.options))
                now.options[option] = rest
                now.picture |= bool(_TABLE.search(line))
            # Four options end a question, so the next letter starts a new one, whichever it is: page 238 prints (d) twice.
            elif label in _QUESTIONS[lang] and (len(now.options) == OPTIONS if now else label == _QUESTIONS[lang][0]):
                repeated = _LABEL.match(rest)   # "(d) (d) When an object ..."
                questions.append(Found(label, page, repeated[3] if repeated and repeated[1] == label else rest))
            elif _NEXT_PART.match(line):
                return _tidied(questions)
            elif now and (_PICTURE.match(line) or (not now.options and _TABLE.search(line))):
                now.picture = True              # the line is for the search index, not for a class
            elif now and now.options:
                last = max(now.options)
                now.options[last] = f"{now.options[last]} {line}".strip()
            elif now:
                now.text = f"{now.text} {line}".strip()
    return _tidied(questions)


def _tidied(questions: list[Found]) -> list[Found]:
    for question in questions:
        question.text = _LEFTOVER.sub("", question.text)
    return questions


# ---------- files ----------

@dataclass(frozen=True)
class Question:
    """One question of the book in both editions. The columns a to d are its options."""

    run_id: str
    ch_id: str
    exercise: int               # printed page where its exercise starts
    number: int                 # 1 for question a
    page: int                   # printed page, English edition
    page_np: int                # the same in the Nepali edition; 0 when it is missing there
    picture: str                # YES: it needs the picture or table on the page
    text: str
    a: str
    b: str
    c: str
    d: str
    text_np: str
    a_np: str
    b_np: str
    c_np: str
    d_np: str

    @property
    def id(self) -> str:
        """Chapter, exercise and number: "10S04-107-1"."""
        return f"{self.ch_id}-{self.exercise}-{self.number}"

    def words(self, lang: str) -> tuple[str, tuple[str, ...]]:
        """The question and its options in one edition."""
        return ((self.text_np, (self.a_np, self.b_np, self.c_np, self.d_np)) if lang == "np" else
                (self.text, (self.a, self.b, self.c, self.d)))

    def complete(self, lang: str) -> bool:
        """True when this edition has the question and all four options."""
        text, options = self.words(lang)
        return bool(text) and all(options)


class _PerEdition:
    """Reads the fields that an answer has once per edition."""

    def option(self, lang: str) -> int:
        """The right option of this edition, 1 to 4, or 0."""
        return self.answer_np if lang == "np" else self.answer

    def explained(self, lang: str) -> int:
        """The printed page of this edition that explains it, or 0."""
        return self.page_np if lang == "np" else self.page


@dataclass(frozen=True)
class Answer(_PerEdition):
    """What the AI model suggests for one question. The answers are 1 to 4, or 0 when it doesn't know."""

    run_id: str
    question_id: str
    answer: int
    answer_np: int
    page: int                   # printed page that explains it, English edition; 0 when no page does
    page_np: int                # the same in the Nepali edition
    made_by: str
    status: str
    note: str


def pair_questions(run_id: str, ch_id: str, exercise: int, english: list[Found],
                   nepali: list[Found]) -> tuple[list[Question], list[str]]:
    """Puts the two editions of an exercise side by side, by order.

    Returns:
        (questions, problems): one problem for every edition of a question that is missing or lacks options.
    """
    questions, problems = [], []
    for number, (one, other) in enumerate(zip_longest(english, nepali), start=1):
        for lang, found in (("en", one), ("np", other)):
            if found is None:
                problems.append(f"{ch_id}-{exercise}-{number}: {lang} is missing")
            elif len(found.options) < OPTIONS:
                problems.append(f"{ch_id}-{exercise}-{number}: {lang} has {len(found.options)} of {OPTIONS} options")
        cells = [[found.text, *(found.options.get(n, "") for n in range(OPTIONS))] if found else [""] * (OPTIONS + 1)
                 for found in (one, other)]
        questions.append(Question(run_id, ch_id, exercise, number, one.page if one else 0, other.page if other else 0,
                                  YES if any(found and found.picture for found in (one, other)) else NO,
                                  *cells[0], *cells[1]))
    return questions, problems


def _by_id(path: str, rows: list, name: str) -> dict:
    found = {getattr(row, name): row for row in rows}
    if len(found) < len(rows):
        raise OutlineError(f"{path}: a question is listed twice")
    return found


def read_questions(folder: str) -> dict[str, Question]:
    """The questions of a book by id; none when the folder has no question file.

    Raises:
        OutlineError: a line is not valid or a question is listed twice.
    """
    path = os.path.join(folder, QUESTIONS_FILE)
    return _by_id(path, read_table(path, Question), "id") if os.path.exists(path) else {}


def read_answers(folder: str, questions: dict[str, Question]) -> dict[str, Answer]:
    """The suggested answers by question id; none when the folder has no answer file.

    Raises:
        OutlineError: a line is not valid, or it answers an unknown question.
    """
    path = os.path.join(folder, ANSWERS_FILE)
    if not os.path.exists(path):
        return {}
    answers = _by_id(path, read_table(path, Answer), "question_id")
    for answer in answers.values():
        if answer.question_id not in questions:
            raise OutlineError(f"{path}: {answer.question_id} is not in {QUESTIONS_FILE}")
        if not all(0 <= answer.option(lang) <= OPTIONS and answer.explained(lang) >= 0 for lang in LANGUAGES):
            raise OutlineError(f"{path}: {answer.question_id} has an answer that is not 0 to {OPTIONS}, or a page below 0")
    return answers


# ---------- people's answers ----------

@dataclass(frozen=True)
class QuestionAnswer(_PerEdition):
    """One reviewer's answer about one question."""

    question_id: str
    reviewer: str
    verdict: str                # USE or SKIP
    answer: int                 # 1 to 4; 0 when skipped, or when this edition lacks the question or a right option
    answer_np: int
    page: int                   # printed page that explains it, English edition; 0 for none
    page_np: int                # the same in the Nepali edition
    note: str
    version: str                # fingerprint() of the question they saw
    run_id: str
    decided_at: str

    @property
    def key(self) -> str:
        """The question it is about."""
        return self.question_id


def fingerprint(question: Question) -> str:
    """Changes when the words or the order of the options change: an answer number is worthless after that."""
    seen = [question.picture, *(question.words(lang) for lang in ("en", "np"))]
    return hashlib.sha256(json.dumps(seen, ensure_ascii=False).encode()).hexdigest()[:12]


def make_question_answer(data: dict, questions: dict[str, Question], decided_at: str) -> QuestionAnswer:
    """Checks a reviewer's answer and returns what to store.

    Args:
        data: question_id, reviewer, verdict, answer and answer_np (1 to 4, or 0 when no option is right), page and
            page_np (printed, 0 for none) and note.
        questions: the questions by id.
        decided_at: ISO time.

    Raises:
        ReviewError: a value is missing or not allowed.
    """
    question = questions.get(str(data.get("question_id"))) if isinstance(data, dict) else None
    if question is None:
        raise ReviewError("unknown question")
    note = check_person(data.get("reviewer"), data.get("note", ""))
    verdict, pages = data.get("verdict"), (data.get("page"), data.get("page_np"))
    if verdict not in (USE, SKIP):
        raise ReviewError(f"verdict must be {USE} or {SKIP}")
    if any(type(page) is not int or page < 0 for page in pages):     # type(): True is an int in Python
        raise ReviewError("page and page_np must be page numbers, or 0")
    answers = []
    for lang, value in (("en", data.get("answer")), ("np", data.get("answer_np"))):
        if verdict == SKIP:
            value = 0
        elif type(value) is not int or not 0 <= value <= (OPTIONS if question.complete(lang) else 0):
            raise ReviewError(f"choose the right option in the {'English' if lang == 'en' else 'Nepali'} question, or none")
        answers.append(value)
    if verdict == USE and not any(answers):
        raise ReviewError("a question with no right option can't be used")
    return QuestionAnswer(question.id, data["reviewer"], verdict, *answers, *pages, note, fingerprint(question),
                          question.run_id, decided_at)


def _stored(data: dict) -> QuestionAnswer:
    answer = QuestionAnswer(**data)
    if answer.verdict not in (USE, SKIP):
        raise ValueError("unknown answer")
    return answer


def read_question_answers(folder: str) -> dict[str, dict[str, QuestionAnswer]]:
    """The latest answer of each reviewer, by question id. Raises ReviewError for a damaged line."""
    return latest_answers(folder, _stored)


def current_question_answers(question: Question,
                             answers: dict[str, QuestionAnswer] | None) -> dict[str, QuestionAnswer]:
    """The answers, by reviewer, about the question as it is now. After a change it has to be checked again."""
    version = fingerprint(question)
    return {reviewer: answer for reviewer, answer in (answers or {}).items() if answer.version == version}


def question_state(question: Question, answers: dict[str, QuestionAnswer] | None) -> str:
    """WAITING, APPROVED, REJECTED or CONFLICT. Reviewers who choose different options are in conflict too."""
    current = current_question_answers(question, answers).values()
    state = combine([answer.verdict == USE for answer in current])
    if state == APPROVED and len({(answer.answer, answer.answer_np) for answer in current}) > 1:
        return CONFLICT
    return state


def shown(question: Question, suggested: Answer | None, answers: dict[str, QuestionAnswer] | None,
          preview: bool = False) -> tuple[Answer | QuestionAnswer, bool] | None:
    """What a class may see of a question.

    Args:
        question: the question.
        suggested: the model's answer, only used in preview.
        answers: the reviewers' answers about it.
        preview: also show questions nobody has decided on yet, with the model's answer.

    Returns:
        (the answer to show, whether a person gave it), or None. Its option() is 0 in an edition without an answer.
    """
    state = question_state(question, answers)
    if state == APPROVED:
        return max(current_question_answers(question, answers).values(), key=lambda answer: answer.decided_at), True
    if state == WAITING and preview and suggested and any(suggested.option(lang) for lang in LANGUAGES):
        return suggested, False
    return None
