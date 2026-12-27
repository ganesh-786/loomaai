"""Prepare a textbook's outline: printed page numbers, topics and the book's own multiple-choice questions.

What: reads the page text of both editions of a book, works out which printed number each PDF page has, checks that
every topic and key word of the topic list stands on the page it names, and collects the multiple-choice questions.
With --explain it also finds the page that explains each suggested answer.
Why: the class view shows topics, the page numbers students see in their book, and one question after a video
(docs/chapter-matching.md). Code makes everything it can; an AI model writes only the topic list and the answers, and a
person checks those.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.chapter_outline --book 10S --pages data/ingest/<run>/pages.jsonl \\
        --outline eval/chapter-outlines/science-10-v1                       # dry run: checks and prints
    ... --write                                                             # writes pages.csv and questions.csv
    ... --explain data/vectors/<run of the larger model> --models-dir ~/models --write --replace
                                                                            # also fills the pages in answers.csv
Inputs: pages.jsonl of a PDF ingest run (appai/cli/ingest_pdfs.py) with printed page numbers; <outline>/topics.csv and,
for --explain, <outline>/answers.csv, an embedding run and its model. All local.
Outputs: with --write, <outline>/pages.csv and questions.csv, and answers.csv with --explain. Problems on the screen.
Side effects: local files only. No database, no downloads.
Exit codes: 0 done; 1 the topic list or a question has a problem (it is printed); 2 a setting is wrong or a file can't
be read.
"""

import argparse
import datetime
import json
import logging
import os
import re
import sys
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, replace

from ..common.chapter_match import best_page
from ..common.chapter_outline import (EXERCISE, LANGUAGES, PAGES_FILE, TOPICS_FILE, WORD, ChapterPages, Row,
                                      check_starts, nepali_page, read_outline, sections, write_pages, write_table)
from ..common.chapter_questions import (ANSWERS_FILE, QUESTIONS_FILE, Answer, Question, find_questions, pair_questions,
                                        read_answers)
from ..common.chunk_embeddings import EmbeddingError
from ..common.review_log import ReviewError
from .match_chapters import ConfigError, ItemVectors, chapter_vectors, run_profile

logger = logging.getLogger(__name__)

SMALL_WORDS = {"and", "the", "its", "for", "with", "from", "into"}
SHORT = 3       # letters; shorter words ("of", "र") say nothing about a page
NEPALI_ENDING = re.compile(r"(?<=...)(?:हरू)?(?:का|को|की|ले|लाई|मा|बाट)$")
PAGE_SOURCE = "; page: "    # in made_by: what named the page, a model or "read"
Key = tuple[str, str]       # (chapter id, language)


@dataclass(frozen=True)
class Page:
    """One page of a chapter, as the ingest read it."""

    pdf_page: int
    printed: int
    text: str


def read_book(path: str, prefix: str) -> dict[Key, list[Page]]:
    """The chapter pages of a book, in the order of the PDF.

    Raises:
        ConfigError: no page of this book, or a page without a printed number or with one that is used twice.
    """
    chapters: dict[Key, list[Page]] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
                source, ch_id, lang = row["source"], row["looma"]["ch_id"][0], row["looma"]["lang"]
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise ConfigError(f"{path} line {number}: not a page of an ingest run ({error!r})") from error
            if source["ft"] != "chapter" or not ch_id.startswith(prefix):
                continue
            if not source.get("printed_page"):
                raise ConfigError(f"{ch_id} {lang}: PDF page {source['pdf_page']} has no printed number")
            chapters.setdefault((ch_id, lang), []).append(
                Page(source["pdf_page"], int(source["printed_page"]), row["text"]))
    if not chapters:
        raise ConfigError(f"{path} has no chapter of {prefix!r}")
    for (ch_id, lang), pages in chapters.items():
        pages.sort(key=lambda page: page.pdf_page)
        if len({page.printed for page in pages}) < len(pages):
            raise ConfigError(f"{ch_id} {lang}: a printed number is used twice")
    return OrderedDict(sorted(chapters.items()))


def _plain(text: str) -> str:
    """Lower case, one form for every letter, and without the invisible joiners that Nepali text has in places."""
    return re.sub("[\u200b-\u200d\u2060\ufeff]", "", unicodedata.normalize("NFC", text)).lower()


def on_page(name: str, text: str) -> bool:
    """True when every longer word of the name stands on the page, with or without an ending ("Mendel", "Mendel's")."""
    page = _plain(text)
    words = [word for word in re.split(r"[^\w\u0900-\u097F]+", _plain(name)) if len(word) >= SHORT]
    return all(word in page or NEPALI_ENDING.sub("", word) in page for word in words if word not in SMALL_WORDS)


def check_names(outline: dict[str, list[Row]], book: dict[Key, list[Page]]) -> list[str]:
    """One message for every topic or key word that its start page doesn't name."""
    problems = []
    for ch_id, rows in outline.items():
        for lang, language in (("en", "English"), ("np", "Nepali")):
            text = {page.printed: page.text for page in book.get((ch_id, lang), [])}
            for row in rows:
                name, number = (row.title_np, row.page_np) if lang == "np" else (row.title, row.page)
                if number in text and not on_page(name, text[number]):
                    problems.append(f"{ch_id} page {number}: {name!r} is not on the {language} page")
    return problems


def collect_questions(outline: dict[str, list[Row]], book: dict[Key, list[Page]],
                      run_id: str) -> tuple[list[Question], list[str]]:
    """The multiple-choice questions of every exercise in the topic list, and what is wrong with them."""
    questions, problems = [], []
    for ch_id, rows in outline.items():
        found = sections(rows)
        for position, row in enumerate(found):
            if row.kind != EXERCISE:
                continue
            after = found[position + 1] if position + 1 < len(found) else None
            editions = []
            for lang in LANGUAGES:
                start, end = ((row.page_np, after and after.page_np) if lang == "np" else
                              (row.page, after and after.page))
                pages = sorted(book.get((ch_id, lang), []), key=lambda page: page.printed)
                editions.append(find_questions([(page.printed, page.text) for page in pages
                                                if start <= page.printed and (not end or page.printed < end)], lang))
            some, wrong = pair_questions(run_id, ch_id, row.page, *editions)
            questions += some
            problems += wrong or ([] if some else [f"{ch_id}: no question found in the exercise on page {row.page}"])
    return questions, problems


def explain(questions: list[Question], answers: dict[str, Answer], outline: dict[str, list[Row]],
            book: dict[Key, list[Page]], run_dir: str, models_dir: str, threads: int) -> list[Answer]:
    """Fills the page that explains each answer: the lesson page closest to the question and its right option.

    This is a first guess that has to be read and corrected: in the Grade 10 Science book 93 of 139 were right
    (docs/experiments/2026-12-27-topic-match.md). The Nepali page follows from the English one. A question without an
    English answer is looked up by its own words. An answer whose made_by already says where its page comes from is left
    alone, because that may be a correction ("page: read").

    Raises:
        ConfigError: the embedding run or its model can't be used.
    """
    profile = run_profile(run_dir)
    wanted = [question for question in questions
              if question.id in answers and PAGE_SOURCE not in answers[question.id].made_by]
    if not wanted:
        return list(answers.values())
    chapters = sorted({question.ch_id for question in wanted})
    chunks, vectors = chapter_vectors(run_dir, chapters)
    texts = []
    for question in wanted:
        right = answers[question.id].answer
        texts.append(f"{question.text} {question.words('en')[1][right - 1]}" if right else question.text)
    asked = ItemVectors(profile, os.path.join(models_dir, profile.name), threads, None).get(texts)
    found = dict(answers)
    for question, vector in zip(wanted, asked):
        position, pages = chapters.index(question.ch_id), book[question.ch_id, "en"]
        page, _ = best_page(chunks[position], vectors[position], vector, pages[0].pdf_page, len(pages))
        printed = pages[page - 1].printed
        found[question.id] = replace(answers[question.id], page=printed,
                                     page_np=nepali_page(sections(outline[question.ch_id]), printed),
                                     made_by=f"{answers[question.id].made_by}{PAGE_SOURCE}{profile.name}")
    return list(found.values())


def prepare(args: argparse.Namespace) -> int:
    """Checks the outline, prints what is found and, with --write, writes the files. Returns the exit code."""
    if args.explain and not args.models_dir:
        raise ConfigError("--explain needs --models-dir")
    book = read_book(args.pages, args.book)
    outline = read_outline(os.path.join(args.outline, TOPICS_FILE))
    pages = {key: ChapterPages(tuple(page.printed for page in found)) for key, found in book.items()}
    check_starts(outline, pages)
    run_id = args.run_id or f"{datetime.date.today():%Y-%m-%d}_outline_{args.book}"
    for (ch_id, lang), found in pages.items():
        if found.printed != found.numbers:
            print(f"{ch_id} {lang}: {' '.join(map(str, found.printed))} (the PDF is not in book order)")
        if found.numbers[-1] - found.numbers[0] >= len(found.numbers):
            print(f"{ch_id} {lang}: pages are missing between {found.numbers[0]} and {found.numbers[-1]}")
    questions, wrong = collect_questions(outline, book, run_id)
    problems = [f"{ch_id}: no topic list" for ch_id in sorted({ch_id for ch_id, _ in book} - set(outline))]
    problems += check_names(outline, book) + wrong
    print("\n".join(problems))
    files = [PAGES_FILE, QUESTIONS_FILE]
    if args.explain:
        answers = explain(questions, read_answers(args.outline, {question.id: question for question in questions}),
                          outline, book, args.explain, args.models_dir, args.threads)
        files.append(ANSWERS_FILE)
    if args.write:
        existing = [name for name in files if os.path.exists(os.path.join(args.outline, name))]
        if existing and not args.replace:
            raise ConfigError(f"{', '.join(existing)} in {args.outline} exists; add --replace to overwrite it")
        write_pages(os.path.join(args.outline, PAGES_FILE), pages, run_id, replace=True)
        write_table(os.path.join(args.outline, QUESTIONS_FILE), questions, Question, replace=True)
        if args.explain:
            write_table(os.path.join(args.outline, ANSWERS_FILE), answers, Answer, replace=True)
    rows = [row for found in outline.values() for row in found]
    print(f"run_id={run_id} chapters={len(outline)} sections={sum(row.kind != WORD for row in rows)} "
          f"words={sum(row.kind == WORD for row in rows)} questions={len(questions)} "
          f"complete_en={sum(q.complete('en') for q in questions)} complete_np={sum(q.complete('np') for q in questions)} "
          f"problems={len(problems)} output={args.outline if args.write else 'none (dry run)'}")
    return 1 if problems else 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Prepare a textbook's outline (dry run by default).")
    parser.add_argument("--book", required=True, help="textbook prefix, such as 10S")
    parser.add_argument("--pages", required=True, help="pages.jsonl of a PDF ingest run")
    parser.add_argument("--outline", required=True, help="folder with topics.csv; the other files are written there")
    parser.add_argument("--explain", help="embedding run that finds the page explaining each answer")
    parser.add_argument("--models-dir", help="folder with one folder per model, for --explain")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--write", action="store_true", help="write the files")
    parser.add_argument("--replace", action="store_true", help="allow --write to replace existing files")
    parser.add_argument("--run-id", help="override the generated run id")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        return prepare(parse_args(argv))
    except (ConfigError, ReviewError, EmbeddingError, OSError) as error:
        logger.error("%s", error)
    return 2


if __name__ == "__main__":
    sys.exit(main())
