"""Suggest library resources for the topics of a textbook's chapters, each with the page it fits best.

What: takes the library items of the book's subject, compares them with every topic of every chapter in two steps (a
small model picks a shortlist, a larger one orders it), and writes the suggestions for people to review.
Why: teachers need the right video or page while they teach a topic; most chapters have almost none linked. This is
stage A of "Chapter-wise content matching" (docs/chapter-matching.md).
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.match_chapters --book 10S --models-dir ~/models \\
        --shortlist-vectors data/vectors/<run of the small model> --rank-vectors data/vectors/<run of the larger one> \\
        --outline eval/chapter-outlines/science-10-v1                 # dry run: prints the lists, writes no file
    ... --set eval/chapter-links/science-10-v2.csv --write            # writes the suggestion file
    ... --score topic                                                 # another option of the comparison of 2026-12-27
    Without --outline it makes 10 suggestions per chapter, as set science-10-v1 was made.
    python -m appai.cli.match_chapters --set eval/chapter-links/science-10-v2.csv --decisions data/chapter-links \\
        --export decisions.csv                                        # reviewers' answers as one table
Inputs: MONGO_URI (default mongodb://localhost:47017), MONGO_DB (looma): activities, chapters and textbooks, read
only; two embedding runs of the same chunks (appai/cli/embed_chunks.py); local model folders; the topic list and page
numbers of the book (appai/cli/chapter_outline.py).
Outputs: with --write, the suggestion file (schema: appai/common/chapter_links.py). With --cache, item vectors, so a
second run takes seconds instead of minutes. With --export, one CSV.
Side effects: local files only. MongoDB is only read. No downloads.
Exit codes: 0 done; 1 a chapter got no suggestion; 2 a setting is wrong or the data can't be read.
"""

import os

# Set before any model library is imported: a missing model must fail, not be downloaded.
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import csv
import datetime
import gc
import hashlib
import logging
import re
import sys
import time
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from ..common.chapter_links import (PROPOSED, Suggestion, export_rows, progress, read_decisions, read_suggestions,
                                    write_suggestions)
from ..common.chapter_match import (CUTOFFS, ITEM_TYPES, PER_TOPIC, Item, best_page, centroid_similarity,
                                    chapter_similarity, clean_pool, grade_check, hub, hub_corrected, page_in_topic, pick,
                                    pick_by_topic, shortlist, topic_chunks, topic_scores)
from ..common.chapter_outline import (PAGES_FILE, TOPICS_FILE, check_starts, read_outline, read_pages, sections,
                                      topic_pages)
from ..common.chunk_embeddings import EmbeddingError, check_vectors, load_embeddings, read_vectors
from ..common.embedding_profiles import PROFILES, Profile
from ..common.page_metadata import chapter_grade, chapter_prefix
from ..common.review_log import ReviewError

logger = logging.getLogger(__name__)

DEFAULT_MONGO_URI = "mongodb://localhost:47017"   # Makefile:12
MONGO_TIMEOUT_MS = 5000
SHORTLIST_SIZE = 25          # per chapter and view; the probe's larger model never needed more
TOPIC_SHORTLIST = 10         # per topic and view: more than twice what a topic can show
DEFAULT_COUNT = 10           # suggestions per chapter without an outline: two screens of cards
BATCH = 500                  # texts between two progress lines
RUN_NAME = re.compile(r"_(?P<profile>[^_]+)$")     # an embedding run ends in its profile's name


class ConfigError(Exception):
    """A setting is wrong or an input can't be used (exit code 2)."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments; environment variables give the defaults."""
    parser = argparse.ArgumentParser(description="Suggest resources for a textbook's chapters (dry run by default).")
    parser.add_argument("--book", help="textbook prefix, such as 10S")
    parser.add_argument("--shortlist-vectors", help="embedding run of the small model")
    parser.add_argument("--rank-vectors", help="embedding run of the larger model")
    parser.add_argument("--models-dir", default=os.environ.get("MODELS_DIR"), help="folder with one folder per model")
    parser.add_argument("--outline", help="folder with topics.csv and pages.csv: suggest per topic")
    parser.add_argument("--per-topic", type=int, default=PER_TOPIC, help="most suggestions for one topic")
    parser.add_argument("--score", choices=sorted(CUTOFFS), default="name", help="how a topic is compared with an item")
    parser.add_argument("--cutoff", type=float, help="lowest score of a suggestion (default: the tested one)")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="suggestions per chapter without --outline")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--cache", help="folder that keeps item vectors between runs")
    parser.add_argument("--set", help="suggestion file (CSV)")
    parser.add_argument("--write", action="store_true", help="write the suggestion file")
    parser.add_argument("--replace", action="store_true", help="allow --write to replace an existing file")
    parser.add_argument("--run-id", help="override the generated run id")
    parser.add_argument("--decisions", help="folder with the reviewers' decisions, for --export")
    parser.add_argument("--export", help="write the reviewers' answers to this CSV and stop")
    parser.add_argument("--mongo-uri", default=os.environ.get("MONGO_URI", DEFAULT_MONGO_URI))
    parser.add_argument("--mongo-db", default=os.environ.get("MONGO_DB", "looma"))
    return parser.parse_args(argv)


def run_profile(run_dir: str) -> Profile:
    """The model of an embedding run, from the run's name.

    Raises:
        ConfigError: the name doesn't end in a known model.
    """
    match = RUN_NAME.search(os.path.basename(os.path.normpath(run_dir)))
    profile = PROFILES.get(match["profile"]) if match else None
    if profile is None:
        raise ConfigError(f"{run_dir}: the folder name must end in one of {', '.join(sorted(PROFILES))}")
    return profile


def chapter_vectors(run_dir: str, chapter_ids: list[str]) -> tuple[list[list[dict]], list[np.ndarray]]:
    """The English chunks of each chapter and their vectors.

    Raises:
        ConfigError: the run can't be read, or a chapter has no chunks in it.
    """
    try:
        chunks, vectors = read_vectors(run_dir)
    except (OSError, EmbeddingError, KeyError) as error:
        raise ConfigError(f"can't read the vectors in {run_dir}: {error}") from error
    rows: dict[str, list[int]] = {chapter: [] for chapter in chapter_ids}
    for number, chunk in enumerate(chunks):
        if chunk["ft"] == "chapter" and chunk["lang"] == "en" and chunk["ch_id"][0] in rows:
            rows[chunk["ch_id"][0]].append(number)
    missing = [chapter for chapter, numbers in rows.items() if not numbers]
    if missing:
        raise ConfigError(f"{run_dir} has no English text for {', '.join(missing)}")
    return [[chunks[n] for n in numbers] for numbers in rows.values()], [vectors[n] for n in rows.values()]


class ItemVectors:
    """Item vectors of one model, computed when first needed and optionally kept in a cache file."""

    def __init__(self, profile: Profile, model_dir: str, threads: int, cache: str | None):
        self._profile, self._model_dir, self._threads = profile, model_dir, threads
        self._file = os.path.join(cache, f"items_{profile.name}.npz") if cache else None
        self._known: dict[str, np.ndarray] = {}
        if self._file and os.path.exists(self._file):
            with np.load(self._file, allow_pickle=False) as stored:
                self._known = dict(zip(stored["keys"].tolist(), stored["vectors"]))

    def _key(self, text: str) -> str:
        # The model revision is part of the key, so vectors of an older model are never reused.
        return hashlib.sha256(f"{self._profile.revision}\n{text}".encode()).hexdigest()

    def get(self, texts: list[str]) -> np.ndarray:
        """Unit vectors of the texts, one row each.

        Raises:
            ConfigError: the model can't be loaded.
            EmbeddingError: the model returned a bad vector.
        """
        keys = [self._key(text) for text in texts]
        missing = {key: text for key, text in zip(keys, texts) if key not in self._known}
        if missing:
            try:
                model = load_embeddings(self._profile, self._model_dir, self._threads)
            except (OSError, ValueError, ImportError) as error:
                raise ConfigError(f"can't load {self._profile.name}: {error}") from error
            started, names = time.monotonic(), list(missing)
            for start in range(0, len(names), BATCH):
                part = names[start:start + BATCH]
                vectors = check_vectors(model.embed_documents([missing[key] for key in part]), len(part), self._profile)
                self._known.update(zip(part, vectors))
                logger.info("%s: %d of %d items, %.0f s", self._profile.name, start + len(part), len(names),
                            time.monotonic() - started)
            del model
            gc.collect()     # the second model must not wait for the first one's memory
            self._save()
        return np.stack([self._known[key] for key in keys])

    def _save(self) -> None:
        if self._file:
            os.makedirs(os.path.dirname(self._file), exist_ok=True)
            part = self._file + ".part.npz"      # np.savez adds .npz to any other ending
            np.savez(part, keys=np.array(list(self._known)), vectors=np.stack(list(self._known.values())))
            os.replace(part, self._file)


def read_book(db, prefix: str) -> tuple[dict, list[dict]]:
    """The textbook and its chapters that have English pages, in order.

    Raises:
        ConfigError: no such book, or it has no English file or chapters.
    """
    book = db.textbooks.find_one({"prefix": prefix})
    if not book or not book.get("fn") or not book.get("subject"):
        raise ConfigError(f"no textbook with an English file for {prefix!r}")
    chapters = [c for c in db.chapters.find({}) if chapter_prefix(c["_id"]) == prefix and c.get("pn") and c.get("len")]
    if not chapters:
        raise ConfigError(f"no chapters with English pages for {prefix!r}")
    return book, sorted(chapters, key=lambda chapter: chapter["_id"])


@dataclass(frozen=True)
class Topic:
    """One topic of a chapter, as the comparison needs it."""

    title: str
    text: str                   # what the model reads: title and chapter, because "Blood" alone says little
    pages: frozenset[int]       # its English pages in the book's file


def _line(value: str | None) -> str:
    return " ".join((value or "").split())


def read_topics(folder: str, chapters: list[dict]) -> list[list[Topic]]:
    """The topics of every chapter, without its exercises.

    Raises:
        ConfigError: a chapter has no topics or page numbers, or not as many pages as in Looma.
        ReviewError: a file is not valid.
        OSError: a file can't be read.
    """
    outline, printed = read_outline(os.path.join(folder, TOPICS_FILE)), read_pages(os.path.join(folder, PAGES_FILE))
    check_starts(outline, printed)
    result = []
    for chapter in chapters:
        rows, pages = outline.get(chapter["_id"]), printed.get((chapter["_id"], "en"))
        if not rows or len(pages.printed) != chapter["len"]:
            raise ConfigError(f"{folder}: {chapter['_id']} has no topics, or not the {chapter['len']} pages Looma gives it")
        in_file = {number: chapter["pn"] + n for n, number in enumerate(pages.printed)}
        found = sections(rows)
        result.append([Topic(found[position].title, f"{found[position].title}. {_line(chapter.get('dn'))}",
                             frozenset(in_file[number] for number in numbers))
                       for position, numbers in topic_pages(rows, pages.numbers).items()])
    return result


def suggestion(book: dict, chapter: dict, item: Item, run_id: str, rank: int, page: int, page_score: float,
               score: float) -> Suggestion:
    """The row of the suggestion file for one item of one chapter; `page` is a page in the book's file."""
    folder, grade = book.get("fp") or "", chapter_grade(chapter["_id"])
    return Suggestion(
        run_id=run_id, ch_id=chapter["_id"], chapter_title=_line(chapter.get("dn")),
        chapter_title_np=_line(chapter.get("ndn")), grade=grade,
        book_en=folder + book["fn"], first_page_en=chapter["pn"], pages_en=chapter["len"],
        book_np=folder + book["nfn"] if book.get("nfn") and chapter.get("npn") else "",
        first_page_np=chapter.get("npn") or 0, pages_np=chapter.get("nlen") or 0, rank=rank,
        item_id=item.item_id, ft=item.ft, src=item.src, title=item.title, title_np=item.title_np,
        lang=item.lang, file=item.file, thumb=item.thumb, grade_lo=item.grade_lo, grade_hi=item.grade_hi,
        grade_check=grade_check(item.grade_lo, item.grade_hi, grade), page=page - chapter["pn"] + 1,
        page_score=round(page_score, 4), score=round(score, 4),
        linked_in_looma="yes" if chapter["_id"] in item.linked else "no", status=PROPOSED)


def match(book: dict, chapters: list[dict], items: list[Item], small: ItemVectors, large: ItemVectors,
          small_run: str, large_run: str, count: int, run_id: str) -> list[Suggestion]:
    """Ranks the items for every chapter as a whole: how set science-10-v1 was made."""
    ids = [chapter["_id"] for chapter in chapters]
    _, small_chapters = chapter_vectors(small_run, ids)
    chunks, large_chapters = chapter_vectors(large_run, ids)
    texts = [item.text for item in items]
    vectors = small.get(texts)
    lists = shortlist([hub_corrected(chapter_similarity(small_chapters, vectors)),
                       hub_corrected(centroid_similarity(small_chapters, vectors))], SHORTLIST_SIZE)
    wanted = sorted({i for candidates in lists for i in candidates})
    vectors = large.get([texts[i] for i in wanted])
    column = {i: n for n, i in enumerate(wanted)}
    scores = hub_corrected(chapter_similarity(large_chapters, vectors))
    pool = [items[i] for i in wanted]
    result = []
    for n, chapter in enumerate(chapters):
        chosen = pick([column[i] for i in lists[n]], scores[n], pool, count)
        for rank, i in enumerate(chosen, start=1):
            page, page_score = best_page(chunks[n], large_chapters[n], vectors[i], chapter["pn"], chapter["len"])
            result.append(suggestion(book, chapter, pool[i], run_id, rank, chapter["pn"] + page - 1, page_score,
                                     float(scores[n][i])))
    return result


@dataclass(frozen=True)
class ChapterScores:
    """One model's comparison of a chapter's topics with the items."""

    chunks: list[dict]
    vectors: np.ndarray
    rows: list[list[int]]               # the chunks of each topic
    scores: dict[str, np.ndarray]       # by kind of topic_scores(): topic by item


def score_topics(run_dir: str, chapters: list[dict], topics: list[list[Topic]], names: np.ndarray, items: np.ndarray,
                 kinds: Collection[str]) -> tuple[list[ChapterScores], list[np.ndarray]]:
    """Compares every topic with every item, using one model.

    Args:
        run_dir: the model's embedding run of the book.
        chapters: the chapters.
        topics: the topics of each chapter.
        names: the vectors of Topic.text, all chapters after each other.
        items: the item vectors.
        kinds: which scores to return.

    Returns:
        (the comparison of each chapter, the vectors of each chapter's chunks).
    """
    chunks, vectors = chapter_vectors(run_dir, [chapter["_id"] for chapter in chapters])
    whole = chapter_similarity(vectors, items)
    h, result, first = hub(whole), [], 0
    for n, found in enumerate(topics):
        rows = [topic_chunks(chunks[n], topic.pages) for topic in found]
        # A topic without text (a page that is only a picture) scores lowest, so it gets nothing.
        nothing = np.full(len(items), -np.inf)
        own = np.stack([chapter_similarity([vectors[n][r]], items)[0] if r else nothing for r in rows])
        closest = np.stack([(vectors[n][r] @ items.T).max(axis=0) if r else nothing for r in rows])
        named = names[first:first + len(found)] @ items.T
        first += len(found)
        result.append(ChapterScores(chunks[n], vectors[n], rows, {
            kind: topic_scores(kind, own, named, closest, 2 * whole[n] - h, h) for kind in kinds}))
    return result, vectors


def match_topics(book: dict, chapters: list[dict], topics: list[list[Topic]], items: list[Item], small: ItemVectors,
                 large: ItemVectors, small_run: str, large_run: str, per_topic: int, cutoff: float, score: str,
                 run_id: str) -> list[Suggestion]:
    """Ranks the items for every topic. An item is suggested once per chapter, in its best topic."""
    texts, names = [item.text for item in items], [topic.text for found in topics for topic in found]
    vectors = small.get(texts)
    views, chapter_chunks = score_topics(small_run, chapters, topics, small.get(names), vectors, ("name", "topic"))
    lists = shortlist([hub_corrected(chapter_similarity(chapter_chunks, vectors)),
                       hub_corrected(centroid_similarity(chapter_chunks, vectors))], SHORTLIST_SIZE)
    lists = [sorted({*candidates, *(i for row in shortlist(list(view.scores.values()), TOPIC_SHORTLIST) for i in row)})
             for candidates, view in zip(lists, views)]
    wanted = sorted({i for candidates in lists for i in candidates})
    vectors = large.get([texts[i] for i in wanted])
    column = {i: n for n, i in enumerate(wanted)}
    views, _ = score_topics(large_run, chapters, topics, large.get(names), vectors, (score,))
    result = []
    for chapter, found, candidates, view in zip(chapters, topics, lists, views):
        columns = [column[i] for i in candidates]
        scores = view.scores[score][:, columns]
        cards = pick_by_topic(scores, [items[i] for i in candidates], per_topic, cutoff)
        for rank, (t, i) in enumerate(cards, start=1):
            page, page_score = page_in_topic(view.chunks, view.vectors, vectors[columns[i]], view.rows[t], found[t].pages)
            result.append(suggestion(book, chapter, items[candidates[i]], run_id, rank, page, page_score,
                                     float(scores[t, i])))
    return result


def print_lists(suggestions: list[Suggestion], chapters: list[dict], topics: list[list[Topic]] | None) -> int:
    """Prints the suggestions, chapter by chapter; this is the dry run's result. Returns how many topics have one."""
    by_chapter: dict[str, list[Suggestion]] = {}
    for s in suggestions:
        by_chapter.setdefault(s.ch_id, []).append(s)
    filled = 0
    for n, chapter in enumerate(chapters):
        rows = by_chapter.get(chapter["_id"], [])
        print(f"\n{chapter['_id']} {_line(chapter.get('dn'))} ({chapter['len']} pages)")
        groups = [(None, rows)] if topics is None else [
            (topic.title, [s for s in rows if chapter["pn"] + s.page - 1 in topic.pages]) for topic in topics[n]]
        for title, group in groups:
            if title is not None:
                print(f"  {title}{'' if group else ': nothing'}")
                filled += bool(group)
            for s in group:
                print(f"  {s.rank:2d}. p{s.page:<3d} {s.ft:5s} grade {s.grade_check:7s} {s.title[:70]}"
                      f"{' [linked]' if s.linked_in_looma == 'yes' else ''}")
    return filled


def suggest(args: argparse.Namespace, db) -> int:
    """Makes the suggestions and, with --write, stores them. Returns the exit code."""
    missing = [f"--{name.replace('_', '-')}" for name in ("book", "shortlist_vectors", "rank_vectors", "models_dir")
               if not getattr(args, name)]
    if missing or (args.write and not args.set):
        raise ConfigError(f"missing: {', '.join(missing or ['--set'])}")
    if args.write and os.path.exists(args.set) and not args.replace:
        raise ConfigError(f"{args.set} exists; add --replace to overwrite it")
    started = time.monotonic()
    small, large = run_profile(args.shortlist_vectors), run_profile(args.rank_vectors)
    book, chapters = read_book(db, args.book)
    topics = read_topics(args.outline, chapters) if args.outline else None
    items, dropped = clean_pool(db.activities.find({"ft": {"$in": list(ITEM_TYPES)}}), book["subject"])
    if not items:
        raise ConfigError(f"no library items for {book['subject']}")
    logger.info("%d chapters, %d items to compare; left out: %s", len(chapters), len(items), dict(dropped))
    run_id = args.run_id or f"{datetime.date.today():%Y-%m-%d}_chapter-match_{args.book}"
    vectors = [ItemVectors(p, os.path.join(args.models_dir, p.name), args.threads, args.cache) for p in (small, large)]
    runs = args.shortlist_vectors, args.rank_vectors
    if topics is None:
        suggestions = match(book, chapters, items, *vectors, *runs, args.count, run_id)
    else:
        cutoff = CUTOFFS[args.score] if args.cutoff is None else args.cutoff
        suggestions = match_topics(book, chapters, topics, items, *vectors, *runs, args.per_topic, cutoff, args.score,
                                   run_id)
    filled = print_lists(suggestions, chapters, topics)
    if args.write:
        write_suggestions(args.set, suggestions, args.replace)
    empty = {c["_id"] for c in chapters} - {s.ch_id for s in suggestions}
    print(f"\nrun_id={run_id} chapters={len(chapters)} items={len(items)} suggestions={len(suggestions)} "
          f"{f'topics={filled}/{sum(map(len, topics))} score={args.score} cutoff={cutoff} ' if topics else ''}"
          f"grades={dict(Counter(s.grade_check for s in suggestions))} empty_chapters={sorted(empty)} "
          f"duration_s={time.monotonic() - started:.0f} output={args.set if args.write else 'none (dry run)'}")
    return 1 if empty else 0


def export(args: argparse.Namespace) -> int:
    """Writes the reviewers' answers as one table. Returns the exit code."""
    if not args.set or not args.decisions:
        raise ConfigError("--export needs --set and --decisions")
    suggestions = read_suggestions(args.set)
    folder = os.path.join(args.decisions, os.path.splitext(os.path.basename(args.set))[0])
    decisions = read_decisions(folder)
    rows = export_rows(suggestions, decisions)
    if not rows:
        raise ConfigError(f"{args.set} has no suggestions")
    with open(args.export, "x", encoding="utf-8-sig", newline="") as handle:   # the BOM lets Excel show Nepali
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(" ".join(f"{name}={value}" for name, value in progress(suggestions, decisions).items()),
          f"output={args.export}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        if args.export:
            return export(args)
        with MongoClient(args.mongo_uri, serverSelectionTimeoutMS=MONGO_TIMEOUT_MS) as client:
            return suggest(args, client[args.mongo_db])
    except PyMongoError as error:
        logger.error("cannot read Mongo at %s: %s", args.mongo_uri, error)
    except (ConfigError, ReviewError, EmbeddingError, OSError) as error:
        logger.error("%s", error)
    return 2


if __name__ == "__main__":
    sys.exit(main())
