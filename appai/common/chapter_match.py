"""Match a chapter's topics to the library items about them, and each item to the page where it fits best.

What: the rules behind the "Resources" suggestions: which library items may be suggested, how a chapter or one of its
topics is compared with an item, which topic and page an item belongs to and whether its grade fits. Every function
here is pure.
Why: 1,630 of Looma's 1,844 chapters have fewer than five linked items (local looma-db, 2026-12-26), while the library
holds about 12,000 PDFs, videos and web pages. The rules come from the probe of 2026-12-26 and the comparison per topic
of 2026-12-27 (docs/experiments/2026-12-26-chapter-match.md and 2026-12-27-topic-match.md).
How: imported by appai/cli/match_chapters.py; no command of its own.
Inputs: activity documents (read only), chapter chunks and their vectors, item vectors.
Outputs: plain Python values; the CLI writes them.
Side effects: none. Curated fields (ch_id, cl_lo, cl_hi, key1-key4, ...) are only read.

The comparison, in one line per step:
    X[c, i]  mean of the 3 chapter chunks closest to item i           one passing mention is not enough
    H[i]     mean of item i's 5 best chapters in X                    high for an item that is close to every chapter
    S[c, i]  2 * X[c, i] - H[i]                                       so such an item loses
For a topic, X is taken over the topic's own chunks; H stays the same, because a chapter's topics resemble each other.
"""

import re
from collections import Counter
from collections.abc import Set
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np

from .page_metadata import item_grade, normalize_ch_ids

ITEM_TYPES = ("video", "html", "pdf")
SUBJECT_KEYS = ("key1", "key2", "key3", "key4")
CONTENT_PREFIX = "../content/"
# Looma's own default folders when an activity has no fp (Looma-II includes/looma-utilities.php, filepath switch).
DEFAULT_FOLDERS = {"video": "videos/", "html": "html/", "pdf": "pdfs/"}
SKIPPED_SOURCES = ("KDDS",)     # one-word sign-language videos: 1,200+ near-identical entries that match everything
TOP_CHUNKS = 3                  # chunks averaged into X
HUB_CHAPTERS = 5                # chapters averaged into the correction
GRADE_NEAR = 2                  # an item this many grades away may still fit; further away it is marked "far"
PER_TOPIC = 4                   # cards for one topic: what one screen shows without scrolling
# The ways to score a topic, each with the lowest score of a card. "name" won the comparison of 2026-12-27; the others
# stay so that it can be run again. The numbers were chosen on three chapters and hold for one larger model only
# (embeddinggemma-2-int8): another model needs its own.
CUTOFFS = {"name": 0.88, "topic": 0.78, "chapter": 0.82}
# Words that only mark a variant ("Density Guide", "Density Basics"), so that variants count as one title.
VARIANT_WORDS = re.compile(r"\b(guide|lab|basics|intro|en|np)\b")
# Exercise text names every topic of its section, so items match it well, but a class needs them where the topic is
# taught. The phrases are the ones the Grade 10 Science book uses. An exercise opens with multiple-choice questions.
EXERCISE_START = re.compile(r"choose the (?:correct|right|best) (?:option|answer)|^\s*exercise\s*$", re.I | re.M)
EXERCISE_PART = re.compile(
    r"answer the following|give reasons?\s*:|write (?:any \w+ )?(?:the )?differences? between|differentiate between"
    r"|\[\s*(?:ans|answer)\b", re.I)
# What starts teaching again after an exercise: a numbered section ("4.8 Genetics") or an activity.
LESSON_START = re.compile(r"^\s*\d{1,2}\.\d{1,2}\s+[A-Z][a-z]|^\s*activity\s+\d|\bobjective\s*:", re.I | re.M)
LIST_ITEM = re.compile(r"(?m)^\s*(?:[a-z]|[ivx]+)\s*[.)]\s")
EXERCISE_QUESTIONS, EXERCISE_LIST_ITEMS = 4, 3


@dataclass(frozen=True)
class Item:
    """One library entry that may be suggested. `file` and `thumb` are relative to Looma's content folder."""

    item_id: str
    ft: str
    title: str
    title_np: str
    src: str
    lang: str
    keys: tuple[str, ...]
    file: str
    thumb: str
    grade_lo: int | None
    grade_hi: int | None
    linked: frozenset[str]      # chapter ids linked by hand (ch_id and nch_id)

    @property
    def text(self) -> str:
        """What the model reads: title and subject path. Most items have no other text in Looma."""
        path = " > ".join(self.keys)
        return f"{self.title}. {path}" if path else self.title


def content_path(folder, name, ft: str) -> str | None:
    """Path of a file inside the content folder, or None when it has no name or lies outside the folder."""
    if not isinstance(name, str) or not name.strip():
        return None
    stored = folder if isinstance(folder, str) and folder.strip() else CONTENT_PREFIX + DEFAULT_FOLDERS[ft]
    if not stored.startswith(CONTENT_PREFIX):
        return None
    path = PurePosixPath(stored.removeprefix(CONTENT_PREFIX)) / name
    return None if path.is_absolute() or ".." in path.parts else str(path)


def thumb_path(document: dict, file: str) -> str:
    """Thumbnail path: the activity's own "thumb", else Looma's rule <file without extension>_thumb.jpg."""
    own = document.get("thumb")
    if isinstance(own, str) and own.startswith(CONTENT_PREFIX) and ".." not in own.removeprefix(CONTENT_PREFIX):
        return own.removeprefix(CONTENT_PREFIX)
    return file.rsplit(".", 1)[0] + "_thumb.jpg"


def read_item(document: dict) -> tuple[Item | None, str | None]:
    """Turns an activity document into an Item.

    Returns:
        (item, None), or (None, why it can't be suggested).
    """
    ft = document.get("ft")
    if ft not in ITEM_TYPES:
        return None, "type"
    title = document.get("dn")
    if not isinstance(title, str) or not title.strip():
        return None, "no title"
    if document.get("src") in SKIPPED_SOURCES:
        return None, "sign-language word video"
    file = content_path(document.get("fp"), document.get("fn"), ft)
    if file is None:
        return None, "no file in the content folder"
    grade = item_grade(document)
    linked = {*normalize_ch_ids(document), *normalize_ch_ids({"ch_id": document.get("nch_id")})}
    title_np = document.get("ndn")
    return Item(
        item_id=str(document["_id"]), ft=ft, title=" ".join(title.split()),
        title_np=" ".join(title_np.split()) if isinstance(title_np, str) else "",
        src=str(document.get("src") or ""), lang=str(document.get("lang") or ""),
        keys=tuple(document[key].strip() for key in SUBJECT_KEYS
                   if isinstance(document.get(key), str) and document[key].strip()),
        file=file, thumb=thumb_path(document, file), grade_lo=grade["lo"], grade_hi=grade["hi"],
        linked=frozenset(linked)), None


def clean_pool(documents, subject: str) -> tuple[list[Item], Counter]:
    """Items that may be suggested for a book: usable, one per file, of the book's subject or with no subject.

    When a file has several entries, the one with the most links and subject keys is kept and gets the links of all.

    Args:
        documents: activity documents.
        subject: the book's subject as in key1, any case ("Science").

    Returns:
        (items sorted by id, how many entries were left out by reason).
    """
    by_file: dict[str, list[Item]] = {}
    dropped: Counter = Counter()
    for document in documents:
        item, reason = read_item(document)
        if item is None:
            dropped[reason] += 1
        else:
            by_file.setdefault(item.file, []).append(item)
    items = []
    for group in by_file.values():
        keep = max(group, key=lambda item: (len(item.linked), len(item.keys), item.item_id))
        dropped["repeat of a file"] += len(group) - 1
        if keep.keys and document_subject(keep) != subject.strip().lower():
            dropped["other subject"] += 1
            continue
        linked = frozenset().union(*(item.linked for item in group))
        items.append(Item(**{**keep.__dict__, "linked": linked}))
    return sorted(items, key=lambda item: item.item_id), dropped


def document_subject(item: Item) -> str:
    """The item's subject (its first subject key) in lower case, "" when it has none."""
    return item.keys[0].lower() if item.keys else ""


def title_family(title: str) -> str:
    """Title without case, punctuation and variant words: "pH Scale: Basics" and "pH Scale Guide" are one family."""
    plain = re.sub(r"[^\w]+", " ", VARIANT_WORDS.sub(" ", title.lower())).strip()
    return plain or title.strip().lower()


def chapter_similarity(chapters: list[np.ndarray], items: np.ndarray) -> np.ndarray:
    """X: for each chapter and item, the mean similarity of the TOP_CHUNKS chapter chunks closest to the item.

    Args:
        chapters: one array of unit chunk vectors per chapter.
        items: unit item vectors, one per row.

    Raises:
        ValueError: a chapter has no chunks.
    """
    if any(len(vectors) == 0 for vectors in chapters):
        raise ValueError("a chapter has no chunks")
    return np.stack([np.sort(vectors @ items.T, axis=0)[-TOP_CHUNKS:].mean(axis=0) for vectors in chapters])


def centroid_similarity(chapters: list[np.ndarray], items: np.ndarray) -> np.ndarray:
    """Similarity of each item to the middle of each chapter; a second view used only to build shortlists."""
    centers = np.stack([vectors.mean(axis=0) for vectors in chapters])
    return (centers / np.linalg.norm(centers, axis=1, keepdims=True)) @ items.T


def hub(similarity: np.ndarray) -> np.ndarray:
    """H: how close each item is to its HUB_CHAPTERS best chapters; high for one that is close to all of them."""
    return np.sort(similarity, axis=0)[-min(HUB_CHAPTERS, len(similarity)):].mean(axis=0)


def hub_corrected(similarity: np.ndarray) -> np.ndarray:
    """S: lowers items that are close to many chapters ("The scientific method"), as in CSLS (arXiv:1710.04087)."""
    return 2 * similarity - hub(similarity)


def shortlist(scores: list[np.ndarray], size: int) -> list[list[int]]:
    """For each chapter, the item columns in the best `size` of any of the score tables, sorted by column."""
    lists = []
    for rows in zip(*scores):
        lists.append(sorted({int(i) for row in rows for i in np.argsort(-row, kind="stable")[:size]}))
    return lists


def pick(candidates: list[int], scores: np.ndarray, items: list[Item], count: int) -> list[int]:
    """The best `count` candidates, one per title family, best first."""
    chosen, families = [], set()
    for i in sorted(candidates, key=lambda i: (-scores[i], items[i].item_id)):
        family = title_family(items[i].title)
        if family in families:
            continue
        families.add(family)
        chosen.append(i)
        if len(chosen) == count:
            break
    return chosen


def topic_scores(kind: str, own: np.ndarray, named: np.ndarray, closest: np.ndarray, whole: np.ndarray,
                 h: np.ndarray) -> np.ndarray:
    """How well each item fits each topic of one chapter: one row per topic, one column per item.

    Args:
        kind: "name": the topic's pages and its name count the same. "topic": its pages only. "chapter": the chapter's
            score, given to the topic with the closest text.
        own: X of the topic's own chunks, topic by item.
        named: similarity of the topic's name and the item.
        closest: similarity of the item and its closest chunk in the topic.
        whole: S of the chapter, by item.
        h: hub() by item.
    """
    if kind == "name":
        return own + named - h
    if kind == "topic":
        return 2 * own - h
    scores, columns = np.full(own.shape, -np.inf), np.arange(own.shape[1])
    scores[closest.argmax(axis=0), columns] = whole
    return scores


def pick_by_topic(scores: np.ndarray, items: list[Item], per_topic: int, cutoff: float) -> list[tuple[int, int]]:
    """The cards of one chapter: every item once, in its best topic, and at most per_topic for a topic.

    Args:
        scores: one row per topic, one column per item.
        items: the items, in the order of the columns.
        per_topic: most cards for one topic.
        cutoff: lowest score of a card. A topic without a good item stays empty: that is better than a wrong card.

    Returns:
        (topic row, item column) of every card, best first; one item per title family in the whole chapter.
    """
    best = scores.argmax(axis=0)
    chosen, families, used = [], set(), Counter()
    for i in sorted(range(len(items)), key=lambda i: (-scores[best[i], i], items[i].item_id)):
        topic, family = int(best[i]), title_family(items[i].title)
        if scores[topic, i] < cutoff:
            break
        if family in families:
            continue
        families.add(family)            # also when its topic is full, or a weaker variant would take another topic
        if used[topic] < per_topic:
            used[topic] += 1
            chosen.append((topic, i))
    return chosen


def is_exercise(text: str) -> bool:
    """True for a chunk of end-of-lesson questions: a known phrase, or many questions in a lettered list."""
    if EXERCISE_START.search(text) or EXERCISE_PART.search(text):
        return True
    return text.count("?") >= EXERCISE_QUESTIONS and len(LIST_ITEM.findall(text)) >= EXERCISE_LIST_ITEMS


def teaching_chunks(chunks: list[dict]) -> list[int]:
    """Positions of the chunks that teach.

    An exercise runs from its first question to the next lesson, over any number of chunks: only its start has a
    heading, and later chunks hold numbered problems that look like normal text. Questions inside a lesson
    ("Look at the picture and discuss") leave out their own chunk only. A chapter of nothing but exercises returns
    every chunk.
    """
    teaching, in_exercise = [], False
    for n, chunk in enumerate(chunks):
        if EXERCISE_START.search(chunk["text"]):
            in_exercise = True
        elif LESSON_START.search(chunk["text"]):
            in_exercise = False
        if not in_exercise and not is_exercise(chunk["text"]):
            teaching.append(n)
    return teaching or list(range(len(chunks)))


def topic_chunks(chunks: list[dict], pages: Set[int]) -> list[int]:
    """Positions of the chunks that teach a topic: those that touch its pages, without exercises.

    A chunk that runs over a page break may belong to two topics. A topic that has only exercise text keeps it, because
    a topic without any text could never get a resource.

    Args:
        chunks: the chapter's chunks in book order, with "text" and "pdf_pages".
        pages: the topic's pages in the book's file.
    """
    touching = [n for n, chunk in enumerate(chunks) if pages.intersection(chunk["pdf_pages"])]
    teaching = set(teaching_chunks(chunks))
    return [n for n in touching if n in teaching] or touching


def page_in_topic(chunks: list[dict], vectors: np.ndarray, item: np.ndarray, rows: list[int],
                  pages: Set[int]) -> tuple[int, float]:
    """The page of a topic an item is closest to: the first of the topic's pages in its closest chunk.

    Args:
        chunks: the chapter's chunks in book order.
        vectors: their vectors, same order.
        item: the item's vector.
        rows: topic_chunks(chunks, pages); at least one.
        pages: the topic's pages in the book's file.

    Returns:
        (page in the book's file, similarity).
    """
    similarity = vectors[rows] @ item
    closest = int(similarity.argmax())
    return min(pages.intersection(chunks[rows[closest]]["pdf_pages"])), float(similarity[closest])


def best_page(chunks: list[dict], vectors: np.ndarray, item: np.ndarray, first_page: int,
              page_count: int) -> tuple[int, float]:
    """The chapter page that teaches what the item is about: the first page of its closest non-exercise chunk.

    Args:
        chunks: the chapter's chunks in book order, with "text" and "pdf_pages".
        vectors: their vectors, same order.
        item: the item's vector.
        first_page: PDF page where the chapter starts.
        page_count: pages in the chapter.

    Returns:
        (page counted from 1 inside the chapter, similarity).
    """
    similarity = vectors @ item
    best = max(teaching_chunks(chunks), key=lambda n: similarity[n])
    page = chunks[best]["pdf_pages"][0] - first_page + 1
    return min(max(page, 1), page_count), float(similarity[best])


def grade_check(lo: int | None, hi: int | None, grade: int) -> str:
    """How an item's grade range fits the chapter's grade: "fits", "near", "far", or "unknown" (not set in Looma)."""
    if lo is None or hi is None:
        return "unknown"
    gap = max(lo - grade, grade - hi, 0)
    return "fits" if gap == 0 else "near" if gap <= GRADE_NEAR else "far"
