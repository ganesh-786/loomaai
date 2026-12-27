"""Tests for appai/cli/match_chapters.py: from library items to a suggestion file, without a real model or database.

A toy model gives each topic word its own direction, so the right match is known. The database is the read-only fake
of tests/support.py, which fails the test on any write. Offline.
Run: python -m unittest tests.cli.test_match_chapters
"""

import contextlib
import csv
import hashlib
import io
import json
import logging
import os
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from appai.cli import match_chapters
from appai.common.chapter_links import make_decision, read_suggestions
from appai.common.chapter_outline import EXERCISE, TOPIC, ChapterPages, Row, write_pages, write_table
from appai.common.embedding_profiles import PROFILES
from appai.common.review_log import append_answer
from tests.support import FakeDb, temp_dir

TOPICS = ("cell", "heat", "light", "other")
TOY = {name: replace(PROFILES["e5-small"], name=name, dims=len(TOPICS)) for name in ("toy-small", "toy-large")}
BOOK = {"prefix": "10S", "subject": "science", "fp": "textbooks/Class10/Science/", "fn": "en.pdf", "nfn": "np.pdf"}
CHAPTERS = [{"_id": "10S01", "dn": "Cells ", "ndn": "कोष", "pn": 5, "len": 3, "npn": 5, "nlen": 3},
            {"_id": "10S02", "dn": "Heat", "ndn": "ताप", "pn": 8, "len": 2},
            {"_id": "10SF01", "dn": "Other book", "pn": 1, "len": 9}]
CHUNKS = [("10S01", 5, "All about life."), ("10S01", 6, "The cell divides."),
          ("10S01", 7, "Exercise\nChoose the correct option: the cell"),
          ("10S02", 8, "heat flows"), ("10S02", 9, "light and heat")]


def embed(text: str) -> list[float]:
    """One direction per topic word; a text without one points to "other"."""
    vector = np.array([word in text.lower() for word in TOPICS], dtype=float)
    vector[-1] += 0.1 + (not vector.any())
    return (vector / np.linalg.norm(vector)).tolist()


def activity(item_id: str, title: str, **fields) -> dict:
    return {"_id": item_id, "ft": "video", "dn": title, "fn": f"{item_id}.mp4", "fp": "../content/Khan/",
            "key1": "Science", "ch_id": [], **fields}


ACTIVITIES = [activity("a1", "Cell division", ch_id=["10S01"]), activity("a2", "What is heat?", cl_lo=9, cl_hi=10),
              activity("a3", "Cell division guide"), activity("a4", "Heat in maths", key1="Mathematics"),
              activity("a5", "Light")]


def write_outline(folder: str, rows: list[Row], pages: dict[str, tuple[int, ...]]) -> str:
    """The topic list and page numbers of the book; the English pages by chapter, in the order of the PDF."""
    write_table(os.path.join(folder, "topics.csv"), rows, Row, replace=True)
    write_pages(os.path.join(folder, "pages.csv"), {(ch_id, "en"): ChapterPages(numbers) for ch_id, numbers in pages.items()},
                "run-1", replace=True)
    return folder


def topic(ch_id: str, page: int, title: str, kind: str = TOPIC) -> Row:
    return Row("run-1", ch_id, kind, page, page, title, title, "a-model", "proposed")


# In the file, the second chapter's page 5 (heat) comes before its page 4 (light and heat).
PAGES = {"10S01": (1, 2, 3), "10S02": (5, 4)}
ROWS = [topic("10S01", 1, "Life"), topic("10S01", 2, "Cell division"), topic("10S01", 3, "Exercise", EXERCISE),
        topic("10S02", 4, "Light"), topic("10S02", 5, "Heat")]


def write_run(folder: str, name: str, chunks=CHUNKS) -> str:
    """An embedding run as embed_chunks.py leaves it: chunks, vectors and a manifest with their hashes."""
    run = os.path.join(folder, f"2026-12-26_vectors_test_{name}")
    os.makedirs(run)
    with open(os.path.join(run, "chunks.jsonl"), "w", encoding="utf-8") as handle:
        for number, (chapter, page, text) in enumerate(chunks):
            handle.write(json.dumps({"chunk_id": str(number), "ft": "chapter", "lang": "en", "ch_id": [chapter],
                                     "pdf_pages": [page], "text": text}) + "\n")
    np.save(os.path.join(run, "vectors.npy"), np.array([embed(text) for _, _, text in chunks], dtype=np.float32))
    hashes = {}
    for file in ("chunks.jsonl", "vectors.npy"):
        with open(os.path.join(run, file), "rb") as handle:
            hashes[file] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(run, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({"chunks": {"sha256": hashes["chunks.jsonl"]}, "vectors": {"sha256": hashes["vectors.npy"]},
                   "count": len(chunks)}, handle)
    return run


class MatchChaptersTest(unittest.TestCase):
    def setUp(self):
        self.folder = temp_dir(self)
        self.small, self.large = write_run(self.folder, "toy-small"), write_run(self.folder, "toy-large")
        self.set = os.path.join(self.folder, "sets", "science.csv")
        self.db = FakeDb(ACTIVITIES, CHAPTERS, [BOOK])
        self.model = mock.Mock()
        self.model.embed_documents.side_effect = lambda texts: [embed(text) for text in texts]
        self.load = mock.patch.object(match_chapters, "load_embeddings", return_value=self.model).start()
        client = mock.patch.object(match_chapters, "MongoClient").start()
        client.return_value.__enter__.return_value.__getitem__.return_value = self.db
        mock.patch.object(match_chapters, "PROFILES", TOY).start()
        self.addCleanup(mock.patch.stopall)
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def run_cli(self, *extra: str) -> tuple[int, str]:
        """Runs the command; returns (exit code, printed text)."""
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = match_chapters.main(["--book", "10S", "--shortlist-vectors", self.small, "--rank-vectors",
                                        self.large, "--models-dir", "/models", "--set", self.set, *extra])
        return code, printed.getvalue()

    def test_a_dry_run_prints_the_lists_and_writes_nothing(self):
        before = sorted(os.listdir(self.folder))
        code, printed = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("Cell division", printed)
        self.assertIn("output=none (dry run)", printed)
        self.assertEqual(sorted(os.listdir(self.folder)), before)

    def test_each_chapter_gets_its_topic_on_the_page_that_teaches_it(self):
        self.assertEqual(self.run_cli("--write", "--count", "1", "--run-id", "r1")[0], 0)
        first = {s.ch_id: s for s in read_suggestions(self.set)}
        self.assertEqual(set(first), {"10S01", "10S02"})          # 10SF01 is another book
        cell, heat = first["10S01"], first["10S02"]
        self.assertEqual((cell.item_id, cell.page, cell.linked_in_looma), ("a1", 2, "yes"))   # not the exercise page
        self.assertEqual((heat.item_id, heat.page, heat.grade_check), ("a2", 1, "fits"))
        self.assertEqual((cell.run_id, cell.status, cell.chapter_title), ("r1", "proposed", "Cells"))
        self.assertEqual((cell.book_np, heat.book_np), ("textbooks/Class10/Science/np.pdf", ""))

    def test_variants_and_other_subjects_are_not_suggested(self):
        self.run_cli("--write")
        ids = {s.item_id for s in read_suggestions(self.set) if s.ch_id == "10S01"}
        self.assertEqual(ids, {"a1", "a2", "a5"})

    def test_with_an_outline_each_topic_gets_its_own_items_on_its_own_pages(self):
        outline = write_outline(temp_dir(self), ROWS, PAGES)
        for score in ("name", "topic"):
            with self.subTest(score=score):
                code, printed = self.run_cli("--outline", outline, "--score", score, "--write", "--replace")
                self.assertEqual(code, 0)
                cards = {(s.ch_id, s.item_id): (s.page, s.rank) for s in read_suggestions(self.set)}
                self.assertEqual({key: page for key, (page, _) in cards.items()},
                                 {("10S01", "a1"): 2, ("10S02", "a2"): 1, ("10S02", "a5"): 2})
                self.assertEqual(sorted(rank for (chapter, _), (_, rank) in cards.items() if chapter == "10S02"), [1, 2])
                self.assertIn("  Life: nothing", printed)       # an empty topic is better than a wrong card
                self.assertIn("topics=3/4", printed)

    def test_the_chapter_s_own_score_misses_an_item_that_only_one_topic_is_about(self):
        outline = write_outline(temp_dir(self), ROWS, PAGES)
        self.assertEqual(self.run_cli("--outline", outline, "--score", "chapter", "--write")[0], 0)
        self.assertEqual({s.item_id for s in read_suggestions(self.set)}, {"a1", "a2"})         # no "Light"

    def test_a_topic_without_text_gets_nothing_and_the_others_do(self):
        small, large = (write_run(temp_dir(self), name, [chunk for chunk in CHUNKS if chunk[1] != 9])
                        for name in ("toy-small", "toy-large"))
        outline = write_outline(temp_dir(self), ROWS, PAGES)
        self.assertEqual(self.run_cli("--outline", outline, "--shortlist-vectors", small, "--rank-vectors", large,
                                      "--write")[0], 0)
        self.assertEqual({s.item_id for s in read_suggestions(self.set) if s.ch_id == "10S02"}, {"a2"})

    def test_an_outline_that_does_not_fit_the_book_stops_the_run(self):
        cases = {"no topics for a chapter": (ROWS[:3], PAGES), "another page count": (ROWS, {**PAGES, "10S01": (1, 2, 3, 6)}),
                 "a topic on a page that isn't there": ([*ROWS, topic("10S02", 7, "Sound")], PAGES)}
        for name, (rows, pages) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.run_cli("--outline", write_outline(temp_dir(self), rows, pages))[0], 2)
        self.assertEqual(self.run_cli("--outline", self.folder)[0], 2)              # no files at all

    def test_an_existing_file_needs_replace(self):
        self.assertEqual(self.run_cli("--write")[0], 0)
        self.load.reset_mock()
        self.assertEqual(self.run_cli("--write")[0], 2)
        self.load.assert_not_called()                             # refused before the slow part
        self.assertEqual(self.run_cli("--write", "--replace")[0], 0)

    def test_the_cache_saves_the_second_run_from_embedding(self):
        cache = os.path.join(self.folder, "cache")
        first = self.run_cli("--cache", cache)[1]
        self.load.reset_mock()
        second = self.run_cli("--cache", cache)[1]
        self.load.assert_not_called()
        self.assertEqual(first.split("run_id=")[0], second.split("run_id=")[0])

    def test_wrong_inputs_stop_with_exit_code_2(self):
        other = write_run(temp_dir(self), "toy-large", CHUNKS[:3])                 # no text of 10S02
        damaged = write_run(temp_dir(self), "toy-large")
        with open(os.path.join(damaged, "vectors.npy"), "ab") as handle:
            handle.write(b"x")
        cases = {"unknown book": ["--book", "99X"], "chapter without text": ["--rank-vectors", other],
                 "damaged vectors": ["--rank-vectors", damaged], "unknown model": ["--rank-vectors", self.folder]}
        for name, extra in cases.items():
            with self.subTest(name):
                self.assertEqual(self.run_cli(*extra)[0], 2)
        self.load.side_effect = OSError("no such file")
        self.assertEqual(self.run_cli()[0], 2)

    def test_export_writes_every_suggestion_with_its_answers(self):
        self.run_cli("--write")
        rows = read_suggestions(self.set)
        answer = {"ch_id": rows[0].ch_id, "item_id": rows[0].item_id, "reviewer": "asha", "verdict": "fits",
                  "page": 1, "grade_ok": "yes"}
        decisions, out = os.path.join(self.folder, "decisions"), os.path.join(self.folder, "out.csv")
        append_answer(os.path.join(decisions, "science"),
                        make_decision(answer, {s.key: s for s in rows}, "2026-12-26T10:00:00+00:00"))
        code, printed = self.run_cli("--export", out, "--decisions", decisions)
        self.assertEqual(code, 0)
        self.assertIn("approved=1", printed)
        with open(out, encoding="utf-8-sig", newline="") as handle:
            table = list(csv.DictReader(handle))
        self.assertEqual((len(table), table[0]["state"], table[1]["state"]), (len(rows), "approved", "waiting"))


if __name__ == "__main__":
    unittest.main()
