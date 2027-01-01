"""Unit tests for appai/common/stores: what every vector database behind the switch must do.

What: runs the same checks on each store of STORES (write, read, replace, delete, count, filters, search scores and
grouping), and checks how a store is picked: STORES, as_store() and the --store and --url options.
Why: databases can only be compared when each one does exactly the same job. A store that returned a distance, or
ignored a filter, would raise no error and only look like a worse database.
How: python -m unittest tests.common.test_stores
     To cover a new store, add a function that makes an empty one to EMPTY_STORES.
     The packages of the databases under test are optional (requirements-vector-stores.txt): a store whose package is
     missing is skipped.
Inputs: a few 2-dimension vectors written here; qdrant-client's in-memory mode; the others in a temporary folder.
Side effects: none after the run. No server, network or model files.
"""

import contextlib
import functools
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from unittest import mock

import numpy as np
from qdrant_client import QdrantClient, models

from appai.cli import eval_golden, index_chunks
from appai.common.stores import DEFAULT_STORE, STORES, VectorStore, as_store, open_store, store_class
from appai.common.stores.qdrant_store import QdrantStore

NAME = "chunks-test"


def empty_qdrant(test: unittest.TestCase) -> VectorStore:
    client = QdrantClient(":memory:")
    test.addCleanup(client.close)
    return QdrantStore(client)


PACKAGES = {"zvec": "zvec", "lancedb": "lancedb", "sqlite-vec": "sqlite_vec"}  # stores that keep files in a folder


def empty_folder_store(name: str):
    """Makes empty stores of this name, each in its own temporary folder."""
    def make(test: unittest.TestCase) -> VectorStore:
        if importlib.util.find_spec(PACKAGES[name]) is None:
            test.skipTest(f"{PACKAGES[name]} is not installed")
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        store = open_store(name, os.path.join(folder.name, "new"), 1)
        test.addCleanup(store.close)
        return store
    return make


EMPTY_STORES = {"qdrant": empty_qdrant, **{name: empty_folder_store(name) for name in PACKAGES}}


def chunk(item: str, number: int, lang: str = "en", **extra) -> dict:
    return {"chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{item}:{lang}:{number}")), "item_id": item,
            "lang": lang, "chunk_no": number, "text": f"text {number} पाठ", "ch_id": ["10S04", "10S05"], **extra}


def at(*cosines: float) -> np.ndarray:
    """Unit vectors with these cosine similarities to the question [1, 0]."""
    return np.array([[cosine, (1 - cosine ** 2) ** 0.5] for cosine in cosines], dtype="<f4")


QUESTION = [1.0, 0.0]


def every_store(check):
    """Runs a test once per store, each time with an empty one. A failure names its store and the others still run."""
    @functools.wraps(check)
    def run(self):
        for name, make in EMPTY_STORES.items():
            with self.subTest(store=name):
                check(self, make(self))
    return run


def every_folder_store(check):
    """The same for the databases that keep their data in a folder. The test also gets the store's name."""
    @functools.wraps(check)
    def run(self):
        for name in PACKAGES:
            with self.subTest(store=name):
                check(self, name, EMPTY_STORES[name](self))
    return run


class EveryStoreTest(unittest.TestCase):
    def filled(self, store, chunks, vectors):
        store.create(NAME, 2)
        store.write(NAME, chunks, vectors)

    def search(self, store, **changes):
        options = {"filters": {}, "min_score": -1, "items": 10, "chunks_per_item": 10, **changes}
        return store.search(NAME, QUESTION, **options)

    def test_every_registered_store_is_tested(self):
        self.assertEqual(set(EMPTY_STORES), set(STORES))

    @every_store
    def test_collections_and_their_settings(self, store):
        self.assertEqual((store.collections(), store.exists(NAME)), (set(), False))
        store.create(NAME, 2)
        self.assertEqual((store.collections(), store.exists(NAME)), ({NAME}, True))
        self.assertIsNone(store.settings_problem(NAME, 2))
        self.assertTrue(store.settings_problem(NAME, 3))

    @every_store
    def test_chunks_come_back_unchanged(self, store):
        chunks, vectors = [chunk("a", 1), chunk("a", 2, note=None)], at(1, 0.5)
        self.filled(store, chunks, vectors)
        absent = chunk("z", 1)["chunk_id"]
        found = store.read(NAME, [chunks[0]["chunk_id"], chunks[1]["chunk_id"], absent])
        self.assertEqual({key: value.chunk for key, value in found.items()},
                         {row["chunk_id"]: row for row in chunks})
        np.testing.assert_allclose(found[chunks[1]["chunk_id"]].vector, vectors[1], atol=1e-5)

    @every_store
    def test_writing_again_replaces_the_whole_chunk(self, store):
        self.filled(store, [chunk("a", 1, grade=9)], at(1))
        store.write(NAME, [chunk("a", 1)], at(0.5))
        self.assertEqual(store.count(NAME), 1)
        self.assertNotIn("grade", store.read(NAME, [chunk("a", 1)["chunk_id"]])[chunk("a", 1)["chunk_id"]].chunk)
        self.assertAlmostEqual(self.search(store)[0][1][0].score, 0.5, places=5)

    @every_store
    def test_a_missing_vector_is_refused(self, store):
        store.create(NAME, 2)
        with self.assertRaises(ValueError):
            store.write(NAME, [chunk("a", 1), chunk("a", 2)], at(1))
        self.assertEqual(store.count(NAME), 0)

    @every_store
    def test_listing_and_deleting(self, store):
        rows = [chunk("a", 1), chunk("a", 1, "np"), chunk("b", 1), chunk("c", 1)]
        self.filled(store, rows, at(1, 1, 1, 1))
        self.assertEqual(set(store.chunks_of_items(NAME, ["a", "b"])),
                         {(row["chunk_id"], row["item_id"], row["lang"]) for row in rows[:3]})
        store.delete(NAME, [rows[0]["chunk_id"], rows[2]["chunk_id"]])
        self.assertEqual({item for _, item, _ in store.chunks_of_items(NAME, ["a", "b", "c"])}, {"a", "c"})
        self.assertEqual(store.count(NAME), 2)

    @every_store
    def test_tidying_keeps_every_chunk(self, store):
        store.create(NAME, 2)
        for number in range(1, 6):  # five small writes
            store.write(NAME, [chunk("a", number)], at(number / 10))
        store.delete(NAME, [chunk("a", 1)["chunk_id"]])
        before = self.search(store)
        store.tidy(NAME)
        self.assertEqual((self.search(store), store.count(NAME)), (before, 4))
        store.write(NAME, [chunk("a", 6)], at(0.6))
        self.assertEqual(store.count(NAME), 5)

    @every_store
    def test_count_and_search_use_the_filters(self, store):
        self.filled(store, [chunk("a", 1), chunk("a", 2), chunk("b", 1, "np"), chunk("c", 1, ch_id=["9S01"])],
                    at(0.9, 0.8, 0.7, 0.6))
        for filters, count, items in (({}, 4, ["a", "b", "c"]), ({"chunk_no": 1}, 3, ["a", "b", "c"]),
                                      ({"lang": "np"}, 1, ["b"]), ({"ch_id": "10S05"}, 3, ["a", "b"]),
                                      ({"lang": "en", "ch_id": "10S05"}, 2, ["a"]), ({"lang": "xx"}, 0, [])):
            with self.subTest(filters=filters):
                self.assertEqual(store.count(NAME, filters), count)
                self.assertEqual(sorted(item for item, _ in self.search(store, filters=filters)), items)

    @every_store
    def test_scores_are_cosine_similarity_and_higher_is_closer(self, store):
        self.filled(store, [chunk("a", 1), chunk("b", 1), chunk("c", 1)], at(0.2, 0.8, -0.5))
        scores = {item: hits[0].score for item, hits in self.search(store)}
        for item, wanted in (("a", 0.2), ("b", 0.8), ("c", -0.5)):
            self.assertAlmostEqual(scores[item], wanted, places=5)
        self.assertEqual([item for item, _ in self.search(store, min_score=0.69)], ["b"])

    @every_store
    def test_results_are_grouped_by_item_and_limited(self, store):
        # "a" fills the first places on its own; "b" and "c" must still be found as items.
        self.filled(store, [*(chunk("a", n) for n in range(1, 6)), chunk("b", 1), chunk("c", 1)],
                    at(0.99, 0.98, 0.97, 0.96, 0.95, 0.5, 0.4))
        found = dict(self.search(store, items=2, chunks_per_item=2))
        self.assertEqual({item: [hit.chunk["chunk_no"] for hit in hits] for item, hits in found.items()},
                         {"a": [1, 2], "b": [1]})

    @every_store
    def test_results_of_an_item_are_complete_when_other_items_fill_the_first_places(self, store):
        # 150 chunks of "a" come before the second chunk of "b".
        self.filled(store, [chunk("b", 1), *(chunk("a", n) for n in range(1, 151)), chunk("b", 2), chunk("c", 1)],
                    at(0.99, *[0.9] * 150, 0.5, 0.4))
        found = dict(self.search(store, items=2, chunks_per_item=2))
        self.assertEqual([hit.chunk["chunk_no"] for hit in found["b"]], [1, 2])
        self.assertEqual((set(found), len(found["a"])), ({"a", "b"}, 2))
        self.assertEqual(len(self.search(store, items=3)), 3)

    @every_store
    def test_search_is_the_same_as_an_exact_calculation(self, store):
        random = np.random.default_rng(0)
        vectors = random.normal(size=(400, 16)).astype("<f4")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        rows = [chunk(f"item{n % 25}", n, ("en", "np")[n % 2]) for n in range(400)]
        store.create(NAME, 16)
        store.write(NAME, rows, vectors)
        for question in vectors[::40]:
            scores = vectors @ question
            wanted: dict[str, list[int]] = {}
            for n in np.argsort(-scores):
                if n % 2 == 0:
                    wanted.setdefault(rows[n]["item_id"], []).append(int(n))
            found = store.search(NAME, question.tolist(), filters={"lang": "en"}, min_score=-1, items=5,
                                 chunks_per_item=3)
            self.assertEqual([(item, [hit.chunk["chunk_no"] for hit in hits]) for item, hits in found],
                             [(item, numbers[:3]) for item, numbers in list(wanted.items())[:5]])

    @every_store
    def test_filter_values_with_quotes_and_other_types(self, store):
        odd = "it's \"q\" \\ पाठ"
        self.filled(store, [chunk("a", 1, title=odd, checked=True, subject={"key1": "Science"}), chunk("b", 1)],
                    at(0.9, 0.8))
        for filters, count in (({"title": odd}, 1), ({"title": "it's"}, 0), ({"checked": True}, 1)):
            with self.subTest(filters=filters):
                self.assertEqual(store.count(NAME, filters), count)

    @every_store
    def test_minimum_score_applies_to_every_chunk(self, store):
        self.filled(store, [chunk("a", 1), chunk("a", 2)], at(0.9, 0.3))
        self.assertEqual([len(hits) for _, hits in self.search(store, min_score=0.5)], [1])


class FolderStoreTest(unittest.TestCase):
    """The databases that keep their data in a folder."""

    @every_folder_store
    def test_nothing_is_created_by_opening_and_looking(self, name, store):
        self.assertEqual((store.collections(), store.exists(NAME)), (set(), False))
        self.assertFalse(os.path.exists(store._folder))

    @every_folder_store
    def test_the_data_is_still_there_when_opened_again(self, name, store):
        store.create(NAME, 2)
        store.write(NAME, [chunk("a", 1), chunk("b", 1)], at(0.9, 0.8))
        store.delete(NAME, [chunk("b", 1)["chunk_id"]])
        store.close()
        again = open_store(name, store._folder, 1)
        self.addCleanup(again.close)
        self.assertEqual((again.collections(), again.count(NAME)), ({NAME}, 1))
        again.write(NAME, [chunk("c", 1)], at(0.7))  # after reading
        self.assertEqual(again.count(NAME), 2)

    @every_folder_store
    def test_what_was_written_survives_a_killed_process(self, name, store):
        code = ("import os, sys, numpy, tests.common.test_stores as t\n"
                "store = t.open_store(sys.argv[1], sys.argv[2], 1)\n"
                "store.create(t.NAME, 2)\n"
                "store.write(t.NAME, [t.chunk('a', 1), t.chunk('b', 1)], t.at(0.9, 0.8))\n"
                "os.kill(os.getpid(), 9)\n")
        subprocess.run([sys.executable, "-c", code, name, store._folder], check=False, capture_output=True)
        self.assertEqual((store.count(NAME), len(self.search(store))), (2, 2))

    def search(self, store):
        return store.search(NAME, QUESTION, filters={}, min_score=-1, items=10, chunks_per_item=10)

    @every_folder_store
    def test_a_missing_collection_raises_an_error_the_commands_catch(self, name, store):
        with self.assertRaises((ValueError, OSError, *store_class(name).errors)):
            store.count(NAME)
        self.assertFalse(store.exists(NAME))

    def test_a_server_address_is_refused(self):
        for name in PACKAGES:
            with self.subTest(store=name), self.assertRaisesRegex(ValueError, "folder"):
                open_store(name, "http://localhost:46333", 1)

    def test_a_missing_package_says_how_to_install_it(self):
        for name, package in PACKAGES.items():
            with (self.subTest(store=name), mock.patch.dict("sys.modules", {package: None}),
                  self.assertRaisesRegex(ValueError, "requirements-vector-stores.txt")):
                open_store(name, "anywhere", 1)


class SwitchTest(unittest.TestCase):
    def test_the_default_store_is_qdrant(self):
        self.assertEqual(DEFAULT_STORE, "qdrant")
        self.assertIs(store_class(DEFAULT_STORE), QdrantStore)

    def test_a_store_is_imported_only_when_it_is_picked(self):
        with mock.patch.dict(STORES, {"other": (".not_installed", "OtherStore")}):
            self.assertEqual(index_chunks.parse_args(["--vectors", "run"]).store, "qdrant")
            message = io.StringIO()
            with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(message):
                index_chunks.parse_args(["--vectors", "run", "--store", "other"])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("--store other can't be used", message.getvalue())

    def test_without_url_each_store_uses_its_own_address(self):
        class OtherStore(QdrantStore):
            @classmethod
            def default_url(cls):
                return "other://here"
        commands = ((index_chunks.parse_args, ["--vectors", "run"]),
                    (eval_golden.parse_args, ["golden.csv", "--out", "out", "--models-dir", "models"]))
        with (mock.patch.dict(STORES, {"other": (".qdrant_store", "OtherStore")}),
              mock.patch("appai.common.stores.qdrant_store.OtherStore", OtherStore, create=True),
              mock.patch.dict(os.environ, {"QDRANT_URL": "http://qdrant:6333"})):
            for parse, needed in commands:
                with self.subTest(command=parse.__module__):
                    self.assertEqual(parse(needed).url, "http://qdrant:6333")
                    self.assertEqual(parse([*needed, "--store", "other"]).url, "other://here")
                    self.assertEqual(parse([*needed, "--store", "other", "--url", "http://mine"]).url, "http://mine")

    def test_each_store_has_its_own_default_place(self):
        with mock.patch.dict(os.environ, {"QDRANT_URL": ""}):
            places = {name: store_class(name).default_url() for name in STORES}
        self.assertEqual(places, {"qdrant": "http://localhost:46333",
                                  **{name: os.path.join(".data", "vector-stores", name) for name in PACKAGES}})

    def test_a_folder_is_recorded_as_it_is(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(eval_golden.url_without_secrets(folder), folder)

    def test_the_address_is_recorded_without_secrets(self):
        for url, recorded in (("http://localhost:46333", "http://localhost:46333"),
                              ("localhost:46333", "localhost:46333"),
                              ("postgresql://user:p%40ss@host:5432/db?password=x", "postgresql://host:5432"),
                              ("user:pass@host/db", "host"), ("https://[::1]:6333/?api_key=x#y", "https://[::1]:6333")):
            with self.subTest(url=url):
                self.assertEqual(eval_golden.url_without_secrets(url), recorded)

    def test_a_qdrant_client_is_wrapped_and_a_store_is_kept(self):
        store = empty_qdrant(self)
        self.assertIs(as_store(store), store)
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        self.assertIsInstance(as_store(client), QdrantStore)

    def test_a_store_that_misses_an_operation_is_refused(self):
        class Half(VectorStore):
            pass
        with self.assertRaises(TypeError):
            Half()

    def test_a_qdrant_collection_with_another_distance_is_reported(self):
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        client.create_collection(NAME, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT))
        self.assertIn("Dot", QdrantStore(client).settings_problem(NAME, 2))


if __name__ == "__main__":
    unittest.main()
