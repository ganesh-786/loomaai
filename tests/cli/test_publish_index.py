"""Unit tests for appai/cli/publish_index.py: copy one model's chunk collections to another Qdrant, and undo a copy.

What: checks that a dry run reads the source only and reports what it would copy; that the source is checked first
(vector size and distance, every vector finite and of the model's size, the payload fields search needs) and a bad
source copies nothing; that --write copies every point with the same id, vector and payload (plus publish_run_id),
creates the payload indexes Qdrant Cloud's strict mode needs, and reads every point back; that it never writes into a
collection that already has points; that --undo removes only that run's points; that the API key is taken from an
environment variable, never from the command line, and never printed; and that --items copies only the listed items
(2026-12-08: the demo holds the Heredity resources only), refusing an items file whose id is missing from the source
or whose title differs, before anything is written.
Why: the public demo (feat/p5-17-public-search-demo) searches a copy of the local e5-small index in Qdrant Cloud.
Snapshots can't be used: the local Qdrant is 1.12.6 and the cloud 1.20.3, and a snapshot restores only on the same or
the next minor version. A copy that drops or changes a vector raises no error; search only gets worse.
How: python -m unittest tests.cli.test_publish_index
Inputs: two in-memory Qdrant clients (qdrant-client local mode). No server, no network.
Side effects: none.
"""

import contextlib
import io
import json
import logging
import math
import os
import tempfile
import unittest
import uuid

from qdrant_client import QdrantClient, models

from appai.cli import publish_index
from appai.cli.publish_index import RUN_FIELD, PublishError, check_source, load_items, publish, undo
from appai.common.chunk_index import collection_name
from appai.common.embedding_profiles import PROFILES

E5 = PROFILES["e5-small"]
PDF_NAME, VIDEO_NAME = collection_name("pdf", E5), collection_name("video", E5)
KEY = "manage-key-that-must-never-be-printed"


def vector(seed: int, dims: int = E5.dims) -> list[float]:
    """A unit vector (Qdrant normalizes cosine vectors when it stores them, so a stored one is unit length)."""
    raw = [math.sin(seed + 1 + index) for index in range(dims)]
    norm = math.sqrt(sum(value * value for value in raw))
    return [value / norm for value in raw]


def payload(kind: str, item: int, chunk_no: int) -> dict:
    return {"item_id": f"{kind}-{item}", "chunk_no": chunk_no, "text": f"passage {item}.{chunk_no}",
            "title": f"Title {item}", "source_type": kind, "lang": "en", "ch_id": ["10S04"]}


def fill(client: QdrantClient, name: str, kind: str, items: int = 3, chunks: int = 2, dims: int = E5.dims,
         distance: models.Distance = models.Distance.COSINE) -> dict:
    """Creates a collection like index_chunks.py makes and returns {id: (vector, payload)}."""
    client.create_collection(name, vectors_config=models.VectorParams(size=dims, distance=distance))
    points = {}
    for item in range(items):
        for chunk_no in range(1, chunks + 1):
            points[str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}/{item}/{chunk_no}"))] = (
                vector(item * 10 + chunk_no, dims), payload(kind, item, chunk_no))
    client.upsert(name, wait=True, points=[models.PointStruct(id=point_id, vector=vec, payload=data)
                                           for point_id, (vec, data) in points.items()])
    return points


class RecordingClient:
    """Passes every call to an in-memory client and records the payload indexes asked for (local mode ignores them)."""

    def __init__(self):
        self.inner, self.indexes = QdrantClient(":memory:"), []

    def create_payload_index(self, collection_name, field_name, field_schema, **kwargs):
        self.indexes.append((collection_name, field_name, field_schema))

    def __getattr__(self, name):
        return getattr(self.inner, name)


class NoCalls:
    """A target a dry run must never touch."""

    def __getattr__(self, name):
        raise AssertionError(f"the dry run called the target: {name}")


class CheckSourceTest(unittest.TestCase):
    def setUp(self):
        self.source = QdrantClient(":memory:")

    def test_a_good_collection_is_described_without_problems(self):
        fill(self.source, PDF_NAME, "pdf", items=3, chunks=2)
        found = check_source(self.source, E5, "pdf")
        self.assertEqual((found.name, found.points, found.items, found.problems), (PDF_NAME, 6, 3, ()))
        self.assertEqual(found.vector_bytes, 6 * E5.dims * 4)
        self.assertIn("item_id", found.payload_keys)

    def test_a_missing_collection_is_a_problem(self):
        self.assertIn("not in the source", check_source(self.source, E5, "video").problems[0])

    def test_a_vector_size_other_than_the_models_is_a_problem(self):
        fill(self.source, PDF_NAME, "pdf", dims=8)
        self.assertTrue(any("size 8" in problem for problem in check_source(self.source, E5, "pdf").problems))

    def test_a_distance_other_than_cosine_is_a_problem(self):
        fill(self.source, PDF_NAME, "pdf", distance=models.Distance.DOT)
        self.assertTrue(any("Dot" in problem for problem in check_source(self.source, E5, "pdf").problems))

    def test_points_missing_search_fields_or_of_another_kind_are_problems(self):
        points = fill(self.source, PDF_NAME, "pdf")
        first, second = list(points)[:2]
        self.source.overwrite_payload(PDF_NAME, payload={"text": "no item id", "source_type": "pdf"},
                                      points=[first], wait=True)
        self.source.set_payload(PDF_NAME, payload={"source_type": "video"}, points=[second], wait=True)
        problems = " ".join(check_source(self.source, E5, "pdf").problems)
        self.assertIn("item_id", problems)
        self.assertIn("source_type", problems)

    def test_a_source_already_carrying_a_run_id_is_a_problem(self):
        points = fill(self.source, PDF_NAME, "pdf")
        self.source.set_payload(PDF_NAME, payload={RUN_FIELD: "old"}, points=list(points)[:1], wait=True)
        self.assertTrue(any(RUN_FIELD in problem for problem in check_source(self.source, E5, "pdf").problems))


class PublishTest(unittest.TestCase):
    def setUp(self):
        self.source, self.target = QdrantClient(":memory:"), RecordingClient()
        self.pdf = fill(self.source, PDF_NAME, "pdf", items=3, chunks=2)
        self.video = fill(self.source, VIDEO_NAME, "video", items=2, chunks=3)

    def test_every_point_is_copied_with_its_id_vector_and_payload(self):
        publish(self.source, self.target, E5, ("pdf", "video"), "run-1", batch=4)  # batches smaller than a collection
        for name, points in ((PDF_NAME, self.pdf), (VIDEO_NAME, self.video)):
            stored = {point.id: point for point in self.target.retrieve(name, ids=list(points), with_payload=True,
                                                                         with_vectors=True)}
            self.assertEqual(set(stored), set(points))
            for point_id, (vec, data) in points.items():
                self.assertEqual(stored[point_id].payload, {**data, RUN_FIELD: "run-1"})
                self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(stored[point_id].vector, vec)))

    def test_the_collection_keeps_the_models_size_and_cosine(self):
        publish(self.source, self.target, E5, ("pdf",), "run-1")
        params = self.target.get_collection(PDF_NAME).config.params.vectors
        self.assertEqual((params.size, params.distance), (E5.dims, models.Distance.COSINE))

    def test_the_fields_search_filters_or_groups_on_get_payload_indexes(self):
        publish(self.source, self.target, E5, ("pdf",), "run-1")
        fields = {field: schema for name, field, schema in self.target.indexes if name == PDF_NAME}
        self.assertEqual(fields, {"item_id": models.PayloadSchemaType.KEYWORD,
                                  "chunk_no": models.PayloadSchemaType.INTEGER,
                                  "lang": models.PayloadSchemaType.KEYWORD,
                                  "ch_id": models.PayloadSchemaType.KEYWORD,
                                  RUN_FIELD: models.PayloadSchemaType.KEYWORD})

    def test_a_collection_that_already_has_points_is_never_written_into(self):
        publish(self.source, self.target, E5, ("pdf",), "run-1")
        with self.assertRaises(PublishError) as caught:
            publish(self.source, self.target, E5, ("pdf",), "run-2")
        self.assertIn("run-1", str(caught.exception))  # names the run to undo
        self.assertEqual(self.target.count(PDF_NAME, count_filter=models.Filter(must=[models.FieldCondition(
            key=RUN_FIELD, match=models.MatchValue(value="run-2"))])).count, 0)

    def test_a_point_that_comes_back_different_stops_the_run(self):
        class Corrupting(RecordingClient):
            """Stores the first point of each write with its vector flipped, as a broken transfer would."""

            def upsert(self, collection_name, points, **kwargs):
                points[0] = models.PointStruct(id=points[0].id, vector=[-value for value in points[0].vector],
                                               payload=points[0].payload)
                return self.inner.upsert(collection_name, points=points, **kwargs)

        with self.assertRaises(PublishError) as caught:
            publish(self.source, Corrupting(), E5, ("pdf",), "run-1")
        self.assertIn("vector differs", str(caught.exception))

    def test_a_bad_source_copies_nothing(self):
        self.source.delete_collection(VIDEO_NAME)
        with self.assertRaises(PublishError):
            publish(self.source, self.target, E5, ("pdf", "video"), "run-1")
        self.assertFalse(self.target.collection_exists(PDF_NAME))  # checked before the first write

    def test_a_model_neither_the_cloud_nor_a_demo_app_can_embed_questions_for_is_refused(self):
        # mpnet runs on sentence-transformers and torch, which no demo app installs, and has no cloud model.
        with self.assertRaises(PublishError):
            publish(self.source, self.target, PROFILES["mpnet"], ("pdf",), "run-1")

    def test_an_onnx_model_whose_questions_the_app_embeds_is_copied(self):
        # EmbeddingGemma 2 has no cloud model: its demo app (feat/p5-20) embeds questions itself with onnxruntime.
        gemma = PROFILES["embeddinggemma-2-int8"]
        names = {kind: collection_name(kind, gemma) for kind in ("pdf", "video")}
        for kind, name in names.items():
            fill(self.source, name, kind, dims=gemma.dims)
        publish(self.source, self.target, gemma, ("pdf", "video"), "run-1")
        self.assertEqual({kind: self.target.count(name).count for kind, name in names.items()},
                         {"pdf": 6, "video": 6})
        self.assertEqual(self.target.get_collection(names["pdf"]).config.params.vectors.size, 768)


class UndoTest(unittest.TestCase):
    def setUp(self):
        self.source, self.target = QdrantClient(":memory:"), RecordingClient()
        fill(self.source, PDF_NAME, "pdf")
        fill(self.source, VIDEO_NAME, "video")

    def test_undo_removes_the_collections_of_that_run(self):
        publish(self.source, self.target, E5, ("pdf", "video"), "run-1")
        self.assertEqual(undo(self.target, E5, ("pdf", "video"), "run-1"), {PDF_NAME: 6, VIDEO_NAME: 6})
        self.assertFalse(self.target.collection_exists(PDF_NAME))
        self.assertFalse(self.target.collection_exists(VIDEO_NAME))

    def test_undo_leaves_other_runs_alone(self):
        publish(self.source, self.target, E5, ("pdf",), "run-1")
        publish(self.source, self.target, E5, ("video",), "run-2")
        self.assertEqual(undo(self.target, E5, ("pdf", "video"), "run-1"), {PDF_NAME: 6, VIDEO_NAME: 0})
        self.assertEqual(self.target.count(VIDEO_NAME).count, 6)

    def test_undo_of_a_partly_shared_collection_deletes_only_that_runs_points(self):
        publish(self.source, self.target, E5, ("pdf",), "run-1")
        self.target.set_payload(PDF_NAME, payload={RUN_FIELD: "other"},
                                points=[point.id for point in self.target.scroll(PDF_NAME, limit=2)[0]], wait=True)
        self.assertEqual(undo(self.target, E5, ("pdf",), "run-1"), {PDF_NAME: 4})
        self.assertEqual(self.target.count(PDF_NAME).count, 2)


def stored_items(client: QdrantClient, name: str) -> dict[str, int]:
    """{item_id: points} of a target collection."""
    found: dict[str, int] = {}
    for point in client.scroll(name, limit=1000, with_payload=True)[0]:
        found[point.payload["item_id"]] = found.get(point.payload["item_id"], 0) + 1
    return found


class ItemsTest(unittest.TestCase):
    """--items: only the listed items are checked, copied and read back."""

    def setUp(self):
        self.source, self.target = QdrantClient(":memory:"), RecordingClient()
        fill(self.source, PDF_NAME, "pdf", items=3, chunks=2)
        fill(self.source, VIDEO_NAME, "video", items=2, chunks=3)
        self.items = {"pdf": {"pdf-0": "Title 0", "pdf-2": "Title 2"}, "video": {"video-1": "Title 1"}}

    def test_only_the_listed_items_are_copied(self):
        publish(self.source, self.target, E5, ("pdf", "video"), "run-1", batch=3, items=self.items)
        self.assertEqual(stored_items(self.target, PDF_NAME), {"pdf-0": 2, "pdf-2": 2})
        self.assertEqual(stored_items(self.target, VIDEO_NAME), {"video-1": 3})

    def test_check_source_counts_only_the_listed_items(self):
        found = check_source(self.source, E5, "pdf", self.items["pdf"])
        self.assertEqual((found.points, found.items, found.problems), (4, 2, ()))

    def test_a_listed_item_missing_from_the_source_copies_nothing(self):
        self.items["pdf"]["pdf-9"] = "Title 9"  # a typo'd id would otherwise drop a resource without a word
        with self.assertRaises(PublishError) as caught:
            publish(self.source, self.target, E5, ("pdf", "video"), "run-1", items=self.items)
        self.assertIn("pdf-9", str(caught.exception))
        self.assertFalse(self.target.collection_exists(PDF_NAME))
        self.assertFalse(self.target.collection_exists(VIDEO_NAME))

    def test_a_listed_title_that_differs_copies_nothing(self):
        self.items["video"]["video-1"] = "Another video"
        with self.assertRaises(PublishError) as caught:
            publish(self.source, self.target, E5, ("pdf", "video"), "run-1", items=self.items)
        self.assertIn("Another video", str(caught.exception))
        self.assertFalse(self.target.collection_exists(PDF_NAME))

    def test_a_kind_the_items_file_does_not_list_is_refused(self):
        del self.items["video"]
        with self.assertRaises(PublishError) as caught:
            publish(self.source, self.target, E5, ("pdf", "video"), "run-1", items=self.items)
        self.assertIn("video", str(caught.exception))
        self.assertFalse(self.target.collection_exists(PDF_NAME))


class LoadItemsTest(unittest.TestCase):
    def load(self, content: str):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
            handle.write(content)
        self.addCleanup(os.remove, handle.name)
        return load_items(handle.name)

    def test_a_good_file_gives_ids_and_titles_per_kind(self):
        self.assertEqual(self.load('{"pdf": {"a": "A"}, "video": {"b": "B"}}'), {"pdf": {"a": "A"}, "video": {"b": "B"}})

    def test_keys_starting_with_an_underscore_are_notes(self):
        self.assertEqual(self.load('{"_why": "demo scope", "pdf": {"a": "A"}}'), {"pdf": {"a": "A"}})

    def test_bad_files_are_refused(self):
        for content in ("not json", "[]", '{"pdf": {}}', '{"audio": {"a": "A"}}', '{"pdf": ["a"]}',
                        '{"pdf": {"a": 1}}', '{"pdf": {"": "A"}}', "{}"):
            with self.subTest(content=content), self.assertRaises(PublishError):
                self.load(content)

    def test_a_missing_file_is_refused(self):
        with self.assertRaises(PublishError):
            load_items("/nonexistent/items.json")


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        self.source, self.target = QdrantClient(":memory:"), RecordingClient()
        fill(self.source, PDF_NAME, "pdf")
        fill(self.source, VIDEO_NAME, "video")
        self.made = []

    def make_client(self, url, api_key=None, timeout=None):
        self.made.append((url, api_key))
        return self.source if url == "http://source.invalid" else self.target

    def run_main(self, *argv, env=None) -> tuple[int, str]:
        out = io.StringIO()
        handler = logging.StreamHandler(out)
        logging.getLogger().addHandler(handler)
        self.addCleanup(logging.getLogger().removeHandler, handler)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = publish_index.main(["--source-url", "http://source.invalid", *argv], make_client=self.make_client,
                                      environ=env or {})
        return code, out.getvalue()

    def test_the_dry_run_reads_the_source_only_and_says_what_it_would_copy(self):
        self.target = NoCalls()
        code, out = self.run_main(env={"QDRANT_CLOUD_URL": "https://cluster.invalid", "QDRANT_CLOUD_MANAGE_KEY": KEY})
        self.assertEqual(code, 0)
        self.assertEqual(self.made, [("http://source.invalid", None)])
        self.assertIn(PDF_NAME, out)
        self.assertIn(VIDEO_NAME, out)
        self.assertIn("dry run", out)

    def test_write_copies_and_prints_how_to_undo_without_printing_the_key(self):
        code, out = self.run_main("--write", "--run-id", "run-7",
                                  env={"QDRANT_CLOUD_URL": "https://cluster.invalid", "QDRANT_CLOUD_MANAGE_KEY": KEY})
        self.assertEqual(code, 0, out)
        self.assertEqual(self.made[-1], ("https://cluster.invalid", KEY))
        self.assertEqual(self.target.count(PDF_NAME).count, 6)
        self.assertIn("--undo run-7", out)
        self.assertNotIn(KEY, out)

    def test_write_without_the_target_settings_fails_before_writing(self):
        code, out = self.run_main("--write", env={"QDRANT_CLOUD_URL": "https://cluster.invalid"})
        self.assertEqual(code, 2)
        self.assertIn("QDRANT_CLOUD_MANAGE_KEY", out)
        self.assertFalse(self.target.collection_exists(PDF_NAME))

    def test_a_key_on_the_command_line_is_not_accepted(self):
        # A key in argv lands in the shell history and the process list.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            publish_index.parse_args(["--source-url", "http://source.invalid", "--api-key", KEY], {})

    def test_embeddinggemma_can_be_chosen_and_a_torch_model_cannot(self):
        self.assertEqual(publish_index.parse_args(["--profile", "embeddinggemma-2-int8"], {}).profile,
                         "embeddinggemma-2-int8")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            publish_index.parse_args(["--profile", "mpnet"], {})

    def test_a_bad_source_ends_with_exit_code_1_and_writes_nothing(self):
        self.source.delete_collection(VIDEO_NAME)
        code, out = self.run_main("--write", env={"QDRANT_CLOUD_URL": "https://cluster.invalid",
                                                  "QDRANT_CLOUD_MANAGE_KEY": KEY})
        self.assertEqual(code, 1)
        self.assertIn("not in the source", out)
        self.assertFalse(self.target.collection_exists(PDF_NAME))


    def items_file(self, items: dict) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(items, handle)
        self.addCleanup(os.remove, handle.name)
        return handle.name

    def test_the_dry_run_with_items_counts_only_those_items(self):
        self.target = NoCalls()
        path = self.items_file({"pdf": {"pdf-1": "Title 1"}, "video": {"video-0": "Title 0", "video-2": "Title 2"}})
        code, out = self.run_main("--items", path)
        self.assertEqual(code, 0, out)
        self.assertIn(f"{PDF_NAME} (pdf): 2 points, 1 items", out)
        self.assertIn(f"{VIDEO_NAME} (video): 4 points, 2 items", out)
        self.assertIn(path, out)

    def test_write_with_items_copies_only_those_items(self):
        path = self.items_file({"pdf": {"pdf-1": "Title 1"}, "video": {"video-0": "Title 0"}})
        code, out = self.run_main("--write", "--items", path, env={"QDRANT_CLOUD_URL": "https://cluster.invalid",
                                                                   "QDRANT_CLOUD_MANAGE_KEY": KEY})
        self.assertEqual(code, 0, out)
        self.assertEqual(stored_items(self.target, PDF_NAME), {"pdf-1": 2})
        self.assertEqual(stored_items(self.target, VIDEO_NAME), {"video-0": 2})

    def test_a_bad_items_file_ends_with_exit_code_2_and_writes_nothing(self):
        code, out = self.run_main("--write", "--items", self.items_file({"pdf": {}}),
                                  env={"QDRANT_CLOUD_URL": "https://cluster.invalid", "QDRANT_CLOUD_MANAGE_KEY": KEY})
        self.assertEqual(code, 2)
        self.assertFalse(self.target.collection_exists(PDF_NAME))


if __name__ == "__main__":
    unittest.main()
