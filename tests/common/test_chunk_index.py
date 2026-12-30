"""Unit tests for appai/common/chunk_index.py and appai/cli/index_chunks.py.

What: checks run loading, collection settings, stale-point detection, writing, read-back and the command's exit codes.
Why: a wrong point in the index raises no error, it only makes search worse (experiment 2026-12-01-qdrant-index-e5).
How: python -m unittest tests.common.test_chunk_index
Inputs: small embedding runs built here with random unit vectors; qdrant-client's in-memory mode.
Side effects: temporary folders only. No server, network or MongoDB.
"""

import contextlib
import hashlib
import io
import json
import os
import unittest
import uuid
from unittest import mock

import numpy as np
from qdrant_client import QdrantClient, models

from appai.cli import index_chunks
from appai.common import chunk_index
from appai.common.chunk_index import ChunkIndexError
from appai.common.embedding_profiles import PROFILES, sha256_file
from tests.support import temp_dir

E5 = PROFILES["e5-small"]


def make_chunk(number: int, item: str = "item-a", lang: str = "en", **extra) -> dict:
    """A chunk with the fields the indexer reads."""
    return {"chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{item}:{lang}:{number}")), "item_id": item,
            "lang": lang, "source_type": "pdf", "text": f"text {number} पाठ", "ch_id": ["10S04"], **extra}


def unit_vectors(count: int, dims: int = E5.dims, seed: int = 0) -> np.ndarray:
    """Random float32 rows of length 1."""
    rows = np.random.default_rng(seed).standard_normal((count, dims))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype("<f4")


def write_run(directory: str, chunks: list[dict], vectors: np.ndarray | None = None, name: str = "run",
              edit=None) -> str:
    """Writes an embedding run folder; edit(manifest) may change the manifest before it is saved."""
    folder = os.path.join(directory, name)
    os.makedirs(folder)
    vectors = unit_vectors(len(chunks)) if vectors is None else vectors
    with open(os.path.join(folder, "chunks.jsonl"), "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks)
    np.save(os.path.join(folder, "vectors.npy"), vectors, allow_pickle=False)
    manifest = {"schema": "looma.vectors/1", "source_type": "pdf", "count": len(chunks),
                "profile": {"name": E5.name, "revision": E5.revision},
                "chunks": {"sha256": sha256_file(os.path.join(folder, "chunks.jsonl"))},
                "vectors": {"sha256": sha256_file(os.path.join(folder, "vectors.npy"))}}
    if edit:
        edit(manifest)
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle)
    return folder


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)

    def load(self, chunks, **options):
        return chunk_index.load_run(write_run(self.dir, chunks, **options))

    def indexed(self, chunks, **options):
        run = self.load(chunks, **options)
        chunk_index.ensure_collection(self.client, run)
        chunk_index.upsert(self.client, run)
        return run

    def count(self, run):
        return self.client.count(run.collection, exact=True).count


class LoadRunTest(Base):
    def assert_refused(self, chunks, **options):
        with self.assertRaises(ChunkIndexError):
            self.load(chunks, **options)

    def test_good_run_names_the_collection_after_kind_model_and_revision(self):
        run = self.load([make_chunk(1), make_chunk(2)])
        self.assertEqual(run.collection, "chunks-pdf-e5-small-614241f6")
        self.assertEqual(run.vectors.shape, (2, 384))

    def test_runs_that_must_not_mix_get_their_own_collection(self):
        def edit(chunk_set, variant):
            def change(manifest):
                manifest["chunks"]["chunk_set"] = chunk_set
                manifest["embedded_text"] = {"variant": variant}
            return change
        base = "chunks-pdf-e5-small-614241f6"
        for chunk_set, variant, expected in (("corpus6-200", "text", f"{base}-corpus6-200-text"),
                                             ("corpus6-200", "full", f"{base}-corpus6-200-full"),
                                             ("corpus6-300", "full", f"{base}-corpus6-300-full"),
                                             (None, "full", f"{base}-full"), (None, "context", f"{base}-context"),
                                             (None, "text", base)):  # as named before 2026-12-28: search uses it
            with self.subTest(expected):
                run = self.load([make_chunk(1)], name=expected, edit=edit(chunk_set, variant))
                self.assertEqual(run.collection, expected)

    def test_a_bad_chunk_set_or_variant_is_refused(self):
        for number, (chunk_set, variant) in enumerate((("Corpus 6", "text"), (6, "text"), (None, "all"), (None, None))):
            def edit(manifest):
                manifest["chunks"]["chunk_set"] = chunk_set
                manifest["embedded_text"] = {"variant": variant}
            with self.subTest(chunk_set=chunk_set, variant=variant):
                self.assert_refused([make_chunk(1)], name=f"bad{number}", edit=edit)

    def test_changed_vectors_file_is_refused(self):
        folder = write_run(self.dir, [make_chunk(1)])
        with open(os.path.join(folder, "vectors.npy"), "r+b") as handle:
            handle.seek(-1, os.SEEK_END)
            last = handle.read(1)
            handle.seek(-1, os.SEEK_END)
            handle.write(bytes([last[0] ^ 1]))
        with self.assertRaises(ChunkIndexError):
            chunk_index.load_run(folder)

    def test_changed_chunks_file_is_refused(self):
        folder = write_run(self.dir, [make_chunk(1)])
        with open(os.path.join(folder, "chunks.jsonl"), "a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaises(ChunkIndexError):
            chunk_index.load_run(folder)

    def test_wrong_schema_revision_or_model_is_refused(self):
        edits = (lambda m: m.update(schema="looma.vectors/0"), lambda m: m["profile"].update(revision="0" * 40),
                 lambda m: m["profile"].update(name="other"), lambda m: m.pop("source_type"))
        for number, edit in enumerate(edits):
            with self.subTest(number):
                self.assert_refused([make_chunk(1)], name=f"run{number}", edit=edit)

    def test_repeated_chunk_id_is_refused(self):
        self.assert_refused([make_chunk(1), make_chunk(1)])

    def test_two_kinds_in_one_run_are_refused(self):
        self.assert_refused([make_chunk(1), {**make_chunk(2), "source_type": "video"}])

    def test_bad_vectors_are_refused(self):
        not_finite = unit_vectors(1)
        not_finite[0, 0] = np.nan
        for name, vectors in (("size", unit_vectors(1, dims=8)), ("length", unit_vectors(1) * 2),
                              ("nan", not_finite), ("rows", unit_vectors(2))):
            with self.subTest(name):
                self.assert_refused([make_chunk(1)], name=name, vectors=vectors)

    def test_missing_folder_raises_os_error(self):
        with self.assertRaises(OSError):
            chunk_index.load_run(os.path.join(self.dir, "absent"))


class CollectionTest(Base):
    def test_new_collection_gets_the_model_size_and_cosine(self):
        run = self.load([make_chunk(1)])
        self.assertFalse(chunk_index.check_collection(self.client, run))
        chunk_index.ensure_collection(self.client, run)
        params = self.client.get_collection(run.collection).config.params.vectors
        self.assertEqual((params.size, params.distance), (384, models.Distance.COSINE))

    def test_existing_collection_keeps_its_points(self):
        run = self.indexed([make_chunk(1)])
        chunk_index.ensure_collection(self.client, run)
        self.assertEqual(self.count(run), 1)

    def test_other_size_or_distance_is_refused(self):
        run = self.load([make_chunk(1)])
        for size, distance in ((8, models.Distance.COSINE), (384, models.Distance.DOT)):
            with self.subTest(size=size, distance=distance):
                self.client.create_collection(run.collection,
                                              vectors_config=models.VectorParams(size=size, distance=distance))
                with self.assertRaises(ChunkIndexError):
                    chunk_index.check_collection(self.client, run)
                self.client.delete_collection(run.collection)


class WriteAndVerifyTest(Base):
    def test_more_than_one_batch_is_written_once_and_verifies(self):
        run = self.indexed([make_chunk(n) for n in range(2 * chunk_index.BATCH + 5)])
        chunk_index.upsert(self.client, run)
        chunk_index.verify(self.client, run)
        self.assertEqual(self.count(run), 205)

    def test_payload_replacement_removes_old_fields(self):
        self.indexed([make_chunk(1, grade_lo=9)])
        run = self.indexed([make_chunk(1)], name="second")
        self.assertNotIn("grade_lo", self.client.retrieve(run.collection, ids=run.ids())[0].payload)

    def test_missing_point_fails_verification(self):
        run = self.indexed([make_chunk(1), make_chunk(2)])
        chunk_index.delete_points(self.client, run, {run.ids()[1]})
        with self.assertRaisesRegex(ChunkIndexError, "was not stored"):
            chunk_index.verify(self.client, run)

    def test_changed_payload_fails_verification(self):
        run = self.indexed([make_chunk(1)])
        self.client.set_payload(run.collection, payload={"lang": "ne"}, points=run.ids())
        with self.assertRaisesRegex(ChunkIndexError, "payload differs"):
            chunk_index.verify(self.client, run)

    def test_changed_vector_fails_verification(self):
        run = self.indexed([make_chunk(1)])
        self.client.update_vectors(run.collection, points=[
            models.PointVectors(id=run.ids()[0], vector=unit_vectors(1, seed=9)[0].tolist())])
        with self.assertRaisesRegex(ChunkIndexError, "vector differs"):
            chunk_index.verify(self.client, run)


class StaleTest(Base):
    def test_only_old_points_of_the_same_item_and_language_are_stale(self):
        old = self.indexed([make_chunk(1), make_chunk(2), make_chunk(1, lang="ne"), make_chunk(1, item="item-b")])
        new = self.load([make_chunk(1), make_chunk(3)], name="new")
        stored, stale = chunk_index.stored_ids(self.client, new)
        self.assertEqual(stored, {old.ids()[0]})
        self.assertEqual(stale, {old.ids()[1]})

    def test_an_item_removed_from_the_run_is_not_reported(self):
        """Documented limit (docs/qdrant.md): such points must be deleted by hand."""
        self.indexed([make_chunk(1), make_chunk(1, item="removed")])
        stale = chunk_index.stored_ids(self.client, self.load([make_chunk(1)], name="new"))[1]
        self.assertEqual(stale, set())

    def test_deleting_nothing_changes_nothing(self):
        run = self.indexed([make_chunk(1)])
        chunk_index.delete_points(self.client, run, set())
        self.assertEqual(self.count(run), 1)


class CommandTest(Base):
    def command(self, *argv):
        """Runs main() against the in-memory client; returns (exit code, standard output)."""
        out = io.StringIO()
        with mock.patch.object(index_chunks, "QdrantClient", return_value=self.client), \
                contextlib.redirect_stdout(out):
            return index_chunks.main(list(argv)), out.getvalue()

    def test_dry_run_writes_nothing(self):
        code, out = self.command("--vectors", write_run(self.dir, [make_chunk(1)]))
        self.assertEqual(code, 0)
        self.assertIn("new=1", out)
        self.assertEqual(self.client.get_collections().collections, [])

    def test_stale_points_are_deleted_only_with_write_and_delete_stale(self):
        old = self.indexed([make_chunk(1), make_chunk(2)])
        new = write_run(self.dir, [make_chunk(1)], name="new")
        for flags, left, deleted in ((("--delete-stale",), 2, 0), (("--write",), 2, 0),
                                     (("--write", "--delete-stale"), 1, 1)):
            with self.subTest(flags), self.assertLogs(index_chunks.logger, "WARNING") if not deleted else \
                    contextlib.nullcontext():
                code, out = self.command("--vectors", new, *flags)
                self.assertEqual((code, self.count(old)), (0, left))
                self.assertIn(f"deleted={deleted}", out)

    def test_bad_run_exits_1_and_missing_folder_exits_2(self):
        bad = write_run(self.dir, [make_chunk(1), make_chunk(1)])
        with self.assertLogs(index_chunks.logger, "ERROR"):
            self.assertEqual(self.command("--vectors", bad, "--write")[0], 1)
        with self.assertLogs(index_chunks.logger, "ERROR"):
            self.assertEqual(self.command("--vectors", os.path.join(self.dir, "absent"))[0], 2)
        self.assertEqual(self.client.get_collections().collections, [])

    def test_unreachable_server_exits_2(self):
        folder = write_run(self.dir, [make_chunk(1)])
        with self.assertLogs(index_chunks.logger, "ERROR"):
            self.assertEqual(index_chunks.main(["--vectors", folder, "--url", "http://127.0.0.1:1"]), 2)


if __name__ == "__main__":
    unittest.main()
