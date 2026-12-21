"""Integration test: failure and capacity gates P2-P8 of the Qdrant indexer.

What: interrupts writes, runs two writers, fills the disk, loads 71,000 synthetic chunks, offers a run made with other
model files and restores a snapshot.
Why: gates were fixed in docs/experiments/2026-12-01-qdrant-index-robustness.md before the first run.
How: needs INTEGRATION=1, QDRANT_TEST_URL, VECTORS_RUN and PHASE. A host script starts a throwaway Qdrant per gate,
runs one phase at a time and kills or limits containers; load phases also need E5_DIR and GOLD.
Phases: p2-pause (blocks until the host kills it or Qdrant), p2-recover, p3, p4, load (P5 and P6), p7, p8.
Side effects: DELETES and writes collections on QDRANT_TEST_URL, so it refuses the local Looma Qdrant. Writes temporary
folders, RESULTS, and in p2-pause the files PAUSED and reads RESUME. No MongoDB, no internet.
"""

import contextlib
import io
import json
import os
import resource
import subprocess
import sys
import time
import unittest
import uuid
from urllib.parse import urlparse

import numpy as np
from qdrant_client import QdrantClient, models

from appai.cli.index_chunks import main as index_main
from appai.common.chunk_embeddings import load_embeddings
from appai.common.chunk_index import load_run
from appai.common.embedding_profiles import PROFILES
from tests.common.test_chunk_index import write_run
from tests.support import temp_dir

PHASE = os.environ.get("PHASE", "")
ENABLED = os.environ.get("INTEGRATION") == "1" and "QDRANT_TEST_URL" in os.environ and bool(PHASE)
TOLERANCE = 1e-5
SMALL, SMALL_ITEMS = 3000, 100
LARGE, LARGE_ITEMS = 71000, 2000  # upper end of the earlier full-library chunk estimate
PAUSE_AFTER = 15                  # write requests, of 30
NOISE = 0.6                       # length of the random part added to a pilot vector
# This test deletes collections: never let it reach the Qdrant that holds real data.
PROTECTED_HOSTS, PROTECTED_PORT = {"looma-qdrant"}, 46333


def pilot() -> tuple[list[dict], np.ndarray]:
    """The 109 pilot chunks and their vectors."""
    run = load_run(os.environ["VECTORS_RUN"])
    return run.chunks, run.vectors


def near(base: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Seeded unit vectors scattered around the base vectors."""
    random = np.random.default_rng(seed)
    noise = random.standard_normal((count, base.shape[1]))
    noise *= NOISE / np.linalg.norm(noise, axis=1, keepdims=True)
    rows = base[random.integers(0, len(base), count)] + noise
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype("<f4")


def synthetic(count: int, items: int, version: int = 1) -> tuple[list[dict], np.ndarray]:
    """A synthetic run. In version 2, every second chunk has a new id and the others are unchanged."""
    chunks, vectors = pilot()
    made = []
    for number in range(count):
        tag = version if number % 2 else 1
        made.append({**chunks[number % len(chunks)],
                     "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"synthetic:{number}:{tag}")),
                     "item_id": f"item-{number % items:05d}"})
    return made, near(vectors, count, seed=1)


@unittest.skipUnless(ENABLED, "set INTEGRATION=1, QDRANT_TEST_URL, VECTORS_RUN, PHASE")
class RobustnessTest(unittest.TestCase):
    def setUp(self):
        self.url = os.environ["QDRANT_TEST_URL"]
        parsed = urlparse(self.url)
        if parsed.hostname in PROTECTED_HOSTS or parsed.port == PROTECTED_PORT:
            raise RuntimeError(f"refusing to test against {self.url}")
        self.client = QdrantClient(url=self.url, timeout=120)
        self.addCleanup(self.client.close)
        self.name = load_run(os.environ["VECTORS_RUN"]).collection
        self.results: dict = {}
        self.addCleanup(self.save)

    def save(self):
        if os.environ.get("RESULTS") and self.results:  # skipped tests have none and must not overwrite
            with open(os.environ["RESULTS"], "w", encoding="utf-8") as handle:
                json.dump(self.results, handle, indent=1, sort_keys=True)

    def only(self, phase: str):
        if PHASE != phase:
            self.skipTest(f"PHASE={phase}")

    # helpers -----------------------------------------------------------------

    def folder(self, chunks: list[dict], vectors: np.ndarray, name: str, edit=None) -> str:
        return write_run(temp_dir(self), chunks, vectors, name, edit)

    def index(self, run_dir: str, *flags: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = index_main(["--vectors", run_dir, "--url", self.url, *flags])
        return code, out.getvalue().strip()

    def reset(self):
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)

    def stored_ids(self) -> set[str]:
        found, offset = set(), None
        while True:
            points, offset = self.client.scroll(self.name, limit=2000, offset=offset, with_payload=False)
            found.update(point.id for point in points)
            if offset is None:
                return found

    def assert_holds_exactly(self, chunks: list[dict], vectors: np.ndarray):
        """Same ids, payloads and vectors, read without the indexer's own verify()."""
        self.assertEqual(self.stored_ids(), {chunk["chunk_id"] for chunk in chunks})
        self.assert_contains(chunks, vectors)

    def assert_contains(self, chunks: list[dict], vectors: np.ndarray):
        for start in range(0, len(chunks), 500):
            part = chunks[start:start + 500]
            found = {p.id: p for p in self.client.retrieve(self.name, ids=[c["chunk_id"] for c in part],
                                                           with_payload=True, with_vectors=True)}
            for chunk, vector in zip(part, vectors[start:start + 500]):
                point = found[chunk["chunk_id"]]
                self.assertEqual(point.payload, chunk)
                self.assertLessEqual(float(np.abs(np.array(point.vector) - vector).max()), TOLERANCE)

    # P2 ----------------------------------------------------------------------

    def test_p2_pause(self):
        self.only("p2-pause")
        self.reset()
        self.assertEqual(self.index(self.folder(*synthetic(SMALL, SMALL_ITEMS), "old"), "--write")[0], 0)
        new = self.folder(*synthetic(SMALL, SMALL_ITEMS, version=2), "new")
        original, calls = QdrantClient.upsert, []

        def pausing(client, *args, **kwargs):
            result = original(client, *args, **kwargs)
            calls.append(1)
            if len(calls) == PAUSE_AFTER:
                open(os.environ["PAUSED"], "w").close()
                deadline = time.monotonic() + 90
                while not os.path.exists(os.environ["RESUME"]):
                    if time.monotonic() > deadline:
                        raise RuntimeError("the host did not interrupt the write")
                    time.sleep(0.2)
            return result

        QdrantClient.upsert = pausing
        self.addCleanup(setattr, QdrantClient, "upsert", original)
        code, line = self.index(new, "--write", "--delete-stale")  # reached only when Qdrant was killed
        self.results = {"exit_after_qdrant_was_killed": code, "line": line, "batches_before": PAUSE_AFTER}
        self.assertNotEqual(code, 0)

    def test_p2_recover(self):
        self.only("p2-recover")
        old, old_vectors = synthetic(SMALL, SMALL_ITEMS)
        new, new_vectors = synthetic(SMALL, SMALL_ITEMS, version=2)
        stored = self.stored_ids()
        old_ids, new_ids = {c["chunk_id"] for c in old}, {c["chunk_id"] for c in new}
        self.results = {"points_while_interrupted": len(stored), "old_missing": len(old_ids - stored),
                        "new_only_present": len(stored - old_ids), "new_only_expected": len(new_ids - old_ids)}
        self.assertEqual(old_ids - stored, set())
        self.assertTrue(0 < len(stored - old_ids) < len(new_ids - old_ids), "the write was not partial")
        code, line = self.index(self.folder(new, new_vectors, "new"), "--write", "--delete-stale")
        self.results["rerun"] = line
        self.assertEqual(code, 0)
        self.assert_holds_exactly(new, new_vectors)

    # P3 ----------------------------------------------------------------------

    def test_p3_two_writers(self):
        self.only("p3")
        chunks, vectors = synthetic(SMALL, SMALL_ITEMS)
        run = self.folder(chunks, vectors, "run")
        command = [sys.executable, "-m", "appai.cli.index_chunks", "--vectors", run, "--url", self.url,
                   "--write", "--delete-stale"]
        rounds = []
        for number in range(10):
            self.reset()
            writers = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                       for _ in range(2)]
            outputs = [writer.communicate(timeout=120) for writer in writers]
            errors = [line for _, err in outputs for line in err.splitlines() if line.startswith("ERROR")]
            rounds.append({"round": number, "exit": [w.returncode for w in writers],
                           "points": len(self.stored_ids()), "errors": [e[:300] for e in errors]})
            self.results = {"rounds": rounds}
            self.assert_holds_exactly(chunks, vectors)

    # P4 ----------------------------------------------------------------------

    def test_p4_disk_full(self):
        self.only("p4")
        chunks, vectors = pilot()
        self.reset()
        self.assertEqual(self.index(os.environ["VECTORS_RUN"], "--write")[0], 0)
        large = self.folder(*synthetic(LARGE, LARGE_ITEMS), "large")
        with self.assertLogs("appai", "ERROR") as logs:
            code, _ = self.index(large, "--write")
        self.results = {"exit": code, "error": logs.output[0][:600]}
        self.assertNotEqual(code, 0)
        self.results["points_after"] = self.client.count(self.name, exact=True).count
        self.assert_contains(chunks, vectors)
        self.results["earlier_points_unchanged"] = True

    # P5 and P6 ---------------------------------------------------------------

    def test_load(self):
        self.only("load")
        self.reset()
        chunks, vectors = synthetic(LARGE, LARGE_ITEMS)
        run = self.folder(chunks, vectors, "large")
        started = time.monotonic()
        code, line = self.index(run, "--write")
        self.results = {"write_exit": code, "line": line, "write_verify_seconds": round(time.monotonic() - started, 1)}
        self.assertEqual(code, 0)

        started = time.monotonic()
        while True:  # Qdrant builds its approximate index after the write
            info = self.client.get_collection(self.name)
            if info.status == models.CollectionStatus.GREEN and info.indexed_vectors_count:
                break
            if time.monotonic() - started > 240:
                break
            time.sleep(2)
        self.results.update(status=info.status.value, indexed_vectors=info.indexed_vectors_count,
                            points=info.points_count, index_wait_seconds=round(time.monotonic() - started, 1))

        with open(os.environ["GOLD"], encoding="utf-8") as handle:
            questions = [json.loads(line)["query"] for line in handle]
        model = load_embeddings(PROFILES["e5-small"], os.environ["E5_DIR"])
        sets = {"synthetic": near(pilot()[1], 200, seed=2),
                "real": np.array([model.embed_query(q) for q in questions], dtype="<f4")}
        ids = [chunk["chunk_id"] for chunk in chunks]
        for name, queries in sets.items():
            overlaps, times = [], []
            for query in queries:
                started = time.perf_counter()
                found = self.client.query_points(self.name, query=query.tolist(), limit=10, with_payload=False).points
                times.append((time.perf_counter() - started) * 1000)
                exact = {ids[i] for i in np.argsort(-(vectors @ query))[:10]}
                overlaps.append(len(exact & {p.id for p in found}) / 10)
            self.results[name] = {"n": len(queries), "mean_overlap": round(float(np.mean(overlaps)), 4),
                                  "worst_overlap": min(overlaps),
                                  "p50_ms": round(float(np.percentile(times, 50)), 1),
                                  "p95_ms": round(float(np.percentile(times, 95)), 1)}

        started = time.monotonic()  # the stale check names every item in one filter
        again, line = self.index(run)
        self.results.update(dry_rerun=line, dry_rerun_seconds=round(time.monotonic() - started, 1),
                            writer_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
        self.assertEqual(again, 0)
        self.assertGreater(self.results["indexed_vectors"], 0)
        for name in sets:
            self.assertGreaterEqual(self.results[name]["mean_overlap"], 0.95, name)

    # P7 ----------------------------------------------------------------------

    def test_p7_other_model_files(self):
        self.only("p7")
        self.reset()
        chunks, vectors = pilot()
        profile = PROFILES["e5-small"]

        def other_files(manifest):
            manifest["profile"]["files"] = {name: "0" * 64 for name in profile.files}

        run = self.folder(chunks, vectors, "other-files", other_files)
        code, line = self.index(run, "--write")
        self.results = {"exit": code, "line": line, "collection_created": self.client.collection_exists(self.name)}
        self.assertEqual((code, self.results["collection_created"]), (1, False))

    # P8 ----------------------------------------------------------------------

    def test_p8_snapshot_restore(self):
        self.only("p8")
        self.reset()
        chunks, vectors = pilot()
        self.assertEqual(self.index(os.environ["VECTORS_RUN"], "--write")[0], 0)
        snapshot = self.client.create_snapshot(self.name, wait=True)
        self.client.delete_collection(self.name)
        self.assertFalse(self.client.collection_exists(self.name))
        self.client.recover_snapshot(self.name, location=f"file:///qdrant/snapshots/{self.name}/{snapshot.name}",
                                     wait=True)
        self.results = {"snapshot_bytes": snapshot.size}
        self.assert_holds_exactly(chunks, vectors)
        params = self.client.get_collection(self.name).config.params.vectors
        self.assertEqual((params.size, params.distance), (384, models.Distance.COSINE))
        self.results["restored_identical"] = True


if __name__ == "__main__":
    unittest.main()
