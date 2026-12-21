"""Integration test: gates T1, I1-I8, R1 and R2 on a real, throwaway Qdrant server.

What: embeds the pilot chunk run again, indexes the stored vector run with the real command and compares Qdrant search
with an exact NumPy ranking.
Why: gates were fixed before the first run in docs/experiments/2026-12-01-qdrant-index-e5.md (e5-small) and
docs/experiments/2026-12-02-qdrant-index-mpnet.md (mpnet).
How: needs INTEGRATION=1, QDRANT_TEST_URL, VECTORS_RUN, CHUNKS_RUN, MODEL_DIR (or E5_DIR) and GOLD (queries.jsonl).
PROFILE picks the model (default e5-small). Run it once with PHASE=main, restart Qdrant, then once with
PHASE=after-restart (gate I7). RESULTS=<file> saves the numbers.
Side effects: DELETES and writes collections on QDRANT_TEST_URL, so it refuses the local Looma Qdrant. Writes temporary
folders and RESULTS. No MongoDB, no internet.
"""

import contextlib
import io
import json
import os
import shutil
import time
import unittest
import uuid
from urllib.parse import urlparse

import numpy as np
from qdrant_client import QdrantClient, models

from appai.cli.embed_chunks import main as embed_main
from appai.cli.index_chunks import main as index_main
from appai.common.chunk_embeddings import load_embeddings
from appai.common.chunk_index import load_run
from appai.common.embedding_profiles import PROFILES, sha256_file
from tests.support import temp_dir

ENABLED = os.environ.get("INTEGRATION") == "1" and "QDRANT_TEST_URL" in os.environ
PHASE = os.environ.get("PHASE", "main")
TOLERANCE = 1e-5
PROFILE = os.environ.get("PROFILE", "e5-small")
MODEL_DIR = os.environ.get("MODEL_DIR") or os.environ.get("E5_DIR", "")
# T1 for e5 (ONNX) demands identical bytes, as its record fixed. PyTorch's CPU kernels may not, so the mpnet record
# fixed a largest difference of 1e-6 instead (docs/experiments/2026-12-02-qdrant-index-mpnet.md, gate T1).
REEMBED_TOLERANCE = {"e5-small": 0.0, "mpnet": 1e-6}
# This test deletes collections: never let it reach the Qdrant that holds real data.
PROTECTED_HOSTS, PROTECTED_PORT = {"looma-qdrant"}, 46333


def read_json(path: str) -> dict:
    """Reads one JSON file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def chapter_counts(chunks: list[dict], chapters: tuple[str, ...]) -> dict:
    """Chunks per chapter id, counted from the files (a chunk may list several chapters), for gate I8."""
    def ids(chunk: dict) -> list:
        return chunk["ch_id"] if isinstance(chunk["ch_id"], list) else [chunk["ch_id"]]
    return {chapter: sum(chapter in ids(chunk) for chunk in chunks) for chapter in chapters}


@unittest.skipUnless(ENABLED, "set INTEGRATION=1, QDRANT_TEST_URL, VECTORS_RUN, CHUNKS_RUN, MODEL_DIR, GOLD")
class IndexPilotTest(unittest.TestCase):
    results: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.url = os.environ["QDRANT_TEST_URL"]
        parsed = urlparse(cls.url)
        if parsed.hostname in PROTECTED_HOSTS or parsed.port == PROTECTED_PORT:
            raise RuntimeError(f"refusing to test against {cls.url}")
        cls.client = QdrantClient(url=cls.url, timeout=60)
        cls.run_dir = os.environ["VECTORS_RUN"]
        cls.run_ = load_run(cls.run_dir)
        cls.name = cls.run_.collection
        if cls.run_.profile.name != PROFILE:
            raise RuntimeError(f"VECTORS_RUN is a {cls.run_.profile.name} run, PROFILE is {PROFILE}")
        cls.n = len(cls.run_.chunks)  # read from the run: chunk counts differ per model
        cls.dims = cls.run_.profile.dims

    @classmethod
    def tearDownClass(cls):
        if os.environ.get("RESULTS"):
            with open(os.environ["RESULTS"], "w", encoding="utf-8") as handle:
                json.dump(cls.results, handle, indent=1, sort_keys=True)
        cls.client.close()

    # helpers -----------------------------------------------------------------

    def index(self, run_dir: str, *flags: str, url: str | None = None) -> tuple[int, str, str]:
        """Runs the real command; returns (exit code, summary line, logged messages)."""
        out = io.StringIO()
        with self.assertLogs("appai", "DEBUG") as logs, contextlib.redirect_stdout(out):
            code = index_main(["--vectors", run_dir, "--url", url or self.url, *flags])
            __import__("logging").getLogger("appai").debug("end")
        return code, out.getvalue().strip(), "\n".join(logs.output)

    def fresh(self) -> None:
        """An index holding exactly the pilot run."""
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        self.assertEqual(self.index(self.run_dir, "--write")[0], 0)

    def snapshot(self) -> dict:
        """Everything stored, as {collection: {id: (payload, vector)}}."""
        state = {}
        for found in self.client.get_collections().collections:
            points = self.client.scroll(found.name, limit=1000, with_payload=True, with_vectors=True)[0]
            state[found.name] = {p.id: (p.payload, p.vector) for p in points}
        return state

    def copy_run(self, name: str, edit_chunks=None, edit_manifest=None) -> str:
        """A copy of the run with changes; checksums are updated unless edit_manifest changes them."""
        folder = os.path.join(temp_dir(self), name)
        shutil.copytree(self.run_dir, folder)
        manifest = read_json(os.path.join(folder, "manifest.json"))
        if edit_chunks:
            path = os.path.join(folder, "chunks.jsonl")
            with open(path, encoding="utf-8") as handle:
                chunks = [json.loads(line) for line in handle]
            edit_chunks(chunks)
            with open(path, "w", encoding="utf-8") as handle:
                handle.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
            manifest["chunks"]["sha256"] = sha256_file(path)
        if edit_manifest:
            edit_manifest(manifest)
        with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        return folder

    def independent_check(self) -> float:
        """Reads the files and the server without the indexer's own verify(); returns the largest vector difference."""
        with open(os.path.join(self.run_dir, "chunks.jsonl"), encoding="utf-8") as handle:
            chunks = [json.loads(line) for line in handle]
        vectors = np.load(os.path.join(self.run_dir, "vectors.npy"))
        stored = self.snapshot()[self.name]
        self.assertEqual(len(stored), self.n)
        self.assertEqual(set(stored), {c["chunk_id"] for c in chunks})
        worst = 0.0
        for chunk, vector in zip(chunks, vectors):
            payload, found = stored[chunk["chunk_id"]]
            self.assertEqual(payload, chunk)
            worst = max(worst, float(np.abs(np.array(found) - vector).max()))
        self.assertLessEqual(worst, TOLERANCE)
        params = self.client.get_collection(self.name).config.params.vectors
        self.assertEqual((params.size, params.distance), (self.dims, models.Distance.COSINE))
        return worst

    # gates -------------------------------------------------------------------

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_t1_embedding_again_gives_the_same_vectors(self):
        out = temp_dir(self)
        with contextlib.redirect_stdout(io.StringIO()):
            code = embed_main(["--chunks", os.environ["CHUNKS_RUN"], "--profile", PROFILE, "--model-dir",
                               MODEL_DIR, "--out", out, "--write", "--run-id", "again"])
        self.assertEqual(code, 0)
        again = sha256_file(os.path.join(out, "again", "vectors.npy"))
        stored = read_json(os.path.join(self.run_dir, "manifest.json"))["vectors"]["sha256"]
        diff = float(np.abs(np.load(os.path.join(out, "again", "vectors.npy")) - self.run_.vectors).max())
        self.results["T1"] = {"sha256": again, "same_sha256": again == stored, "max_vector_diff": diff}
        if REEMBED_TOLERANCE[PROFILE] == 0.0:
            self.assertEqual(again, stored)
        else:
            self.assertLessEqual(diff, REEMBED_TOLERANCE[PROFILE])

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_i1_dry_run_creates_nothing(self):
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        before = self.snapshot()
        code, line, _ = self.index(self.run_dir)
        self.results["I1"] = line
        self.assertEqual((code, self.snapshot()), (0, before))
        self.assertIn(f"new={self.n}", line)

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_i2_write_stores_every_chunk_unchanged(self):
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        started = time.perf_counter()
        code, line, _ = self.index(self.run_dir, "--write")
        seconds = time.perf_counter() - started
        self.assertEqual(code, 0)
        self.results["I2"] = {"line": line, "seconds": round(seconds, 2), "max_vector_diff": self.independent_check()}

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_i3_writing_again_replaces(self):
        self.fresh()
        code, line, _ = self.index(self.run_dir, "--write")
        self.results["I3"] = line
        self.assertEqual(code, 0)
        for part in ("new=0", f"replaced={self.n}", f"points_in_collection={self.n}"):
            self.assertIn(part, line)

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_i4_stale_point_is_reported_then_deleted_only_when_asked(self):
        self.fresh()
        old_id = self.run_.chunks[-1]["chunk_id"]
        new_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "replacement"))
        changed = self.copy_run("changed", edit_chunks=lambda c: c[-1].update(chunk_id=new_id))
        others = {k: v for k, v in self.snapshot()[self.name].items() if k != old_id}

        code, dry, warning = self.index(changed, "--delete-stale")  # without --write: nothing may change
        self.assertEqual((code, self.client.count(self.name).count), (0, self.n))
        self.assertIn("1 stale points", warning)
        code, kept, warning = self.index(changed, "--write")
        self.assertEqual((code, self.client.count(self.name).count), (0, self.n + 1))
        self.assertIn("1 stale points", warning)
        code, removed, _ = self.index(changed, "--write", "--delete-stale")
        after = self.snapshot()[self.name]
        self.results["I4"] = {"dry": dry, "write": kept, "delete": removed}
        self.assertEqual((code, len(after)), (0, self.n))
        self.assertNotIn(old_id, after)
        self.assertEqual({k: v for k, v in after.items() if k != new_id}, others)

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_i5_untrusted_input_exits_1_and_changes_nothing(self):
        self.fresh()
        tampered = self.copy_run("tampered")
        with open(os.path.join(tampered, "vectors.npy"), "r+b") as handle:
            handle.seek(200)
            byte = handle.read(1)
            handle.seek(200)
            handle.write(bytes([byte[0] ^ 1]))
        cases = {
            "tampered vectors": tampered,
            "wrong revision": self.copy_run("rev", edit_manifest=lambda m: m["profile"].update(revision="0" * 40)),
            "repeated chunk id": self.copy_run("twice", edit_chunks=lambda c: c[1].update(chunk_id=c[0]["chunk_id"])),
        }
        before = self.snapshot()
        messages = {}
        for case, folder in cases.items():
            with self.subTest(case):
                code, _, log = self.index(folder, "--write", "--delete-stale")
                messages[case] = log
                self.assertEqual(code, 1)
                self.assertEqual(self.snapshot(), before)
        with self.subTest("wrong collection size"):
            self.client.delete_collection(self.name)
            self.client.create_collection(self.name,
                                          vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE))
            before = self.snapshot()
            code, _, log = self.index(self.run_dir, "--write", "--delete-stale")
            messages["wrong collection size"] = log
            self.assertEqual((code, self.snapshot()), (1, before))
            self.assertEqual(self.client.get_collection(self.name).config.params.vectors.size, 8)
        self.results["I5"] = messages

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_i6_unreachable_server_and_missing_folder_exit_2(self):
        down = self.index(self.run_dir, url="http://127.0.0.1:1")
        missing = self.index(os.path.join(temp_dir(self), "absent"))
        self.results["I6"] = {"down": down[2], "missing": missing[2]}
        for code, _, log in (down, missing):
            self.assertEqual(code, 2)
            self.assertIn("ERROR", log)

    def test_i7_i8_points_and_filters(self):
        """Run in both phases; in after-restart it must find what the main phase left."""
        if PHASE == "main":
            self.fresh()
        self.independent_check()

        def count(key: str, value: str) -> int:
            return self.client.count(self.name, exact=True, count_filter=models.Filter(
                must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))])).count

        counts = {value: count("ch_id", value) for value in ("10S04", "8S03", "9S04")}
        counts["lang=ne"] = count("lang", "ne")
        self.results[f"I8 ({PHASE})"] = counts
        expected = chapter_counts(self.run_.chunks, ("10S04", "8S03", "9S04"))
        expected["lang=ne"] = 0
        self.assertEqual(counts, expected)

    @unittest.skipUnless(PHASE == "main", "main phase")
    def test_r1_r2_search_matches_exact_ranking_and_finds_the_page(self):
        self.fresh()
        with open(os.environ["GOLD"], encoding="utf-8") as handle:
            queries = [json.loads(line) for line in handle]
        self.assertEqual((len(queries), sum(bool(q["expected"]) for q in queries)), (53, 48))
        model = load_embeddings(PROFILES[PROFILE], MODEL_DIR)
        ids = self.run_.ids()
        row = {chunk_id: n for n, chunk_id in enumerate(ids)}
        ranks, negatives, differing, order_changes, mismatched = {}, {}, [], 0, 0.0
        embed_ms, search_ms = [], []

        for query in queries:
            started = time.perf_counter()
            vector = np.array(model.embed_query(query["query"]), dtype="<f4")
            embed_ms.append((time.perf_counter() - started) * 1000)
            started = time.perf_counter()
            top = self.client.query_points(self.name, query=vector.tolist(), limit=10, with_payload=False).points
            search_ms.append((time.perf_counter() - started) * 1000)

            exact = self.run_.vectors @ vector
            order = np.argsort(-exact, kind="stable")[:10]
            self.assertEqual(len({p.id for p in top}), 10)
            for rank, point in enumerate(top):
                score = float(exact[row[point.id]])
                mismatched = max(mismatched, abs(point.score - score))
                # A different chunk at this rank is allowed only when the two scores tie.
                if abs(score - float(exact[order[rank]])) > TOLERANCE:
                    differing.append((query["id"], rank + 1))
                order_changes += point.id != ids[order[rank]]

            everything = self.client.query_points(self.name, query=vector.tolist(), limit=len(ids),
                                                  with_payload=True).points
            if not query["expected"]:
                negatives[query["id"]] = round(everything[0].score, 4)
                continue
            pages = []
            for point in everything:
                for page in point.payload["pdf_pages"]:
                    if (point.payload["file"], page) not in pages:
                        pages.append((point.payload["file"], page))
            wanted = {(e["file"], e["page"]) for e in query["expected"]}
            found = [n for n, page in enumerate(pages[:10], start=1) if page in wanted]
            ranks[query["id"]] = (query["category"], found[0] if found else None, round(everything[0].score, 4))

        def summary(group: list) -> dict:
            return {"n": len(group), "hit@1": sum(r[1] == 1 for r in group),
                    "hit@3": sum(bool(r[1] and r[1] <= 3) for r in group),
                    "mrr@10": round(sum(1 / r[1] for r in group if r[1]) / len(group), 3)}

        metrics = {"all": summary(list(ranks.values()))}
        for category in sorted({r[0] for r in ranks.values()}):
            metrics[category] = summary([r for r in ranks.values() if r[0] == category])

        def percentiles(values: list) -> dict:
            return {"p50": round(float(np.percentile(values, 50)), 1), "p95": round(float(np.percentile(values, 95)), 1)}

        info = self.client.get_collection(self.name)
        self.results["R1"] = {"queries": len(queries), "tie_violations": differing, "positions_swapped": order_changes,
                              "max_score_diff": mismatched, "indexed_vectors_count": info.indexed_vectors_count}
        self.results["R2"] = {"metrics": metrics, "misses@3": {k: v for k, v in ranks.items()
                                                               if not v[1] or v[1] > 3},
                              "labelled_top_score": [min(r[2] for r in ranks.values()),
                                                     max(r[2] for r in ranks.values())],
                              "negative_top_scores": negatives}
        self.results["latency_ms"] = {"embed_query": percentiles(embed_ms), "qdrant_top10": percentiles(search_ms)}
        self.assertEqual(differing, [])
        self.assertLessEqual(mismatched, TOLERANCE)
        self.assertGreaterEqual(metrics["all"]["hit@3"], 44)


if __name__ == "__main__":
    unittest.main()
