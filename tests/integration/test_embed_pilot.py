"""Integration test: gates E1, E3, E6, E8, E9, E12 with the real models on the 44 pilot pages. Offline.

Needs INTEGRATION=1, E5_DIR, MPNET_DIR (model folders), GOLD (queries.jsonl) and onnxruntime. RESULTS=<file> saves the
numbers. Metrics and gates were fixed in docs/experiments/2026-11-30-embedding-pilot.md before the first run.
Side effects: writes to a temporary folder, and to RESULTS when set.
"""

import json
import os
import resource
import unittest
from collections import defaultdict

import numpy as np

from appai.cli.chunk import main as chunk_main
from appai.cli.embed_chunks import main as embed_main
from appai.common.chunk_embeddings import OnnxEmbeddings, check_vectors, load_embeddings, open_session, read_vectors
from appai.common.chunking import ChunkConfig, TokenCounter
from appai.common.embedding_profiles import PROFILES, sha256_file
from tests.support import temp_dir

ENABLED = os.environ.get("INTEGRATION") == "1" and "E5_DIR" in os.environ
PAGES = os.path.join(os.environ.get("INGEST_DIR", "data/ingest"), "pilot-10S04-transcript-unreviewed", "pages.jsonl")
DIRS = {"e5-small": os.environ.get("E5_DIR"), "mpnet": os.environ.get("MPNET_DIR")}


def page_ranking(chunks, order):
    """Pages in the order their chunks rank, each once."""
    pages = []
    for i in order:
        for page in chunks[i]["pdf_pages"]:
            if (chunks[i]["file"], page) not in pages:
                pages.append((chunks[i]["file"], page))
    return pages


def score(chunks, vectors, query_vectors, queries):
    """Metrics per category over labelled queries, hits per query, and top scores of unlabelled ones."""
    rows, negatives = [], {}
    for query, vector in zip(queries, query_vectors):
        scores = vectors @ vector
        order = np.argsort(-scores, kind="stable")
        expected = {(e["file"], e["page"]) for e in query["expected"]}
        if not expected:
            negatives[query["id"]] = round(float(scores[order[0]]), 3)
            continue
        ranks = [n for n, page in enumerate(page_ranking(chunks, order)[:10], start=1) if page in expected]
        in_chunks = any((chunks[i]["file"], p) in expected for i in order[:3] for p in chunks[i]["pdf_pages"])
        rows.append((query["id"], query["category"], ranks[0] if ranks else None, in_chunks, float(scores[order[0]])))
    metrics = {}
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[row[1]].append(row)
    for name, group in sorted(groups.items()):
        metrics[name] = {"n": len(group), "hit@1": sum(r[2] == 1 for r in group),
                         "hit@3": sum(bool(r[2] and r[2] <= 3) for r in group),
                         "chunk_hit@3": sum(r[3] for r in group),
                         "mrr@10": round(sum(1 / r[2] for r in group if r[2]) / len(group), 3)}
    return {"metrics": metrics, "misses@3": [(r[0], r[2]) for r in rows if not r[2] or r[2] > 3],
            "top_score": [round(min(r[4] for r in rows), 3), round(max(r[4] for r in rows), 3)],
            "negative_top_scores": negatives}


@unittest.skipUnless(ENABLED, "set INTEGRATION=1, E5_DIR, MPNET_DIR, GOLD")
class PilotEmbeddingTest(unittest.TestCase):
    def build(self, profile, run_id, *extra):
        out = os.path.join(self.dir, "vectors")
        self.assertEqual(embed_main(["--chunks", os.path.join(self.dir, "chunks", profile), "--profile", profile,
                                     "--model-dir", DIRS[profile], "--out", out, "--write", "--run-id", run_id, *extra]), 0)
        return os.path.join(out, run_id)

    def test_gates(self):
        self.dir = temp_dir(self)
        with open(os.environ["GOLD"], encoding="utf-8") as handle:
            queries = [json.loads(line) for line in handle]
        with open(PAGES, encoding="utf-8") as handle:
            pages = [json.loads(line) for line in handle]
        self.assertEqual(sum(bool(q["expected"]) for q in queries), 48)
        results = {}

        for profile, model_dir in DIRS.items():
            self.assertEqual(chunk_main(["--input", PAGES, "--profile", profile, "--tokenizer",
                                         os.path.join(model_dir, "tokenizer.json"), "--out",
                                         os.path.join(self.dir, "chunks"), "--write", "--run-id", profile]), 0)
            first = self.build(profile, f"{profile}-a")
            again = self.build(profile, f"{profile}-b", "--threads", "1")
            self.assertEqual(sha256_file(os.path.join(first, "chunks.jsonl")),                              # E12
                             sha256_file(os.path.join(self.dir, "chunks", profile, "chunks.jsonl")))
            chunks, vectors = read_vectors(first)
            check_vectors(vectors.tolist(), len(chunks), PROFILES[profile])                                 # E3
            same = read_vectors(again)[1]
            results[f"{profile} threads 4 vs 1"] = {"identical": bool(np.array_equal(vectors, same)),
                                                   "max_diff": float(np.abs(vectors - same).max())}
            model = load_embeddings(PROFILES[profile], model_dir)
            shuffled = np.random.default_rng(0).permutation(len(chunks))
            other_order = np.array(model.embed_documents([chunks[i]["text"] for i in shuffled]), dtype="<f4")
            results[f"{profile} shuffled"] = {"identical": bool(np.array_equal(vectors[shuffled], other_order))}
            query_vectors = np.array([model.embed_query(q["query"]) for q in queries], dtype="<f4")
            results[profile] = {"chunks": len(chunks), **score(chunks, vectors, query_vectors, queries)}
            with open(os.path.join(first, "manifest.json"), encoding="utf-8") as handle:
                manifest = json.load(handle)
            results[profile]["run"] = {k: manifest[k] for k in ("seconds", "versions", "vectors", "machine")}
            if profile == "e5-small":
                results["e5 raw bytes sha256"] = __import__("hashlib").sha256(vectors.tobytes()).hexdigest()
                self.e5_extras(results, chunks, vectors, query_vectors, queries, pages, model)
        results["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        text = json.dumps(results, indent=1)
        print(text)
        if os.environ.get("RESULTS"):
            with open(os.environ["RESULTS"], "w", encoding="utf-8") as handle:
                handle.write(text + "\n")

        for check in ("threads 4 vs 1", "shuffled"):
            self.assertTrue(results[f"e5-small {check}"]["identical"])                                      # E1
        hits = results["e5-small"]["metrics"]["all"]["hit@3"]
        self.assertGreaterEqual(hits, 44)                                                                   # E8
        self.assertGreaterEqual(hits, results["per-page splitter"]["metrics"]["all"]["hit@3"])              # E8
        self.assertLessEqual(results["shuffled control"]["mean_hit@3"], 0.20)                               # E9

    def e5_extras(self, results, chunks, vectors, query_vectors, queries, pages, model):
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        profile = PROFILES["e5-small"]
        counter = TokenCounter(os.path.join(DIRS["e5-small"], "tokenizer.json"), profile.max_tokens, profile.passage_prefix)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=ChunkConfig.target - counter.full(""), chunk_overlap=ChunkConfig.overlap, length_function=counter.bare)
        naive = [{"file": row["source"]["file"], "pdf_pages": [row["source"]["pdf_page"]], "text": text}
                 for row in pages for text in splitter.split_text(row["text"]) if text.strip()]
        naive_vectors = np.array(model.embed_documents([c["text"] for c in naive]), dtype="<f4")
        results["per-page splitter"] = {"chunks": len(naive), **score(naive, naive_vectors, query_vectors, queries)}
        rates = []
        for seed in range(20):
            mixed = vectors[np.random.default_rng(seed).permutation(len(vectors))]
            rates.append(score(chunks, mixed, query_vectors, queries)["metrics"]["all"]["hit@3"] / 48)
        results["shuffled control"] = {"mean_hit@3": round(float(np.mean(rates)), 3), "max": round(max(rates), 3)}
        from tokenizers import Tokenizer
        int8 = OnnxEmbeddings(open_session(os.path.join(DIRS["e5-small"], "model.int8.onnx"), 4),
                              Tokenizer.from_file(os.path.join(DIRS["e5-small"], "tokenizer.json")), profile)
        int8_queries = np.array([int8.embed_query(q["query"]) for q in queries], dtype="<f4")
        results["int8 queries"] = score(chunks, vectors, int8_queries, queries)
