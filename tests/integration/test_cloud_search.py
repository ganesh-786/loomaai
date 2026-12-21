"""Integration test: search against the public demo's Qdrant Cloud, after appai/cli/publish_index.py copied the index.

What, with the gates fixed on 2026-12-07 before any cloud search was run:
- Q0 the cloud embeds a question in a grouped query: "What is heredity?" through the real cloud-mode retriever finds
  PDFs, and the first is from chapter 10S04 (every model put it first locally, 2026-12-02 run).
- Q1 the cloud's e5-small embeds questions as the local model does: for every golden question (38) and both kinds,
  the top 10 of the same cloud collection are the same points in the same order when the question is embedded by
  Qdrant Cloud and when it is embedded locally, and every score is within 0.002. The collection is the same on both
  sides, so any difference comes from the question's vector alone.
- Q3 a search answers fast enough: p95 of 20 cloud searches through the retriever <= 2.0 s, measured from where the
  test runs (not from Streamlit Community Cloud; not Box numbers).
- Q4 the web app's key can't write: re-creating an existing payload index with it is refused (401 or 403). That call
  would change nothing if a wrong key were accepted, so the probe is safe.
Q2 (memory of the web app) and Q5 (content links) are measured outside this file; see docs/deploy-public-demo.md.
Why: the public demo (feat/p5-17-public-search-demo) is only right if the cloud vectors match the local ones (same
model name is not proof), and its key must not be able to change the index.
How: needs INTEGRATION=1, QDRANT_CLOUD_URL, QDRANT_CLOUD_READ_KEY, qdrant-client >= 1.15 (cloud inference; the web app
pins 1.20.0) and, for Q1, SEARCH_MODELS_DIR with the pinned e5-small files. Run in the loomaai image, keys from the
secrets file and never on the command line:
    ( source ~/.config/looma/secrets.env && docker run ... -e INTEGRATION=1 -e QDRANT_CLOUD_URL \
        -e QDRANT_CLOUD_READ_KEY -e SEARCH_MODELS_DIR=/models ... python -m unittest -v tests.integration.test_cloud_search )
Side effects: about 100 cloud searches (the free tier's inference quota counts them); no writes (Q4 is refused).
Prints each failing question with both top-10 lists, so a failure shows its cause.
"""

import inspect
import os
import sys
import time
import unittest

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

APPAI = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "appai"))
GOLDEN = os.path.join(os.path.dirname(APPAI), "eval", "golden", "heredity-10S04-en-v1.csv")
CLOUD_INFERENCE = "cloud_inference" in inspect.signature(QdrantClient.__init__).parameters
ENABLED = (os.environ.get("INTEGRATION") == "1" and CLOUD_INFERENCE
           and all(os.environ.get(name) for name in ("QDRANT_CLOUD_URL", "QDRANT_CLOUD_READ_KEY")))
TOP = 10
SCORE_TOLERANCE = 0.002  # Q1
P95_LIMIT_S = 2.0        # Q3
LATENCY_RUNS = 20        # Q3
QUESTION = "What is heredity?"


def cloud_client() -> QdrantClient:
    return QdrantClient(url=os.environ["QDRANT_CLOUD_URL"], api_key=os.environ["QDRANT_CLOUD_READ_KEY"], timeout=60,
                        cloud_inference=True)


@unittest.skipUnless(ENABLED, "needs INTEGRATION=1, QDRANT_CLOUD_URL, QDRANT_CLOUD_READ_KEY and qdrant-client >= 1.15")
class CloudSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, APPAI)  # as the page: common.* (one copy of each class)
        from common.chunk_index import collection_name
        from common.embedding_profiles import PROFILES

        cls.profile = PROFILES["e5-small"]
        cls.collections = {kind: collection_name(kind, cls.profile) for kind in ("pdf", "video")}
        cls.client = cloud_client()

    def retrievers(self):
        from common.retrieval import CLOUD, build_retrievers

        return build_retrievers(self.client, ("pdf", "video"), self.profile, None, inference=CLOUD,
                                chunks_per_item=1)

    def test_q0_a_grouped_query_with_a_cloud_embedded_question_finds_the_chapter(self):
        results = self.retrievers()["pdf"].search(QUESTION, items=5)
        self.assertTrue(results, "no PDF above the cutoff")
        first = results[0].chunks[0].metadata
        self.assertIn("10S04", first.get("ch_id") or [], f"first PDF: {results[0].title} {first.get('ch_id')}")

    @unittest.skipUnless(os.environ.get("SEARCH_MODELS_DIR"), "Q1 needs SEARCH_MODELS_DIR with the e5-small files")
    def test_q1_cloud_and_local_question_vectors_rank_the_same(self):
        from common.chunk_embeddings import load_embeddings
        from common.golden_eval import load_golden

        local = load_embeddings(self.profile, os.path.join(os.environ["SEARCH_MODELS_DIR"], "e5-small"))
        questions = load_golden(GOLDEN)
        self.assertEqual(len(questions), 38)
        failures, worst = [], 0.0
        for question in questions:
            for kind, name in self.collections.items():
                by_cloud = self.client.query_points(name, query=models.Document(
                    text=self.profile.query_prefix + question.query.replace("\n", " "),
                    model=self.profile.cloud_model), limit=TOP).points
                by_local = self.client.query_points(name, query=local.embed_query(question.query), limit=TOP).points
                ids_cloud, ids_local = [p.id for p in by_cloud], [p.id for p in by_local]
                gaps = [abs(a.score - b.score) for a, b in zip(by_cloud, by_local)]
                worst = max([worst, *gaps])
                if ids_cloud != ids_local or any(gap > SCORE_TOLERANCE for gap in gaps):
                    failures.append(f"{question.id} {kind}: cloud {[(p.id[:8], round(p.score, 4)) for p in by_cloud]}"
                                    f"\n    local {[(p.id[:8], round(p.score, 4)) for p in by_local]}")
        print(f"\nQ1: {len(questions)} questions x 2 kinds, largest score gap {worst:.6f}, "
              f"{len(failures)} differ")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_q3_p95_search_time_is_under_the_limit(self):
        retriever = self.retrievers()["pdf"]
        retriever.search(QUESTION)  # first call opens the connection; not counted
        times = []
        for _ in range(LATENCY_RUNS):
            start = time.perf_counter()
            retriever.search(QUESTION)
            times.append(time.perf_counter() - start)
        times.sort()
        p50, p95 = times[len(times) // 2], times[int(0.95 * (len(times) - 1))]
        print(f"\nQ3: {LATENCY_RUNS} searches, p50 {p50:.3f} s, p95 {p95:.3f} s (from this machine)")
        self.assertLessEqual(p95, P95_LIMIT_S)

    def test_q4_the_web_apps_key_cannot_write(self):
        with self.assertRaises(UnexpectedResponse) as caught:
            self.client.create_payload_index(self.collections["pdf"], "item_id", models.PayloadSchemaType.KEYWORD,
                                             wait=True)
        self.assertIn(caught.exception.status_code, (401, 403))


if __name__ == "__main__":
    unittest.main()
