"""Unit tests for appai/common/retrieval.py: ready_profiles() and stored_items().

What: checks which models the Search page may offer. By default these are the measured ones only (with a min_score).
With include_candidates=True, the models under test (no min_score) are offered too. Every model offered must have all
its pinned files and a collection of at least one requested kind.
It also checks stored_items(), which counts the videos or PDFs in a collection for the Search page's coverage line.
Why: the Search page offers candidate models for manual checks behind SEARCH_SHOW_CANDIDATES
(docs/search-ui.md). A default deploy must still offer only the measured models. The coverage line must count items,
not chunks.
How: python -m unittest tests.common.test_retrieval
Inputs: empty model files in a temporary folder (ready_profiles only checks that they exist), a fake Qdrant client,
and Qdrant's in-process mode (QdrantClient(":memory:"), part of qdrant-client) holding a few 2-dimension points.
Side effects: temporary folders only. No Qdrant server, no network, no model loading.
"""

import os
import unittest
from types import SimpleNamespace

from qdrant_client import QdrantClient, models

from appai.common.chunk_index import collection_name
from appai.common.embedding_profiles import PROFILES
from appai.common.retrieval import ready_profiles, stored_items
from tests.support import temp_dir

MEASURED = [name for name, profile in PROFILES.items() if profile.min_score is not None]
CANDIDATES = [name for name, profile in PROFILES.items() if profile.min_score is None]


class FakeQdrant:
    """Answers get_collections() with the given names, as qdrant-client does."""

    def __init__(self, names):
        self.names = list(names)

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in self.names])


def write_models(test, names, skip_file: tuple[str, str] | None = None) -> str:
    """Creates <tmp>/<model>/<pinned file> for each model, except skip_file = (model, file). Returns the folder."""
    models_dir = temp_dir(test)
    for name in names:
        for file_name in PROFILES[name].files:
            if skip_file == (name, file_name):
                continue
            path = os.path.join(models_dir, name, file_name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").close()
    return models_dir


def collections(names, kinds=("pdf",)) -> list[str]:
    return [collection_name(kind, PROFILES[name]) for name in names for kind in kinds]


class ReadyProfilesTest(unittest.TestCase):
    def test_the_profiles_include_measured_and_candidate_models(self):
        # The other tests mean nothing if one of the two groups is empty.
        self.assertTrue(MEASURED)
        self.assertTrue(CANDIDATES)

    def test_candidates_are_hidden_by_default(self):
        everything = list(PROFILES)
        ready = ready_profiles(FakeQdrant(collections(everything)), write_models(self, everything), ("video", "pdf"))
        self.assertEqual([profile.name for profile in ready], MEASURED)

    def test_candidates_are_offered_when_asked_in_profiles_order(self):
        everything = list(PROFILES)
        ready = ready_profiles(FakeQdrant(collections(everything)), write_models(self, everything), ("video", "pdf"),
                               include_candidates=True)
        self.assertEqual([profile.name for profile in ready], everything)

    def test_a_candidate_missing_one_pinned_file_is_not_offered(self):
        everything = list(PROFILES)
        missing = CANDIDATES[0]
        last_file = list(PROFILES[missing].files)[-1]
        ready = ready_profiles(FakeQdrant(collections(everything)),
                               write_models(self, everything, skip_file=(missing, last_file)), ("pdf",),
                               include_candidates=True)
        self.assertNotIn(missing, [profile.name for profile in ready])
        self.assertEqual(len(ready), len(everything) - 1)

    def test_a_candidate_without_a_collection_of_the_requested_kinds_is_not_offered(self):
        everything = list(PROFILES)
        stored = collections(MEASURED, ("video", "pdf")) + collections(CANDIDATES[1:], ("pdf",))
        ready = ready_profiles(FakeQdrant(stored), write_models(self, everything), ("video", "pdf"),
                               include_candidates=True)
        self.assertNotIn(CANDIDATES[0], [profile.name for profile in ready])

    def test_a_candidate_with_pdfs_only_is_offered_for_a_video_and_pdf_search(self):
        # The candidates were indexed on PDFs only (scope decision 2026-12-02); one stored kind is enough.
        ready = ready_profiles(FakeQdrant(collections(CANDIDATES, ("pdf",))), write_models(self, CANDIDATES),
                               ("video", "pdf"), include_candidates=True)
        self.assertEqual([profile.name for profile in ready], CANDIDATES)

    def test_nothing_is_ready_on_an_empty_qdrant(self):
        self.assertEqual(ready_profiles(FakeQdrant([]), write_models(self, list(PROFILES)), ("pdf",),
                                        include_candidates=True), [])

    def test_nothing_is_ready_without_model_files(self):
        self.assertEqual(ready_profiles(FakeQdrant(collections(list(PROFILES))), temp_dir(self), ("pdf",),
                                        include_candidates=True), [])


class AllowedProfilesTest(unittest.TestCase):
    """ready_profiles(allowed=...): a deploy can offer some models only (the EmbeddingGemma 2 demo, feat/p5-20)."""

    def test_only_the_allowed_models_are_offered_even_when_others_are_ready(self):
        everything = list(PROFILES)
        ready = ready_profiles(FakeQdrant(collections(everything)), write_models(self, everything), ("pdf",),
                               include_candidates=True, allowed=["embeddinggemma-2-int8"])
        self.assertEqual([profile.name for profile in ready], ["embeddinggemma-2-int8"])

    def test_allowed_models_keep_profiles_order(self):
        everything = list(PROFILES)
        ready = ready_profiles(FakeQdrant(collections(everything)), write_models(self, everything), ("pdf",),
                               include_candidates=True, allowed=["embeddinggemma-2-int8", "e5-small"])
        self.assertEqual([profile.name for profile in ready], ["e5-small", "embeddinggemma-2-int8"])

    def test_an_allowed_model_that_is_not_ready_is_not_offered(self):
        everything = list(PROFILES)
        stored = collections([name for name in everything if name != "embeddinggemma-2-int8"])
        self.assertEqual(ready_profiles(FakeQdrant(stored), write_models(self, everything), ("pdf",),
                                        include_candidates=True, allowed=["embeddinggemma-2-int8"]), [])

    def test_no_allowlist_offers_what_it_did_before(self):
        everything = list(PROFILES)
        client, models_dir = FakeQdrant(collections(everything)), write_models(self, everything)
        self.assertEqual(ready_profiles(client, models_dir, ("pdf",), include_candidates=True, allowed=None),
                         ready_profiles(client, models_dir, ("pdf",), include_candidates=True))

    def test_an_unknown_name_is_refused_not_ignored(self):
        # A typo such as "embeddinggemma-2" must not leave the page with no model and no reason.
        with self.assertRaises(ValueError) as caught:
            ready_profiles(FakeQdrant([]), temp_dir(self), ("pdf",), allowed=["embeddinggemma-2"])
        self.assertIn("embeddinggemma-2", str(caught.exception))

    def test_an_empty_allowlist_is_refused(self):
        with self.assertRaises(ValueError):
            ready_profiles(FakeQdrant([]), temp_dir(self), ("pdf",), allowed=[])


def local_qdrant(test, points: dict[int, dict], name: str = "chunks") -> QdrantClient:
    """An in-process Qdrant with one collection holding the given payloads (vectors don't matter here)."""
    client = QdrantClient(":memory:")
    test.addCleanup(client.close)
    client.create_collection(name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    if points:  # qdrant-client 1.20 rejects an empty upsert ("Empty update request"); 1.12.1 accepted it
        client.upsert(name, [models.PointStruct(id=point_id, vector=[1.0, 0.0], payload=payload)
                             for point_id, payload in points.items()])
    return client


class StoredItemsTest(unittest.TestCase):
    PROFILE = PROFILES["e5-small"]

    def test_counts_items_not_chunks(self):
        name = collection_name("pdf", self.PROFILE)
        points = {1: {"item_id": "a", "chunk_no": 1}, 2: {"item_id": "a", "chunk_no": 2},
                  3: {"item_id": "a", "chunk_no": 3}, 4: {"item_id": "b", "chunk_no": 1}}
        self.assertEqual(stored_items(local_qdrant(self, points, name), "pdf", self.PROFILE), 2)

    def test_an_empty_collection_has_no_items(self):
        name = collection_name("video", self.PROFILE)
        self.assertEqual(stored_items(local_qdrant(self, {}, name), "video", self.PROFILE), 0)

    def test_a_missing_collection_gives_none(self):
        client = local_qdrant(self, {}, "something-else")
        self.assertIsNone(stored_items(client, "video", self.PROFILE))


if __name__ == "__main__":
    unittest.main()
