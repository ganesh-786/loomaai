"""Unit tests for the cloud mode of appai/common/retrieval.py: the question is embedded by Qdrant Cloud Inference.

What: checks that, with inference="cloud", the question is sent to Qdrant as a Document with the model's id and the
same text the local model would embed ("query: " + the question, newlines as spaces); that no local model file is
read or needed; that questions over MAX_CLOUD_QUESTION_CHARS are refused before any request; that only models with a
cloud model id are offered; and that a bad SEARCH_INFERENCE value fails fast.
Why: the public demo (feat/p5-17-public-search-demo) runs without the 470 MB model. Its passages keep the vectors
built locally, so the question must be embedded exactly as locally; tests/integration/test_cloud_search.py (Q1)
then proves the cloud vectors match. A wrong prefix raises no error, it only makes search worse.
How: python -m unittest tests.common.test_retrieval_cloud
Inputs: a fake Qdrant client that records the query it gets. No model files, no Qdrant server, no network.
Side effects: none.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from qdrant_client import models

from appai.common import retrieval
from appai.common.chunk_index import collection_name
from appai.common.embedding_profiles import PROFILES
from appai.common.retrieval import (CLOUD, LOCAL, MAX_CLOUD_QUESTION_CHARS, CloudQueryEncoder, RetrievalError,
                                    build_retrievers, inference_mode, ready_profiles)

E5 = PROFILES["e5-small"]
CLOUD_MODELS = [name for name, profile in PROFILES.items() if profile.cloud_model]


class RecordingQdrant:
    """Stores the collections it is told it has and records each query_points_groups call."""

    def __init__(self, names=()):
        self.names, self.queries = set(names), []

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in self.names])

    def collection_exists(self, name):
        return name in self.names

    def query_points_groups(self, collection, query, **kwargs):
        self.queries.append((collection, query, kwargs))
        hit = SimpleNamespace(score=0.9, payload={"text": "Heredity is ...", "title": "Heredity"})
        return SimpleNamespace(groups=[SimpleNamespace(id="item-1", hits=[hit])])


class InferenceModeTest(unittest.TestCase):
    def test_unset_or_empty_means_local(self):
        self.assertEqual(inference_mode(None), LOCAL)
        self.assertEqual(inference_mode(""), LOCAL)

    def test_values_are_trimmed_and_case_insensitive(self):
        self.assertEqual(inference_mode(" Cloud "), CLOUD)
        self.assertEqual(inference_mode("LOCAL"), LOCAL)

    def test_an_unknown_value_fails_fast_and_names_the_choices(self):
        with self.assertRaises(ValueError) as caught:
            inference_mode("gpu")
        self.assertIn("local", str(caught.exception))
        self.assertIn("cloud", str(caught.exception))


class CloudModelTest(unittest.TestCase):
    def test_only_e5_small_has_a_cloud_model(self):
        # Scope of the demo (the user, 2026-12-07): e5-small, PDFs and videos. Qdrant Cloud lists the model as free.
        self.assertEqual(CLOUD_MODELS, ["e5-small"])
        self.assertEqual(E5.cloud_model, "intfloat/multilingual-e5-small")


class CloudQueryEncoderTest(unittest.TestCase):
    def test_the_question_becomes_a_document_with_the_query_prefix_and_model(self):
        query = CloudQueryEncoder(E5).encode("What is heredity?")
        self.assertIsInstance(query, models.Document)
        self.assertEqual(query.text, "query: What is heredity?")
        self.assertEqual(query.model, "intfloat/multilingual-e5-small")

    def test_newlines_become_spaces_as_in_the_local_model(self):
        # OnnxEmbeddings embeds prefix + text.replace("\n", " ") (chunk_embeddings.py); the cloud must get the same.
        self.assertEqual(CloudQueryEncoder(E5).encode("genes\nand traits").text, "query: genes and traits")

    def test_a_question_at_the_limit_is_accepted(self):
        self.assertEqual(len(CloudQueryEncoder(E5).encode("a" * MAX_CLOUD_QUESTION_CHARS).text),
                         len("query: ") + MAX_CLOUD_QUESTION_CHARS)

    def test_a_question_over_the_limit_is_refused_before_any_request(self):
        with self.assertRaises(RetrievalError) as caught:
            CloudQueryEncoder(E5).encode("a" * (MAX_CLOUD_QUESTION_CHARS + 1))
        self.assertIn(str(MAX_CLOUD_QUESTION_CHARS), str(caught.exception))

    def test_a_model_without_a_cloud_model_is_refused(self):
        with self.assertRaises(ValueError):
            CloudQueryEncoder(PROFILES["mpnet"])


class CloudRetrieverTest(unittest.TestCase):
    def test_build_reads_no_model_file(self):
        client = RecordingQdrant()
        with mock.patch.object(retrieval, "load_embeddings", side_effect=AssertionError("loaded a local model")), \
                mock.patch.object(retrieval, "TokenCounter", side_effect=AssertionError("read a tokenizer")):
            retrievers = build_retrievers(client, ("pdf", "video"), E5, None, inference=CLOUD)
        self.assertEqual(set(retrievers), {"pdf", "video"})

    def test_search_sends_the_document_to_the_models_collection(self):
        client = RecordingQdrant([collection_name("pdf", E5)])
        retriever = build_retrievers(client, ("pdf",), E5, None, inference=CLOUD, chunks_per_item=1)["pdf"]
        results = retriever.search("  What is heredity?  ", min_score=0.84, items=3)
        collection, query, kwargs = client.queries[0]
        self.assertEqual(collection, "chunks-pdf-e5-small-614241f6")
        self.assertEqual(query.text, "query: What is heredity?")  # stripped, as locally
        self.assertEqual((kwargs["group_by"], kwargs["limit"], kwargs["group_size"], kwargs["score_threshold"]),
                         ("item_id", 3, 1, 0.84))
        self.assertEqual([(item.item_id, item.title) for item in results], [("item-1", "Heredity")])

    def test_an_empty_question_is_refused_without_a_request(self):
        client = RecordingQdrant([collection_name("pdf", E5)])
        retriever = build_retrievers(client, ("pdf",), E5, None, inference=CLOUD)["pdf"]
        with self.assertRaises(RetrievalError):
            retriever.search("   ")
        self.assertEqual(client.queries, [])

    def test_a_missing_collection_is_reported_as_not_indexed(self):
        retriever = build_retrievers(RecordingQdrant(), ("video",), E5, None, inference=CLOUD)["video"]
        with self.assertRaises(retrieval.NotIndexedError):
            retriever.search("What is heredity?")

    def test_an_unknown_inference_value_is_refused(self):
        with self.assertRaises(ValueError):
            build_retrievers(RecordingQdrant(), ("pdf",), E5, None, inference="gpu")


class CloudReadyProfilesTest(unittest.TestCase):
    def test_e5_small_is_ready_with_its_collections_and_no_model_files(self):
        client = RecordingQdrant([collection_name("pdf", E5), collection_name("video", E5)])
        ready = ready_profiles(client, None, ("pdf", "video"), inference=CLOUD)
        self.assertEqual([profile.name for profile in ready], ["e5-small"])

    def test_models_without_a_cloud_model_are_never_offered_even_as_candidates(self):
        names = [collection_name(kind, profile) for profile in PROFILES.values() for kind in ("pdf", "video")]
        ready = ready_profiles(RecordingQdrant(names), None, ("pdf", "video"), include_candidates=True,
                               inference=CLOUD)
        self.assertEqual([profile.name for profile in ready], ["e5-small"])

    def test_nothing_is_ready_when_the_collections_are_missing(self):
        self.assertEqual(ready_profiles(RecordingQdrant(), None, ("pdf", "video"), inference=CLOUD), [])


if __name__ == "__main__":
    unittest.main()
