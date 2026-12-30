"""Integration test: the real EmbeddingGemma 2 and Horizon models on a few whole items of the shared chunk set. Offline.

What: every text variant is embedded by both models from one chunk set; checks sizes, repeatability, that only the
header changes the vectors, and that the "text" vectors are those of the text alone.
Why: experiment docs/experiments/2026-12-28-embedding-metadata.md, checks 1-4, before the runs of over an hour.
How: INTEGRATION=1 SHARED_CHUNKS=<run folder of appai.cli.chunk> MODELS_DIR=<folder of model folders> \
         python -m unittest tests.integration.test_embed_shared
Side effects: writes only to a temporary folder. No database, no network.
"""

import contextlib
import hashlib
import io
import json
import os
import unittest
from collections import defaultdict

import numpy as np

from appai.cli.embed_chunks import main
from appai.common.chunk_embeddings import load_embeddings, read_vectors
from appai.common.chunk_index import load_run
from appai.common.chunking import TokenCounter
from appai.common.embedding_inputs import TEXT, VARIANTS
from appai.common.embedding_profiles import PROFILES
from tests.support import temp_dir

SHARED, MODELS = os.environ.get("SHARED_CHUNKS"), os.environ.get("MODELS_DIR")
ENABLED = os.environ.get("INTEGRATION") == "1" and SHARED and MODELS
CUT_FOR, OTHER = "embeddinggemma-2-int8", "horizon-mml-small-int8"


def small_sample(chunks: list[dict]) -> list[dict]:
    """The shortest whole item of each kind and language, plus the shortest one with a table header."""
    items = defaultdict(list)
    for chunk in chunks:
        items[chunk["item_id"], chunk["lang"]].append(chunk)
    picked = {}
    for key, group in sorted(items.items(), key=lambda pair: (len(pair[1]), pair[0])):
        picked.setdefault((group[0]["ft"], group[0]["lang"]), key)
        if any(chunk["table_header"] for chunk in group):
            picked.setdefault("table", key)
    return [chunk for key in dict.fromkeys(picked.values()) for chunk in items[key]]


@unittest.skipUnless(ENABLED, "set INTEGRATION=1, SHARED_CHUNKS and MODELS_DIR")
class SharedEmbeddingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SHARED, "chunks.jsonl"), encoding="utf-8") as handle:
            cls.sample = small_sample([json.loads(line) for line in handle])
        with open(os.path.join(SHARED, "report.json"), encoding="utf-8") as handle:
            cls.report = json.load(handle)

    def setUp(self):
        self.dir = temp_dir(self)
        self.chunks = os.path.join(self.dir, "chunks")
        os.makedirs(self.chunks)
        data = "\n".join(json.dumps(chunk, ensure_ascii=False, sort_keys=True) for chunk in self.sample)
        with open(os.path.join(self.chunks, "chunks.jsonl"), "w", encoding="utf-8") as handle:
            handle.write(data + "\n")
        counter = TokenCounter(os.path.join(MODELS, OTHER, "tokenizer.json"), PROFILES[OTHER].max_tokens)
        fit = {**self.report["also_fits"][OTHER], "largest": max(counter.full(c["text"]) for c in self.sample)}
        with open(os.path.join(self.chunks, "report.json"), "w", encoding="utf-8") as handle:
            json.dump({**self.report, "content_sha256": hashlib.sha256(data.encode()).hexdigest(),
                       "also_fits": {OTHER: fit}}, handle)

    def embed(self, name, variant, run_id):
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["--chunks", self.chunks, "--profile", name, "--model-dir", os.path.join(MODELS, name),
                         "--text-variant", variant, "--write", "--out", self.dir, "--run-id", run_id])
        self.assertEqual(code, 0)
        folder = os.path.join(self.dir, run_id)
        return folder, *read_vectors(folder)

    def check(self, name):
        self.assertTrue(any(chunk["table_header"] for chunk in self.sample))
        self.assertEqual({chunk["lang"] for chunk in self.sample}, {"en", "np"})
        vectors, collections = {}, set()
        for variant in VARIANTS:
            folder, chunks, vectors[variant] = self.embed(name, variant, variant)
            self.assertEqual(chunks, self.sample)  # the header is never written into the chunks
            self.assertEqual(vectors[variant].shape, (len(self.sample), PROFILES[name].dims))
            collections.add(load_run(folder).collection)
        self.assertEqual(len(collections), len(VARIANTS))
        _, _, again = self.embed(name, "full", "again")
        np.testing.assert_array_equal(again, vectors["full"])
        model = load_embeddings(PROFILES[name], os.path.join(MODELS, name))
        plain = np.array(model.embed_documents([self.sample[0]["text"]]), dtype=np.float32)
        np.testing.assert_array_equal(plain[0], vectors[TEXT][0])
        same = np.einsum("ij,ij->i", vectors[TEXT], vectors["full"])
        self.assertLess(same.max(), 0.9999)  # every chunk has a title, so every vector moves

    def test_the_model_the_set_was_cut_for(self):
        self.check(CUT_FOR)

    def test_the_other_model_of_the_shared_set(self):
        self.check(OTHER)


if __name__ == "__main__":
    unittest.main()
