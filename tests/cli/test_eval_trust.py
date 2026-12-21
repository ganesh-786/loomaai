"""Unit tests for appai/cli/eval_trust.py, the six-checks commands.

What: checks the variants file refusals, the typo draft, a whole score run on a tiny golden set (ranking, no-answer
on test, robustness, summary and checksums), compare, exact search against a search and against other query vectors,
re-embedding, the ONNX-only query embedder against the repository's OnnxEmbeddings, and the exit codes.
Why: these commands produce the pass or fail of each model in the six-checks experiment; a wrong join of variants,
labels or rankings would give a confident wrong verdict.
How: python -m unittest tests.cli.test_eval_trust
Inputs: fakes written here. Side effects: temporary folders only. No Qdrant, model files or network.
"""

import contextlib
import csv
import hashlib
import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from appai.cli import eval_trust as et
from appai.common import trust_checks as tc
from appai.common.chunk_embeddings import OnnxEmbeddings
from appai.common.embedding_profiles import PROFILES
from tests.support import temp_dir

GOLDEN = [
    ("K01", "keyword", "en", "Heredity", "10S04"), ("K01", "keyword", "ne", "वंशानुक्रम", "10S04"),
    ("K02", "keyword", "en", "Genetics", "10S04"), ("K02", "keyword", "ne", "आनुवंशिकी", "10S04"),
    ("N01", "offtopic", "en", "Football", ""), ("N01", "offtopic", "ne", "फुटबल", ""),
    ("N02", "offtopic", "en", "Momo recipe", ""), ("N02", "offtopic", "ne", "मम बनाउने तरिका", ""),
]
VARIANTS = [(f"{group}-{kind}", group, lang, kind, f"{kind} of {group} {lang}", "ok")
            for group in ("K01", "K02") for lang in ("en", "ne") for kind in et.VARIANT_TYPES]


def write_golden(folder: str) -> str:
    path = os.path.join(folder, "golden.csv")
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "type", "lang", "query", "expect_ch", "expect_pages", "set", "note"])
        writer.writerows([*row, "", "test", ""] for row in GOLDEN)
    return path


def write_variants(folder: str, rows=VARIANTS, name: str = "variants.csv") -> tuple[str, str]:
    path = os.path.join(folder, name)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(et.VARIANT_COLUMNS)
        writer.writerows([*row, "tester", ""] for row in rows)
    with open(path, "rb") as file:
        return path, hashlib.sha256(file.read()).hexdigest()


def write_labels(folder: str) -> tuple[str, str]:
    rows = []
    for question_id, kind, lang, _, _ in GOLDEN:
        answer = "no_relevant_source" if kind == "offtopic" else "answerable"
        rows.append({"id": question_id, "lang": lang, "answer": answer})
        for item in ("good", "bad"):
            rows.append({"id": question_id, "lang": lang, "item_id": item,
                         "grade": 1 if item == "good" and answer == "answerable" else 0})
    path = os.path.join(folder, "labels.jsonl")
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with open(path, "rb") as file:
        return path, hashlib.sha256(file.read()).hexdigest()


def write_search(folder: str, name: str, rankings: dict, variants_sha: str) -> str:
    """A search folder: rankings is model -> key -> [(item, score)]."""
    path = os.path.join(folder, name)
    os.makedirs(path)
    with open(os.path.join(path, "rankings.jsonl"), "w", encoding="utf-8") as file:
        for model, ranked in rankings.items():
            for question, items in ranked.items():
                file.write(json.dumps({"model": model, "key": question, "items": items}) + "\n")
    with open(os.path.join(path, "run.json"), "w", encoding="utf-8") as file:
        json.dump({"code_commit": "test", "started": "now", "variants": {"sha256": variants_sha}}, file)
    return path


def rankings_for(good_score: float, offtopic_score: float, variant_good: bool = True) -> dict:
    """Every answerable question ranks "good" first; off-topic questions rank "bad" at offtopic_score."""
    ranked = {}
    for question_id, kind, lang, _, _ in GOLDEN:
        if kind == "offtopic":
            ranked[et.key(question_id, lang)] = [["bad", offtopic_score]]
        else:
            ranked[et.key(question_id, lang)] = [["good", good_score], ["bad", good_score - 0.1]]
    for variant_id, _, lang, _, _, _ in VARIANTS:
        first = ["good", good_score] if variant_good else ["bad", good_score]
        second = ["bad", good_score - 0.1] if variant_good else ["good", good_score - 0.1]
        ranked[et.key(variant_id, lang)] = [first, second]
    return ranked


def run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = et.main(argv)
    return code, out.getvalue(), err.getvalue()


class VariantsFileTest(unittest.TestCase):
    def setUp(self):
        from appai.common.golden_eval import load_golden

        self.folder = temp_dir(self)
        self.golden = load_golden(write_golden(self.folder))

    def test_ok_rows_are_used_and_drops_counted(self):
        rows = VARIANTS[:-1] + [(*VARIANTS[-1][:5], "drop")]
        path, sha = write_variants(self.folder, rows)
        variants, dropped, read_sha = et.load_variants(path, self.golden, sha)
        self.assertEqual((len(variants), dropped, read_sha), (len(VARIANTS) - 1, 1, sha))

    def test_unreviewed_rows_stop_the_run(self):
        for review in ("", "fix"):
            path, _ = write_variants(self.folder, [(*VARIANTS[0][:5], review)], f"v{review}.csv")
            with self.assertRaises(et.CheckFailed):
                et.load_variants(path, self.golden, None)

    def test_malformed_rows_are_refused(self):
        bad = {
            "unknown group": ("X-typo", "X99", "en", "typo", "x", "ok"),
            "off-topic group": ("N01-typo", "N01", "en", "typo", "Fotball", "ok"),
            "bad type": ("K01-slang", "K01", "en", "slang", "x", "ok"),
            "same as original": ("K01-typo", "K01", "en", "typo", "heredity", "ok"),
            "no query": ("K01-typo", "K01", "en", "typo", "", "ok"),
        }
        for number, (case, row) in enumerate(bad.items()):
            path, _ = write_variants(self.folder, [row], f"bad{number}.csv")
            with self.subTest(case), self.assertRaises(ValueError):
                et.load_variants(path, self.golden, None)
        path, _ = write_variants(self.folder, [VARIANTS[0], VARIANTS[0]], "twice.csv")
        with self.assertRaises(ValueError):
            et.load_variants(path, self.golden, None)

    def test_changed_file_is_refused(self):
        path, _ = write_variants(self.folder)
        with self.assertRaises(ValueError):
            et.load_variants(path, self.golden, "0" * 64)

    def test_variants_take_their_original_type_and_chapter(self):
        path, sha = write_variants(self.folder)
        variants, _, _ = et.load_variants(path, self.golden, sha)
        query = et.variant_queries(variants, self.golden)[0]
        self.assertEqual((query.type, query.expect_ch, query.id), ("keyword", "10S04", "K01-typo"))


class TyposCommandTest(unittest.TestCase):
    def test_one_row_per_answerable_question_and_no_overwrite(self):
        folder = temp_dir(self)
        golden = write_golden(folder)
        out = os.path.join(folder, "typos.csv")
        code, _, _ = run_main(["typos", golden, "--out", out])
        self.assertEqual(code, 0)
        with open(out, encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["review"] for row in rows}, {""})
        self.assertEqual(rows[0]["query"], tc.make_typo("Heredity", "en", "K01"))
        self.assertEqual(run_main(["typos", golden, "--out", out])[0], 2)


class ScoreCommandTest(unittest.TestCase):
    def setUp(self):
        self.folder = temp_dir(self)
        self.golden = write_golden(self.folder)
        self.variants, self.variants_sha = write_variants(self.folder)
        self.labels, self.labels_sha = write_labels(self.folder)

    def score(self, searches: list[str], extra: list[str] = ()) -> tuple[int, str, str]:
        return run_main(["score", self.golden, "--variants", self.variants, "--variants-sha256", self.variants_sha,
                         "--labels", self.labels, "--labels-sha256", self.labels_sha, "--searches", *searches,
                         "--out", os.path.join(self.folder, "out"), *extra])

    def test_whole_score_run(self):
        search = write_search(self.folder, "s1", {"e5-small": rankings_for(0.9, 0.5),
                                                  "harrier-270m-int8": rankings_for(0.9, 0.95, variant_good=False)},
                              self.variants_sha)
        c1 = os.path.join(self.folder, "c1.json")
        with open(c1, "w", encoding="utf-8") as file:
            json.dump([{"check": "C1", "model": "e5-small", "pass": True, "gate": "100%", "text": "4/4"}], file)
        code, out, err = self.score([search], ["--consistency", c1])
        self.assertEqual(code, 0, err)
        folder = out.strip()
        with open(os.path.join(folder, "metrics.json"), encoding="utf-8") as file:
            metrics = json.load(file)
        e5_en = metrics["ranking"]["e5-small|en"]
        self.assertEqual(e5_en["n"], 2)
        self.assertAlmostEqual(e5_en["ndcg@10"]["mean"], 1.0)
        self.assertAlmostEqual(e5_en["mrr@10"]["mean"], 1.0)
        self.assertAlmostEqual(e5_en["precision@5"]["mean"], 0.2)  # one relevant item of 5 slots
        self.assertEqual(metrics["ranking"]["harrier-270m-int8|en"]["ndcg_vs_reference"]["verdict"],
                         "no difference shown")
        # e5-small: relevant 0.9, off-topic 0.5 -> a clean cutoff; harrier: off-topic 0.95 beats every answer.
        self.assertTrue(metrics["no_answer"]["e5-small|en"]["pass"])
        self.assertFalse(metrics["no_answer"]["harrier-270m-int8|en"]["pass"])
        split = metrics["no_answer"]["split"]
        self.assertEqual((len(split["dev"]), len(split["test"])), (2, 2))
        self.assertTrue(metrics["robustness"]["e5-small|en"]["pass"])
        harrier = metrics["robustness"]["harrier-270m-int8|en"]
        self.assertFalse(harrier["pass"])
        self.assertGreater(harrier["typo"]["mean_drop"], 0.3)
        self.assertAlmostEqual(harrier[et.OTHER_LANGUAGE]["mean_drop"], 0.0)
        with open(os.path.join(folder, "summary.md"), encoding="utf-8") as file:
            summary = file.read()
        self.assertIn(et.LABELS_NOTE, summary)
        self.assertIn("| C1 |", summary)
        self.assertTrue(os.path.isfile(os.path.join(folder, "checksums.sha256")))

    def test_missing_rankings_are_refused(self):
        partial = {"e5-small": {k: v for k, v in rankings_for(0.9, 0.5).items() if not k.startswith("K02-")}}
        search = write_search(self.folder, "s2", partial, self.variants_sha)
        self.assertEqual(self.score([search])[0], 2)

    def test_search_of_other_variants_is_refused(self):
        search = write_search(self.folder, "s3", {"e5-small": rankings_for(0.9, 0.5)}, "0" * 64)
        self.assertEqual(self.score([search])[0], 2)


class CompareCommandTest(unittest.TestCase):
    def test_identical_and_different_searches(self):
        folder = temp_dir(self)
        a = write_search(folder, "a", {"e5-small": rankings_for(0.9, 0.5)}, "x")
        b = write_search(folder, "b", {"e5-small": rankings_for(0.9, 0.5)}, "x")
        c = write_search(folder, "c", {"e5-small": rankings_for(0.9, 0.5, variant_good=False)}, "x")
        out_same, out_diff = os.path.join(folder, "same.json"), os.path.join(folder, "diff.json")
        self.assertEqual(run_main(["compare", a, b, "--check", "C1", "--out", out_same])[0], 0)
        self.assertEqual(run_main(["compare", a, c, "--check", "C2", "--out", out_diff])[0], 0)
        with open(out_same, encoding="utf-8") as file:
            self.assertTrue(json.load(file)[0]["pass"])
        with open(out_diff, encoding="utf-8") as file:
            entry = json.load(file)[0]
        self.assertFalse(entry["pass"])
        self.assertEqual(entry["result"]["n"] - entry["result"]["identical"], len(VARIANTS))


class ExactCommandTest(unittest.TestCase):
    VECTORS = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    ITEMS = ["good", "bad", "good"]

    def write_queries(self, folder: str, name: str, vectors: dict) -> str:
        path = os.path.join(folder, name)
        np.savez(path, keys=np.array(list(vectors)), vectors=np.array(list(vectors.values()), dtype=np.float32))
        return path

    def test_against_a_search_and_against_other_queries(self):
        folder = temp_dir(self)
        queries = self.write_queries(folder, "q.npz", {"K01|en": [1, 0], "N01|en": [0, 1]})
        search = write_search(folder, "s", {"e5-small": {"K01|en": [["good", 1.0], ["bad", 0.0]],
                                                         "N01|en": [["bad", 1.0], ["good", 0.8]]}}, "x")
        with mock.patch.object(et, "load_stored", return_value=(self.VECTORS, self.ITEMS)):
            out = os.path.join(folder, "c3.json")
            code, _, err = run_main(["exact", "--model", "e5-small", "--queries", queries, "--vectors", "v",
                                     "--against-search", search, "--check", "C3", "--out", out])
            self.assertEqual(code, 0, err)
            with open(out, encoding="utf-8") as file:
                self.assertEqual(json.load(file)[0]["result"]["identical"], 2)
            other = self.write_queries(folder, "arm.npz", {"K01|en": [1, 0], "N01|en": [0.6, 0.8]})
            out = os.path.join(folder, "c4.json")
            self.assertEqual(run_main(["exact", "--model", "e5-small", "--queries", queries, "--vectors", "v",
                                       "--against-queries", other, "--check", "C4", "--out", out])[0], 0)
        with open(out, encoding="utf-8") as file:
            entry = json.load(file)[0]
        self.assertFalse(entry["pass"])  # cosine 0.8 < 0.999, and N01's ranking changes
        self.assertAlmostEqual(entry["vectors"]["min_cos"], 0.8, places=6)


class ReembedCommandTest(unittest.TestCase):
    def test_reports_agreement_with_no_gate(self):
        folder = temp_dir(self)
        stored = np.eye(3, dtype=np.float32)
        chunks = [{"text": f"chunk {i}"} for i in range(3)]
        fake_model = SimpleNamespace(embed_documents=lambda texts: [stored[int(t.split()[1])] for t in texts])
        out = os.path.join(folder, "c5.json")
        with mock.patch("appai.common.chunk_embeddings.read_vectors", return_value=(chunks, stored)), \
                mock.patch("appai.common.chunk_embeddings.load_embeddings", return_value=fake_model):
            code, _, err = run_main(["reembed", "--model", "e5-small", "--models-dir", "m", "--vectors", "v",
                                     "--n", "2", "--out", out])
        self.assertEqual(code, 0, err)
        with open(out, encoding="utf-8") as file:
            entry = json.load(file)[0]
        self.assertEqual((entry["result"]["bit_identical"], entry["pass"]), (2, None))

    def test_more_chunks_than_stored_is_refused(self):
        with mock.patch("appai.common.chunk_embeddings.read_vectors", return_value=([{"text": "a"}], np.eye(1))):
            self.assertEqual(run_main(["reembed", "--model", "e5-small", "--models-dir", "m", "--vectors", "v",
                                       "--n", "5", "--out", os.path.join(temp_dir(self), "x.json")])[0], 2)


class FakeTokenizer:
    def no_truncation(self):
        pass

    def no_padding(self):
        pass

    def encode(self, text):
        return SimpleNamespace(ids=[ord(char) % 97 + 1 for char in text])


class FakeSession:
    """Outputs depend on the ids, so a wrong prefix or pooling changes the vector."""

    def __init__(self, media: bool):
        names = [("input_ids", [1, None]), ("attention_mask", [1, None])] + ([("image_features", [0, 4])] if media else [])
        self.inputs = [SimpleNamespace(name=name, shape=shape) for name, shape in names]

    def get_inputs(self):
        return self.inputs

    def run(self, outputs, feed):
        ids = feed["input_ids"][0].astype(np.float32)
        hidden = np.stack([np.sin(ids * (dim + 1)) + dim for dim in range(4)], axis=1)[None]
        if outputs == ["sentence_embedding"]:
            return [hidden.sum(axis=1)]
        return [hidden]


class QueryEmbedderTest(unittest.TestCase):
    def test_same_vectors_as_the_repository_embedder(self):
        for name in ("e5-small", "bge-m3", "harrier-270m-int8", "embeddinggemma-2-int8"):
            profile = PROFILES[name]
            session = FakeSession(media=name.startswith("embeddinggemma"))
            with self.subTest(name), mock.patch.object(et, "verify_model"), \
                    mock.patch("onnxruntime.InferenceSession", return_value=session), \
                    mock.patch("tokenizers.Tokenizer", from_file=lambda path: FakeTokenizer()):
                ours = et.QueryEmbedder(profile, "dir").embed_query("What is a gene?\nPlease")
                repo = OnnxEmbeddings(session, FakeTokenizer(), profile).embed_query("What is a gene?\nPlease")
                self.assertEqual(ours, repo)

    def test_torch_models_are_refused(self):
        with self.assertRaises(ValueError):
            et.QueryEmbedder(PROFILES["mpnet"], "dir")

    def test_output_must_be_npz(self):
        folder = temp_dir(self)
        code, _, _ = run_main(["embed-queries", write_golden(folder), "--model", "e5-small", "--models-dir", "m",
                               "--out", os.path.join(folder, "q.bin")])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
