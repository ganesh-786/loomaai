"""Unit tests for appai/cli/eval_golden.py: the labelled metrics, Baseline 0, timing and checksums it adds.

What: checks percentiles, the timing wrapper, rankings, labelled rows and the summary section (verdicts from the
interval), the HitRate/Precision/Recall/F1 at 5 and 10 table, checksums, argument refusals, and one whole run with
fake Qdrant, models and MongoDB.
Why: the scores in summary.md decide which model is chosen; a wrong table or a silently skipped check would mislead.
How: python -m unittest tests.cli.test_eval_golden
Inputs: fakes written here.
Side effects: temporary folders only. No Qdrant, MongoDB, model files or network.
"""

import contextlib
import dataclasses
import hashlib
import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from appai.cli import eval_golden as eg
from appai.common.chunk_index import collection_name
from appai.common.embedding_profiles import PROFILES
from appai.common.golden_eval import ALL, Hit, Query
from appai.common.retrieval import ChunkResult, ItemResult
from tests.support import temp_dir

E5 = PROFILES["e5-small"]
QUERIES = [Query("K01", "keyword", "en", "Heredity", "10S04"), Query("N01", "offtopic", "en", "Rice?", "")]
LABELS = [{"id": "K01", "lang": "en", "answer": "answerable"},
          {"id": "K01", "lang": "en", "item_id": "chapter", "grade": 2},
          {"id": "K01", "lang": "en", "item_id": "video", "grade": 1},
          {"id": "N01", "lang": "en", "answer": "no_relevant_source"}]


def item(item_id: str, score: float, ch_id: list[str], lang: str = "en") -> ItemResult:
    return ItemResult(item_id, item_id.title(), score, [ChunkResult(score, "text", {"ch_id": ch_id, "lang": lang})])


class FakeRetriever:
    def __init__(self, items):
        self.items, self.calls = items, []

    def search(self, question, filters=None, min_score=None, items=None):
        self.calls.append((question, min_score, items))
        return [result for result in self.items if result.score >= min_score][:items]


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def find(self, query, projection):
        return SimpleNamespace(sort=lambda key, direction: iter(sorted(self.docs, key=lambda doc: doc["dn"])))

    def estimated_document_count(self):
        return len(self.docs)


class FakeMongo:
    def __init__(self, uri, **options):
        self.closed = False

    def __getitem__(self, name):
        return {"activities": FakeCollection([{"_id": "act1", "dn": "Heredity video", "ft": "video"}])}

    def close(self):
        self.closed = True


def write_files(folder: str) -> tuple[str, str]:
    golden = os.path.join(folder, "golden.csv")
    with open(golden, "w", encoding="utf-8") as file:
        file.write("id,type,lang,query,expect_ch\nK01,keyword,en,Heredity,10S04\nN01,offtopic,en,Rice?,\n")
    labels = os.path.join(folder, "labels.jsonl")
    with open(labels, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in LABELS)
    return golden, labels


class PureFunctionsTest(unittest.TestCase):
    def test_percentile_nearest_rank(self):
        values = list(range(1, 21))
        self.assertEqual(eg.percentile(values, 0.5), 10)
        self.assertEqual(eg.percentile(values, 0.95), 19)
        self.assertEqual(eg.percentile([7.0], 0.95), 7.0)

    def test_timed_retriever_passes_arguments_and_records_each_search(self):
        inner, times = FakeRetriever([item("a", 0.9, [])]), []
        timed = eg.TimedRetriever(inner, times)
        self.assertEqual(len(timed.search("q", min_score=-1.0, items=3)), 1)
        self.assertEqual(inner.calls, [("q", -1.0, 3)])
        self.assertEqual(len(times), 1)
        self.assertGreaterEqual(times[0], 0)

    def test_timed_retriever_records_the_language_of_each_items_best_chunk(self):
        langs = {}
        inner = FakeRetriever([item("a", 0.9, [], "np"), item("b", 0.8, [], "en"),
                               ItemResult("c", "C", 0.7, [ChunkResult(0.7, "t", {})])])
        eg.TimedRetriever(inner, [], langs).search("q", min_score=-1.0, items=3)
        self.assertEqual(langs, {("q", "a"): "np", ("q", "b"): "en", ("q", "c"): ""})

    def test_question_language_maps_to_loomas_chunk_language(self):
        # Golden sets write Nepali as "ne" (ISO 639-1); Looma's content and chunks use "np".
        self.assertEqual((eg.chunk_lang("ne"), eg.chunk_lang("en"), eg.chunk_lang("np")), ("np", "en", "np"))

    def test_language_section_counts_results_in_the_questions_language(self):
        en_q, ne_q = Query("K01", "keyword", "en", "Heredity", "10S04"), Query("K01", "keyword", "ne", "वंश", "10S04")
        hits = [Hit("m", ALL, en_q, 1, 0.9, "a", "A", (), "yes"), Hit("m", ALL, en_q, 2, 0.8, "b", "B", (), "no"),
                Hit("m", ALL, en_q, 3, 0.7, "c", "C", (), "no"), Hit("m", ALL, ne_q, 1, 0.9, "a", "A", (), "yes"),
                Hit("m", ALL, ne_q, 2, 0.8, "d", "D", (), "no"), Hit("m", "pdf", ne_q, 1, 0.9, "z", "Z", (), "no")]
        langs = {"m": {("Heredity", "a"): "en", ("Heredity", "b"): "en", ("Heredity", "c"): "np",
                       ("वंश", "a"): "en", ("वंश", "d"): "", ("वंश", "z"): "np"}}
        table = [line for line in eg.language_section(hits, [en_q, ne_q], ["m"], ["en", "ne"], langs)
                 if line.startswith("| m |")]
        # en: 2 of 3 results in English, first result English; ne: 0 of 1 known in Nepali ("d" unknown), first English
        self.assertEqual(table, ["| m | en | 1 | 3 | 2/3 (67%) | 1/1 (100%) | 0 |",
                                 "| m | ne | 1 | 2 | 0/1 (0%) | 0/1 (0%) | 1 |"])

    def test_model_rankings_use_the_merged_kind_in_rank_order(self):
        hits = [Hit("m", ALL, QUERIES[0], 2, 0.5, "b", "B", (), ""), Hit("m", ALL, QUERIES[0], 1, 0.9, "a", "A", (), ""),
                Hit("m", "pdf", QUERIES[0], 1, 0.9, "x", "X", (), ""), Hit("other", ALL, QUERIES[0], 1, 1.0, "y", "", (), "")]
        self.assertEqual(eg.model_rankings(hits, "m"), {("K01", "en"): ["a", "b"]})

    def test_checksums_match_the_files(self):
        folder = temp_dir(self)
        with open(os.path.join(folder, "a.txt"), "w") as file:
            file.write("hello")
        eg.write_checksums(folder)
        with open(os.path.join(folder, eg.CHECKSUMS)) as file:
            self.assertEqual(file.read(), f"{hashlib.sha256(b'hello').hexdigest()}  a.txt\n")
        eg.write_checksums(folder)  # a second run does not list the checksum file itself
        with open(os.path.join(folder, eg.CHECKSUMS)) as file:
            self.assertEqual(len(file.readlines()), 1)


class LabelledTablesTest(unittest.TestCase):
    def labels(self):
        from appai.common.golden_labels import load_labels
        golden, path = write_files(temp_dir(self))
        return load_labels(path, QUERIES)

    def test_rows_have_metrics_only_for_answerable_questions(self):
        labels = self.labels()
        systems = {"m": {("K01", "en"): ["video", "chapter", "x"], ("N01", "en"): ["chapter"]}}
        rows = eg.labelled_rows(systems, QUERIES, labels, {"chapter": "Heredity"})
        k01, n01 = rows
        self.assertEqual(k01["success@1"], 1.0)  # video is graded 1: relevant
        self.assertEqual(k01["unjudged@10"], 1)
        self.assertEqual([hit["grade"] for hit in k01["top"]], [1, 2, None])
        self.assertEqual(k01["top"][1]["title"], "Heredity")
        self.assertNotIn("ndcg@10", n01)
        self.assertEqual((k01["chapter"], n01["chapter"]), ("10S04", ""))

    def test_rows_carry_each_results_language_when_known(self):
        systems = {"m": {("K01", "en"): ["video", "chapter"], ("N01", "en"): []}}
        k01, _ = eg.labelled_rows(systems, QUERIES, self.labels(), {}, {"m": {("Heredity", "video"): "np"}})
        self.assertEqual([hit["lang"] for hit in k01["top"]], ["np", ""])

    def test_rows_have_retrieval_metrics_at_5_and_10(self):
        # K01: chapter (2) and video (1) are relevant, x is unjudged; ranking video, chapter, x
        labels = self.labels()
        systems = {"m": {("K01", "en"): ["video", "chapter", "x"], ("N01", "en"): ["chapter"]}}
        k01, n01 = eg.labelled_rows(systems, QUERIES, labels, {})
        expected = {"hitrate@5": 1.0, "hitrate@10": 1.0, "precision@5": 2 / 5, "precision@10": 2 / 10,
                    "recall@5": 1.0, "recall@10": 1.0,
                    "f1@5": 2 * 0.4 * 1.0 / 1.4, "f1@10": 2 * 0.2 * 1.0 / 1.2}
        for name, value in expected.items():
            self.assertAlmostEqual(k01[name], value, msg=name)
        for name in expected:
            self.assertNotIn(name, n01)  # off-topic: no relevant item, so no metric

    def section(self, ours: list[float], theirs: list[float], offtopic: bool = False) -> str:
        rows = []
        for number, (a, b) in enumerate(zip(ours, theirs)):
            for system, value in (("new", a), ("ref", b)):
                rows.append({"system": system, "id": f"K{number:02}", "lang": "en", "type": "keyword", "query": "q",
                             "answer": "answerable", "top": [], "ndcg@10": value, "recall@5": value,
                             "recall@10": value, "mrr@10": value, "success@1": value, "unjudged@10": 0,
                             "hitrate@5": value, "hitrate@10": value, "precision@5": value,
                             "precision@10": value, "f1@5": value, "f1@10": value})
        if offtopic:  # an off-topic row carries no metrics, as labelled_rows writes it
            for system in ("new", "ref"):
                rows.append({"system": system, "id": "N01", "lang": "en", "type": "offtopic", "query": "q",
                             "answer": "no_relevant_source", "top": []})
        return "\n".join(eg.labelled_section(rows, ["ref", "new"], "ref", ["en"], self.labels()))

    def test_chapter_table_splits_answerable_questions_by_expected_chapter(self):
        rows = []
        for number, (chapter, value) in enumerate([("10S04", 1.0)] * 3 + [("5SS07.03", 0.0)] * 2):
            rows.append({"system": "m", "id": f"K{number:02}", "lang": "ne", "type": "keyword", "chapter": chapter,
                         "answer": "answerable", "ndcg@10": value, "hitrate@10": value, "recall@10": value,
                         "mrr@10": value})
        rows.append({"system": "m", "id": "N01", "lang": "ne", "type": "offtopic", "chapter": "",
                     "answer": "no_relevant_source"})
        table = [line for line in eg.chapter_table([row for row in rows if row["answer"] == "answerable"], ["m"],
                                                   ["ne"]) if line.startswith("| m |")]
        self.assertEqual(len(table), 2)
        self.assertTrue(table[0].startswith("| m | ne | 10S04 | 3 | 1.000 [1.000, 1.000] |"), table[0])
        self.assertTrue(table[1].startswith("| m | ne | 5SS07.03 | 2 | 0.000 [0.000, 0.000] |"), table[1])

    def retrieval_table(self, text: str) -> list[str]:
        start = text.index("### Retrieval metrics at K=5 and K=10")
        lines = text[start:].split("\n")[1:]
        end = next((i for i, line in enumerate(lines) if line.startswith("#")), len(lines))
        return lines[:end]

    def test_retrieval_table_shows_mean_interval_and_n(self):
        table = "\n".join(self.retrieval_table(self.section([0.9] * 10, [0.5] * 10)))
        self.assertIn("| System | Lang | Type | n | HitRate@5 | Precision@5 | Recall@5 | F1@5 | HitRate@10 | "
                      "Precision@10 | Recall@10 | F1@10 |", table)
        self.assertIn("| new | en | keyword | 10 | " + " | ".join(["0.900 [0.900, 0.900]"] * 8) + " |", table)
        self.assertIn("| ref | en | all | 10 | " + " | ".join(["0.500 [0.500, 0.500]"] * 8) + " |", table)

    def test_retrieval_table_leaves_out_offtopic_questions(self):
        table = self.retrieval_table(self.section([0.9] * 10, [0.5] * 10, offtopic=True))
        self.assertFalse([line for line in table if "| offtopic |" in line])
        self.assertTrue([line for line in table if line.startswith("| new | en | all | 10 |")])

    def test_verdict_higher_only_when_interval_is_above_zero(self):
        self.assertIn("| higher |", self.section([0.9] * 10, [0.5] * 10))
        self.assertIn("| lower |", self.section([0.1] * 10, [0.5] * 10))
        self.assertIn("no difference shown", self.section([1, 0] * 5, [0, 1] * 5))

    def test_section_lists_worst_questions_and_nothing_returned(self):
        text = self.section([0.2, 0.9], [0.5, 0.5])
        self.assertIn("worst questions", text)
        self.assertIn("nothing returned", text)


class NoCutoffTest(unittest.TestCase):
    """New models have no measured cutoff yet (min_score None): the evaluation must still score them."""

    def setUp(self):
        patched = dict(eg.PROFILES, e5x=dataclasses.replace(E5, name="e5x", min_score=None))
        patcher = mock.patch.object(eg, "PROFILES", patched)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cutoff_is_none_and_every_hit_is_shown(self):
        cutoffs = eg.Cutoffs({})
        self.assertIsNone(cutoffs.of("e5x", "en"))
        self.assertEqual(cutoffs.label("e5x", ["en"]), "none")
        hits = [Hit("e5x", ALL, QUERIES[0], 1, -0.5, "a", "A", (), "")]
        self.assertEqual(cutoffs.shown(hits), hits)
        self.assertEqual(eg.results_rows(hits, cutoffs)[0]["shown_at_default"], "yes")

    def test_a_given_cutoff_still_applies(self):
        cutoffs = eg.Cutoffs({("e5x", None): 0.5})
        self.assertEqual(cutoffs.label("e5x", ["en"]), "0.50")
        self.assertEqual(cutoffs.shown([Hit("e5x", ALL, QUERIES[0], 1, 0.4, "a", "A", (), "")]), [])

    def test_scorable_profiles_need_files_and_a_collection_but_no_cutoff(self):
        models = temp_dir(self)
        for name in ("e5x", "mpnet"):
            os.makedirs(os.path.join(models, name))
            for file_name in eg.PROFILES[name].files:
                path = os.path.join(models, name, file_name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
        client = mock.MagicMock()
        client.get_collections.return_value.collections = [
            SimpleNamespace(name=collection_name("pdf", eg.PROFILES["e5x"]))]
        self.assertEqual([profile.name for profile in eg.scorable_profiles(client, models)], ["e5x"])


class ArgumentsTest(unittest.TestCase):
    def refused(self, extra: list[str]) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            eg.parse_args(["golden.csv", "--out", "o", "--models-dir", "m", *extra])

    def test_refusals(self):
        self.refused(["--labels-sha256", "abc"])
        self.refused(["--reference", "no-such-model"])
        self.refused(["--kinds", "wiki"])

    def test_kinds_default_to_both_and_are_kept_in_order(self):
        base = ["golden.csv", "--out", "o", "--models-dir", "m"]
        self.assertEqual(eg.parse_args(base).kinds, ("video", "pdf"))
        self.assertEqual(eg.parse_args([*base, "--kinds", "pdf", "video", "pdf"]).kinds, ("video", "pdf"))


class WholeRunTest(unittest.TestCase):
    def run_main(self, folder: str, extra: list[str]) -> tuple[int, mock.MagicMock]:
        golden, labels = write_files(folder)
        client = mock.MagicMock()
        client.get_collections.return_value.collections = [
            SimpleNamespace(name=collection_name(kind, E5)) for kind in ("pdf", "video")]
        client.get_collection.return_value.points_count = 3
        retrievers = {"pdf": FakeRetriever([item("chapter", 0.9, ["10S04"]), item("other", 0.85, ["10S12"])]),
                      "video": FakeRetriever([item("video", 0.88, [])])}
        build = mock.MagicMock(return_value=retrievers)
        with mock.patch.object(eg, "QdrantClient", return_value=client), \
                mock.patch.object(eg, "scorable_profiles", return_value=[E5]), \
                mock.patch.object(eg, "build_retrievers", build), \
                mock.patch.object(eg, "MongoClient", FakeMongo), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = eg.main([golden, "--out", folder, "--models-dir", folder, "--labels", labels, *extra])
        return code, build

    def test_run_writes_labelled_results_baseline_and_valid_checksums(self):
        folder = temp_dir(self)
        code, _ = self.run_main(folder, ["--regex-baseline"])
        self.assertEqual(code, 0)
        run_dir = next(os.path.join(folder, name) for name in os.listdir(folder) if name.endswith("_golden"))
        with open(os.path.join(run_dir, "labelled_per_query.jsonl"), encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        self.assertEqual({row["system"] for row in rows}, {"e5-small", "regex"})
        e5_k01 = next(row for row in rows if row["system"] == "e5-small" and row["id"] == "K01")
        self.assertEqual([hit["item_id"] for hit in e5_k01["top"]], ["chapter", "video", "other"])
        self.assertAlmostEqual(e5_k01["ndcg@10"], 1.0)
        regex_k01 = next(row for row in rows if row["system"] == "regex" and row["id"] == "K01")
        self.assertEqual(regex_k01["unjudged@10"], 1)  # "Heredity video" (act1) is not labelled
        with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as file:
            run = json.load(file)
        self.assertEqual(run["regex_baseline"]["activities"], 1)
        self.assertNotIn("mongodb://", json.dumps(run))
        self.assertEqual(set(run["latency_ms"]), {"e5-small", "regex"})
        with open(os.path.join(run_dir, "summary.md"), encoding="utf-8") as file:
            summary = file.read()
        self.assertIn("## 5. Against reviewed labels", summary)
        self.assertIn("not Box numbers", summary)
        # chapter (2), video (1) relevant; other unjudged: P@5 = 2/5, R@5 = 1, F1@5 = 0.8 / 1.4
        self.assertAlmostEqual(e5_k01["precision@5"], 0.4)
        self.assertAlmostEqual(e5_k01["f1@5"], 0.8 / 1.4)
        self.assertEqual(e5_k01["hitrate@10"], 1.0)
        self.assertIn("### Retrieval metrics at K=5 and K=10", summary)
        self.assertIn("### By expected chapter", summary)
        self.assertIn("## 6. Language of the results", summary)
        self.assertEqual(e5_k01["chapter"], "10S04")
        self.assertEqual({hit["lang"] for hit in e5_k01["top"]}, {"en"})
        with open(os.path.join(run_dir, "results.csv"), encoding="utf-8-sig") as file:
            self.assertEqual(file.readline().rstrip().split(",")[-1], "result_lang")
        with open(os.path.join(run_dir, eg.CHECKSUMS), encoding="utf-8") as file:
            for line in file:
                digest, name = line.rstrip("\n").split("  ")
                with open(os.path.join(run_dir, name), "rb") as data:
                    self.assertEqual(hashlib.sha256(data.read()).hexdigest(), digest, name)

    def test_kinds_pdf_searches_and_reports_only_pdfs(self):
        folder = temp_dir(self)
        code, build = self.run_main(folder, ["--kinds", "pdf"])
        self.assertEqual(code, 0)
        self.assertEqual(build.call_args.args[1], ("pdf",))
        run_dir = next(os.path.join(folder, name) for name in os.listdir(folder) if name.endswith("_golden"))
        with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as file:
            self.assertEqual(json.load(file)["kinds"], ["pdf"])
        with open(os.path.join(run_dir, "results.csv"), encoding="utf-8") as file:
            self.assertNotIn("video", file.read())  # the fake still offers a video retriever; it must not be used
        with open(os.path.join(run_dir, "sweep.csv"), encoding="utf-8") as file:
            self.assertEqual({line.split(",")[1] for line in list(file)[1:]}, {"all", "pdf"})

    def test_labels_with_wrong_frozen_hash_stop_before_any_search(self):
        folder = temp_dir(self)
        code, build = self.run_main(folder, ["--labels-sha256", "0" * 64])
        self.assertEqual(code, 2)
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
