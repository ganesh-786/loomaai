"""Unit tests for appai/common/golden_eval.py.

What: checks golden-set loading and its refusals, chapter matching, ranking the kinds together, the rates at a cutoff,
and that the suggested cutoff rewards right answers, not any answer.
Why: the module had no tests; the cutoff it suggests goes into search (embedding_profiles.min_score).
How: python -m unittest tests.common.test_golden_eval
Inputs: small CSV files and fake retrievers written here.
Side effects: temporary folders only. No Qdrant.
"""

import os
import unittest

from appai.common import golden_eval as ge
from appai.common.retrieval import ChunkResult, ItemResult
from tests.support import temp_dir

HEADER = "id,type,lang,query,expect_ch\n"


def write_csv(test, body: str) -> str:
    path = os.path.join(temp_dir(test), "golden.csv")
    with open(path, "w", encoding="utf-8") as file:
        file.write(HEADER + body)
    return path


def item(item_id: str, score: float, ch_id: list[str] | None) -> ItemResult:
    return ItemResult(item_id, item_id.upper(), score, [ChunkResult(score, "text", {"ch_id": ch_id})])


class FakeRetriever:
    def __init__(self, items):
        self.items = items

    def search(self, question, filters=None, min_score=None, items=None):
        return [result for result in self.items if result.score >= min_score][:items]


class LoadGoldenTest(unittest.TestCase):
    def test_loads_rows(self):
        queries = ge.load_golden(write_csv(self, "K01,keyword,en,Heredity,10S04\nN01,offtopic,en,Rice?,\n"))
        self.assertEqual(queries[0], ge.Query("K01", "keyword", "en", "Heredity", "10S04"))
        self.assertEqual(queries[1].expect_ch, "")

    def test_refusals(self):
        cases = {"K01,colour,en,Heredity,10S04\n": "type",
                 "K01,keyword,en,,10S04\n": "required",
                 "K01,keyword,en,Heredity,\n": "expect_ch",
                 "N01,offtopic,en,Rice?,10S04\n": "expect_ch",
                 "K01,keyword,en,Heredity,10S04\nK01,keyword,en,Gene,10S04\n": "twice",
                 "": "no questions"}
        for body, message in cases.items():
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, message):
                ge.load_golden(write_csv(self, body))

    def test_refuses_missing_column(self):
        path = os.path.join(temp_dir(self), "golden.csv")
        with open(path, "w", encoding="utf-8") as file:
            file.write("id,type,lang,query\nK01,keyword,en,Heredity\n")
        with self.assertRaisesRegex(ValueError, "missing columns expect_ch"):
            ge.load_golden(path)


class MatchAndRunTest(unittest.TestCase):
    QUERY = ge.Query("K01", "keyword", "en", "Heredity", "10S04")
    OFF = ge.Query("N01", "offtopic", "en", "Rice?", "")

    def test_match(self):
        self.assertEqual(ge.match(self.QUERY, ("10S04", "8S03")), ge.YES)
        self.assertEqual(ge.match(self.QUERY, ("9S04",)), ge.NO)
        self.assertEqual(ge.match(self.QUERY, ()), ge.UNLABELLED)
        self.assertEqual(ge.match(self.OFF, ("10S04",)), "")

    def test_kinds_are_ranked_together_by_score(self):
        retrievers = {"video": FakeRetriever([item("v", 0.7, [])]),
                      "pdf": FakeRetriever([item("p", 0.9, ["10S04"]), item("q", 0.5, ["9S04"])])}
        hits = ge.run_queries("m", retrievers, [self.QUERY], top_k=2)
        merged = [(hit.item_id, hit.rank) for hit in hits if hit.kind == ge.ALL]
        self.assertEqual(merged, [("p", 1), ("v", 2)])


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.on = ge.Query("K01", "keyword", "en", "Heredity", "10S04")
        self.off = ge.Query("N01", "offtopic", "en", "Rice?", "")
        retriever = {"pdf": FakeRetriever([item("wrong", 0.9, ["10S12"]), item("right", 0.8, ["10S04"])])}
        off_retriever = {"pdf": FakeRetriever([item("x", 0.6, ["10S04"])])}
        self.hits = (ge.run_queries("m", retriever, [self.on], top_k=5)
                     + ge.run_queries("m", off_retriever, [self.off], top_k=5))
        self.queries = [self.on, self.off]

    def test_rates_at_a_cutoff(self):
        pdf = [hit for hit in self.hits if hit.kind == "pdf"]
        rates = ge.score(pdf, self.queries, 0.7)
        self.assertEqual((rates["found"], rates["top1"], rates["top1_wrong"], rates["top3"], rates["rejected"]),
                         (1.0, 0.0, 1.0, 1.0, 1.0))
        self.assertEqual(ge.score(pdf, self.queries, 0.95)["found"], 0.0)

    def test_best_cutoff_rewards_a_right_first_result_not_any_result(self):
        # At 0.70 the wrong chapter is shown first and nonsense is rejected: found + rejected would be 2.0, the
        # maximum. top1 + rejected is 1.0 there and at every cutoff above 0.60, so the right answer never wins.
        rows = ge.sweep([hit for hit in self.hits if hit.kind == "pdf"], self.queries)
        low, high, best = ge.best_cutoff(rows)
        self.assertEqual(best, 1.0)
        self.assertEqual((low, high), (0.61, 1.0))

    def test_best_cutoff_none_without_both_kinds_of_question(self):
        rows = ge.sweep([hit for hit in self.hits if hit.query == self.on], [self.on])
        self.assertIsNone(ge.best_cutoff(rows))


if __name__ == "__main__":
    unittest.main()
