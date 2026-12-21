"""Unit tests for appai/common/regex_baseline.py.

What: checks that the port builds the same Mongo filter, sort and post-filter as Looma-II's search
(looma-database-utilities.php:1022-1121, mongo-connect.php:83-107), including PHP quirks.
Why: Baseline 0 must be today's search exactly; a nicer search would make every semantic gain look smaller.
How: python -m unittest tests.common.test_regex_baseline
Inputs: a fake collection that records the query.
Side effects: none. No MongoDB.
"""

import unittest

from bson.objectid import ObjectId
from bson.regex import Regex

from appai.common import regex_baseline as rb


class FakeCursor:
    def __init__(self, docs):
        self.docs, self.sort_args = docs, None

    def sort(self, key, direction):
        self.sort_args = (key, direction)
        return iter(sorted(self.docs, key=lambda doc: doc.get(key) or ""))


class FakeCollection:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def find(self, query, projection):
        self.calls.append((query, projection))
        self.cursor = FakeCursor(self.docs)
        return self.cursor


class PregQuoteTest(unittest.TestCase):
    def test_escapes_php_special_characters_only(self):
        self.assertEqual(rb.preg_quote("a.b*c?(d)"), r"a\.b\*c\?\(d\)")
        self.assertEqual(rb.preg_quote("x-y:z#"), r"x\-y\:z\#")
        self.assertEqual(rb.preg_quote("Mendel's experiment"), "Mendel's experiment")
        self.assertEqual(rb.preg_quote("a/b"), "a/b")  # no delimiter given in PHP, so / stays

    def test_devanagari_is_not_escaped(self):
        self.assertEqual(rb.preg_quote("वंशानुक्रम भनेको के हो?"), r"वंशानुक्रम भनेको के हो\?")


class BuildFilterTest(unittest.TestCase):
    def test_title_regex_on_dn_or_ndn_case_insensitive(self):
        query = rb.build_filter("  What is heredity?  ")
        self.assertEqual(query["ft"], {"$nin": ["chapter"]})
        name = query["$or"][0]["dn"]
        self.assertIsInstance(name, Regex)
        self.assertEqual((name.pattern, name.flags), (r"What is heredity\?", Regex("", "i").flags))  # bson stores "i" as re.IGNORECASE
        self.assertEqual(query["$or"][1]["ndn"], name)

    def test_cehrd_files_are_left_out_like_on_regular_loomas(self):
        excluded = rb.build_filter("dna")["fp"]["$not"]
        self.assertEqual(excluded.pattern, r"^\.\.\/content\/CEHRD")

    def test_empty_and_zero_terms_add_no_title_filter_as_in_php(self):
        # PHP: isset(term) && (term |= '') is false for "" and "0", so every activity matches
        for term in ("", "0"):
            self.assertNotIn("$or", rb.build_filter(term))

    def test_html_entities_are_decoded_first(self):
        self.assertEqual(rb.build_filter("salt &amp; water")["$or"][0]["dn"].pattern, r"salt & water")


class SearchTest(unittest.TestCase):
    def test_sorted_by_title_quizzes_dropped_limit_applied(self):
        docs = [{"_id": ObjectId("0" * 24), "dn": "Zebra genes", "ft": "video"},
                {"_id": "A2", "dn": "DNA quiz", "ft": "quiz"},
                {"_id": "A3", "dn": "Alpha genes", "ft": "html", "ch_id": ["10S04"]},
                {"_id": "A4", "dn": "Gene", "ft": "pdf"}]
        collection = FakeCollection(docs)
        hits = rb.search(collection, "gene", limit=2)
        self.assertEqual([hit.item_id for hit in hits], ["A3", "A4"])
        self.assertEqual(hits[0].ch_id, ("10S04",))
        self.assertEqual(collection.cursor.sort_args, ("dn", 1))
        self.assertEqual(rb.search(collection, "gene")[-1].item_id, "0" * 24)

    def test_missing_empty_or_text_ch_id(self):
        docs = [{"_id": "A1", "dn": "a", "ft": "html"}, {"_id": "A2", "dn": "b", "ft": "html", "ch_id": []},
                {"_id": "A3", "dn": "c", "ft": "html", "ch_id": "10S04"}]
        self.assertEqual([hit.ch_id for hit in rb.search(FakeCollection(docs), "x")], [(), (), ("10S04",)])

    def test_limit_must_be_positive(self):
        with self.assertRaises(ValueError):
            rb.search(FakeCollection([]), "gene", limit=0)


if __name__ == "__main__":
    unittest.main()
