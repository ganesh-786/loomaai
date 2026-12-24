"""Integration test: the real 10S04 pilot (44 pages) through the CLI, against the local looma-db (read only).

Checks the gates fixed in the plan before any result: A1-A3, A6-A8 (plumbing), B1-B6 (cleaning), C1-C5 (metadata).
Needs: INTEGRATION=1, MONGO_URI (local looma-db only), CONTENT_DIR with the pilot files (data/content, sha256 in
manifest.json) and the run D transcripts under CONTENT_DIR/extracted/D-claude-direct-read.
Run (Looma-II's loomanet must be up):
    docker run --rm --network loomanet -e INTEGRATION=1 -e MONGO_URI=mongodb://looma-db:27017 \\
      -e CONTENT_DIR=/repo/data/content -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \\
      -v "$PWD:/repo:ro" -w /repo loomaai:latest /app/.venv/bin/python -m unittest tests.integration.test_ingest_pilot -v
Without INTEGRATION=1 the tests are skipped with that reason; with REQUIRE_INTEGRATION=1 a missing setup fails.
Side effects: reads Mongo; writes only to a temporary folder.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import unittest

ENABLED = os.environ.get("INTEGRATION") == "1"
CONTENT_DIR = os.environ.get("CONTENT_DIR", "data/content")
D_RUN = os.path.join(CONTENT_DIR, "extracted", "D-claude-direct-read")
TEXTBOOK = "textbooks/Class10/Science/Science_10_0016.pdf"
GENE = "PhET/gene_expression_essentials_guide.pdf"
NATURAL = "PhET/natural_selection_en_guide.pdf"
GENE_ID, NATURAL_ID, CHAPTER_ITEM_ID = "5dd481b75c9304f25c311abd", "6426ffa474f612aec9318a2a", "66cfa53deffa289e1ea97541"
M0_FOOTER = re.compile(r"Science\s*and\s*Technology|Grade\s*10|Rouinfar|McGarry", re.I)  # same regex as baseline M0
KNOWN_TAGS = re.compile(r"\[(Figure|Callouts|Screenshot text|Table|End table|Concept map|End concept map|blank|"
                        r"cut off|illegible)\b", re.I)
D_MARKER_COUNTS = {"figure_caption": 26, "figure_text": 19, "callouts": 5, "screenshot_text": 5, "table": 4,
                   "concept_map": 1, "blank": 3, "cut_off": 3}  # counted in run D before this code existed


def setup_problem() -> str | None:
    if not ENABLED:
        return "set INTEGRATION=1 (needs looma-db and the pilot files)"
    for path in (os.path.join(CONTENT_DIR, TEXTBOOK), os.path.join(D_RUN, "pages.jsonl")):
        if not os.path.exists(path):
            return f"missing {path}"
    return None


PROBLEM = setup_problem()
if PROBLEM and os.environ.get("REQUIRE_INTEGRATION") == "1":
    raise RuntimeError(f"integration setup incomplete: {PROBLEM}")


def mongo_fingerprint() -> str:
    """sha256 of every Mongo document the pilot reads, to prove the run changed none of them."""
    from bson import ObjectId, json_util
    from pymongo import MongoClient
    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:47017"), serverSelectionTimeoutMS=5000)
    try:
        db = client[os.environ.get("MONGO_DB", "looma")]
        docs = [db.activities.find_one({"_id": ObjectId(i)}) for i in (CHAPTER_ITEM_ID, GENE_ID, NATURAL_ID)]
        docs += [db.chapters.find_one({"_id": "10S04"}), db.textbooks.find_one({"prefix": "10S"})]
        docs += list(db.activities.find({"ch_id": "10S04"}).sort("_id", 1))
        return hashlib.sha256(json_util.dumps(docs, sort_keys=True).encode()).hexdigest()
    finally:
        client.close()


@unittest.skipIf(PROBLEM is not None, PROBLEM or "")
class PilotIngestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from appai.cli import ingest_pdfs
        cls.temp = tempfile.mkdtemp()
        cls.mongo_before = mongo_fingerprint()
        stale_dir = os.path.join(cls.temp, "D-stale")
        shutil.copytree(D_RUN, stale_dir, ignore=shutil.ignore_patterns("verification", "scripts", "*.txt"))
        with open(os.path.join(stale_dir, "report.json"), encoding="utf-8") as handle:
            header = json.load(handle)
        for entry in header["inputs"]:
            if entry["file"] == GENE:
                entry["sha256"] = "0" * 64  # simulates a PDF that changed after it was transcribed
        with open(os.path.join(stale_dir, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(header, handle)

        def run(run_id, *extra):
            argv = ["--content-dir", CONTENT_DIR, "--ch-id", "10S04", "--linked", "--write", "--out", cls.temp,
                    "--run-id", run_id, *extra]
            code = ingest_pdfs.main(argv)
            folder = os.path.join(cls.temp, run_id)
            with open(os.path.join(folder, "pages.jsonl"), encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle]
            with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
                return code, records, json.load(handle)

        cls.default = run("default", "--transcripts", D_RUN)
        cls.default_again = run("default-again", "--transcripts", D_RUN)
        cls.allowed = run("allowed", "--transcripts", D_RUN, "--allow-unreviewed")
        cls.stale = run("stale", "--transcripts", stale_dir, "--allow-unreviewed")
        cls.mongo_after = mongo_fingerprint()
        with open(os.path.join(D_RUN, "pages.jsonl"), encoding="utf-8") as handle:
            cls.d_rows = [json.loads(line) for line in handle]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp, ignore_errors=True)

    def test_a1_default_build_keeps_unreviewed_transcripts_out(self):
        code, records, report = self.default
        self.assertEqual(code, 0)
        self.assertEqual(len(records), 44)
        self.assertEqual(report["counts"]["pages_by_method"], {"text_layer": 44})
        self.assertEqual(report["counts"]["fallback_reasons"], {"transcript_unreviewed": 44})

    def test_a2_flag_uses_the_transcript_for_all_44_pages(self):
        _, records, report = self.allowed
        self.assertEqual(report["counts"]["pages_by_method"], {"transcript": 44})

    def test_a3_changed_pdf_falls_back_for_that_file_only(self):
        _, records, report = self.stale
        by_file = {}
        for record in records:
            by_file.setdefault(record["source"]["file"], set()).add(record["fallback_reason"] or record["text_method"])
        self.assertEqual(by_file[GENE], {"transcript_stale_sha256"})
        self.assertEqual(by_file[TEXTBOOK], {"transcript"})
        self.assertEqual(by_file[NATURAL], {"transcript"})

    def test_a6_page_texts_join_to_the_existing_extraction_on_real_pdfs(self):
        from appai.common.activity import extract_page_texts, extract_text_from_pdf
        for relative in (TEXTBOOK, GENE, NATURAL):
            with self.subTest(relative), open(os.path.join(CONTENT_DIR, relative), "rb") as handle:
                data = handle.read()
                self.assertEqual("".join(extract_page_texts(data)), extract_text_from_pdf(data))

    def test_a7_c5_mongo_documents_are_unchanged(self):
        self.assertEqual(self.mongo_after, self.mongo_before)

    def test_a8_same_input_gives_the_same_content_hash(self):
        self.assertEqual(self.default[2]["content_sha256"], self.default_again[2]["content_sha256"])

    def test_b1_no_running_footer_is_left_on_any_page(self):
        left = [r["source"]["pdf_page"] for r in self.default[1] if M0_FOOTER.search(r["text"])]
        self.assertEqual(left, [], "pages still carrying a footer line (baseline M0: 44 of 44)")

    def test_b2_every_removed_line_is_a_footer_or_page_number(self):
        removed = self.default[2]["removed_lines"]
        not_footer = [r for r in removed if not (M0_FOOTER.search(r["line"]) or re.fullmatch(r"\W*\d{1,3}\W*", r["line"]))]
        self.assertEqual(not_footer, [])

    def test_b3_no_marker_is_left_and_counts_match_run_d(self):
        _, records, report = self.allowed
        self.assertEqual([r["source"]["pdf_page"] for r in records if KNOWN_TAGS.search(r["text"])], [])
        self.assertEqual(report["counts"]["markers"], D_MARKER_COUNTS)

    def test_b4_every_caption_is_found_by_its_words_on_its_page(self):
        text_by_page = {(r["source"]["file"], r["source"]["pdf_page"]): " ".join(r["text"].split())
                        for r in self.allowed[1]}
        captions = [(row["file"], row["page"], f"Figure {m.group(1)} {' '.join(m.group(2).split())}")
                    for row in self.d_rows for m in re.finditer(r"\[Figure (\d+(?:\.\d+)*): ([^\[\]]*)\]", row["text"])]
        self.assertEqual(len(captions), 26)
        missing = [c for c in captions if c[2] not in text_by_page[(c[0], c[1])]]
        self.assertEqual(missing, [])

    def test_b5_cut_off_letters_are_kept_and_blanks_dropped(self):
        joined = "\n".join(r["text"] for r in self.allowed[1])
        for letters in ("nucleosi", "Transc", "Floppy"):
            self.assertIn(letters, joined)
        self.assertNotIn("[blank]", joined)

    def test_b6_each_line_break_hyphen_is_decided_and_listed(self):
        decisions = self.default[2]["hyphens"]
        self.assertEqual(len(decisions), 5)  # baseline M0 found 5 "x-\\ny" breaks on these 44 pages
        self.assertTrue(all(d["result"] in ("joined", "kept_hyphen") for d in decisions))

    def test_c1_every_record_has_the_schema_fields(self):
        for record in self.default[1] + self.allowed[1]:
            with self.subTest(record=record["record_id"]):
                self.assertEqual(record["schema"], "looma.pdf_page/1")
                self.assertEqual(set(record["source"]), {"collection", "item_id", "ft", "file", "file_sha256",
                                                         "pdf_page", "printed_page", "printed_page_source"})
                # Phase 2 Req 1 (2026-12-24) added derived fields next to the curated ones; the schema stays /1
                # because the change is additive and chunk_sources reads rows with or without them.
                self.assertEqual(set(record["looma"]), {"ch_id", "dn", "ndn", "lang", "subject", "grade",
                                                        "linked_chapter_grades", "grades", "grades_source", "subjects",
                                                        "subject_source", "lang_source", "lang_raw", "issues"})
                self.assertLessEqual({"duplicate_group", "text_check", "validation"}, set(record))
                self.assertRegex(record["source"]["file_sha256"], r"^[0-9a-f]{64}$")
                self.assertIn(record["review_status"], ("unchecked", "unreviewed", "approved"))

    def test_c1_empty_pages_are_listed_in_the_report(self):
        # Finding (2026-11-27): p93's text layer is only the footer (the page is a concept-map image), so its
        # cleaned text is empty. The record is kept and listed; the transcript has the concept map.
        listed = [(p["pdf_page"], p["text_method"]) for p in self.default[2]["empty_pages"]]
        actual = [(r["source"]["pdf_page"], r["text_method"]) for r in self.default[1] if not r["text"]]
        self.assertEqual(listed, actual)
        self.assertEqual(listed, [(93, "text_layer")])
        self.assertEqual(self.allowed[2]["empty_pages"], [])

    def test_c2_printed_pages(self):
        d_printed = {(r["file"], r["page"]): r["printed_page"] for r in self.d_rows}
        for name, (_, records, _) in (("transcript", self.allowed), ("text layer", self.default)):
            textbook = [r for r in records if r["source"]["file"] == TEXTBOOK]
            with self.subTest(name):
                self.assertEqual(len(textbook), 38)
                self.assertEqual([str(r["source"]["printed_page"]) for r in textbook],
                                 [d_printed[(TEXTBOOK, r["source"]["pdf_page"])] for r in textbook])
                guides = [r for r in records if r["source"]["file"] != TEXTBOOK]
                self.assertEqual([(r["source"]["printed_page"], r["source"]["printed_page_source"]) for r in guides],
                                 [(None, "none")] * 6)
        self.assertTrue(all(r["source"]["printed_page_source"] == "footer_offset"
                            for r in self.default[1] if r["source"]["file"] == TEXTBOOK))

    def test_c3_grades_and_their_sources(self):
        grades = {r["source"]["item_id"]: r["looma"]["grade"] for r in self.default[1]}
        self.assertEqual({k: (g["lo"], g["hi"], g["source"]) for k, g in grades.items()},
                         {CHAPTER_ITEM_ID: (10, 10, "chapter_id"), GENE_ID: (9, 10, "activity_cl"),
                          NATURAL_ID: (9, 11, "linked_chapters")})
        self.assertEqual(grades[NATURAL_ID]["raw"], {"cl_lo": 0, "cl_hi": 0})

    def test_c4_provenance_on_both_paths(self):
        self.assertTrue(all(r["review_status"] == "unchecked" and not r["checked"] and r["transcript"] is None
                            for r in self.default[1]))
        self.assertTrue(all(r["transcript"]["run"] == "D-claude-direct-read" and r["review_status"] == "unreviewed"
                            and not r["checked"] and r["transcript"]["model"] for r in self.allowed[1]))


if __name__ == "__main__":
    unittest.main()
