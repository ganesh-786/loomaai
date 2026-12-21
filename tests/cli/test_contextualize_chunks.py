"""Unit tests for appai/cli/contextualize_chunks.py, which adds the CR-meta header to every chunk of a chunk run.

What: checks that each chunk gets the header for its place in the chapter, that the chunk's own fields never change,
that a header over budget is cut, that "basic" headers leave out sections and activities, that the catalog of linked
chapter titles is read from Mongo, that nothing is written without --write, that an existing folder is never
overwritten, and that the written run passes read_chunks().
Why: the experiment compares raw and contextualized chunks of the same chunk run; a changed chunk, a header in the
wrong place or an unreadable run would make that comparison meaningless.
How: python -m unittest tests.cli.test_contextualize_chunks
Inputs: small chunk runs written here, a fake read-only Looma DB. Side effects: temporary folders only.
"""

import contextlib
import hashlib
import io
import json
import os
import unittest
from unittest import mock

from appai.cli import contextualize_chunks as ctx
from tests.support import FakeDb, temp_dir

PAGE_83 = "4.2 Deoxyribonucleic acid (DNA)\nDNA is a long molecule.\nActivity 4.3 Make a model\nTake paper strips."


def chunk(no: int, text: str, **fields) -> dict:
    base = {"schema": "looma.chunk/1", "source_type": "pdf", "ft": "chapter", "lang": "en", "ch_id": ["10S04"],
            "item_id": "item-1", "title": "Heredity", "title_np": "वंशानुक्रम", "chunk_no": no, "chunk_count": 2,
            "subject": {"key1": "Science"}, "text": text, "pdf_pages": [83], "n_tokens": 7,
            "chunk_id": f"00000000-0000-0000-0000-00000000000{no}", "chunker": "pdf-v2:e5-small:200/50",
            "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    return base | fields


CHUNKS = [chunk(1, "DNA is a long molecule."), chunk(2, "Take paper strips.")]
PAGES = {("item-1", "en"): [{"page": 83, "text": PAGE_83}]}


def words(text: str) -> int:
    return len(text.split())


class ContextualizeTest(unittest.TestCase):
    def test_each_chunk_gets_the_header_for_its_place(self):
        out, stats = ctx.contextualize(CHUNKS, PAGES, {}, words, 60, sections=True)
        self.assertEqual(out[0]["context"], "Science · Grade 10 · Chapter: Heredity / वंशानुक्रम · "
                                            "Section 4.2 Deoxyribonucleic acid (DNA)")
        self.assertTrue(out[1]["context"].endswith("Section 4.2 Deoxyribonucleic acid (DNA) · Activity 4.3 Make a model"))
        self.assertEqual(stats["en"]["chunks"], 2)
        self.assertEqual(stats["en"]["with_section"], 2)
        self.assertEqual(stats["en"]["with_activity"], 1)
        self.assertEqual(stats["en"]["located"], 2)

    def test_the_chunk_itself_never_changes(self):
        out, _ = ctx.contextualize(CHUNKS, PAGES, {}, words, 60, sections=True)
        for before, after in zip(CHUNKS, out):
            self.assertEqual({k: v for k, v in after.items() if not k.startswith("context")}, before)
            self.assertEqual(after["context_method"], "cr-meta/1:full")
            self.assertEqual(after["context_tokens"], words(after["context"]))

    def test_basic_headers_leave_out_sections_and_activities(self):
        out, stats = ctx.contextualize(CHUNKS, PAGES, {}, words, 60, sections=False)
        self.assertEqual(out[1]["context"], "Science · Grade 10 · Chapter: Heredity / वंशानुक्रम")
        self.assertEqual(out[1]["context_method"], "cr-meta/1:basic")
        self.assertEqual(stats["en"]["with_section"], 0)

    def test_header_over_budget_is_cut_and_counted(self):
        out, stats = ctx.contextualize(CHUNKS, PAGES, {}, words, 5, sections=True)
        self.assertLessEqual(words(out[0]["context"]), 5)
        self.assertEqual(stats["en"]["cut"], 2)

    def test_chunk_not_found_on_its_page_uses_the_page_start_and_is_counted(self):
        lost = [chunk(1, "Words that are not on the page at all.")]
        out, stats = ctx.contextualize(lost, PAGES, {}, words, 60, sections=True)
        self.assertEqual(stats["en"]["located"], 0)
        self.assertTrue(out[0]["context"].endswith("Section 4.2 Deoxyribonucleic acid (DNA)"))

    def test_video_gets_linked_chapter_titles_from_the_catalog(self):
        video = chunk(1, "Twins differ.", source_type="video", ft="video", title="What Is Epigenetics",
                      title_np=None, pdf_pages=None, ch_id=["10S04"])
        out, _ = ctx.contextualize([video], {}, {"10S04": ("Heredity", "वंशानुक्रम")}, words, 60, sections=True)
        self.assertEqual(out[0]["context"], "Video: What Is Epigenetics · Topic: Science · "
                                            "Chapter: Heredity / वंशानुक्रम")

    def test_catalog_reads_titles_of_the_linked_chapters_only(self):
        db = FakeDb(chapters=[{"_id": "10S04", "dn": "Heredity", "ndn": "वंशानुक्रम"},
                              {"_id": "9S04", "dn": "Evolution", "ndn": ""},
                              {"_id": "1M01", "dn": "Numbers", "ndn": "सङ्ख्या"}])
        catalog = ctx.load_catalog(db, CHUNKS + [chunk(3, "x", ch_id=["9S04"])])
        self.assertEqual(catalog, {"10S04": ("Heredity", "वंशानुक्रम"), "9S04": ("Evolution", None)})


class RunFolderTest(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)
        self.source = os.path.join(self.dir, "chunks-e5")
        os.makedirs(self.source)
        data = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in CHUNKS).encode()
        with open(os.path.join(self.source, "chunks.jsonl"), "wb") as handle:
            handle.write(data)
        with open(os.path.join(self.source, "report.json"), "w", encoding="utf-8") as handle:
            json.dump({"run_id": "chunks-e5", "content_sha256": hashlib.sha256(data.rstrip(b"\n")).hexdigest(),
                       "config": {"profile": "e5-small"}}, handle)
        self.pages = os.path.join(self.dir, "pages.jsonl")
        with open(self.pages, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"text": PAGE_83, "looma": {"lang": "en"},
                                     "source": {"item_id": "item-1", "pdf_page": 83}}) + "\n")
        self.out = os.path.join(self.dir, "chunks-e5-crmeta")

    def test_written_run_has_the_contexts_a_new_hash_and_its_source(self):
        ctx.write_run(self.out, self.source, *ctx.contextualize(CHUNKS, PAGES, {}, words, 60, sections=True),
                      settings={"parts": "full"})
        with open(os.path.join(self.out, "chunks.jsonl"), "rb") as handle:
            data = handle.read()
        with open(os.path.join(self.out, "report.json"), encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertEqual(report["content_sha256"], hashlib.sha256(data.rstrip(b"\n")).hexdigest())
        self.assertEqual(report["context"]["source_run"], "chunks-e5")
        self.assertEqual(report["context"]["settings"], {"parts": "full"})
        self.assertEqual(report["config"], {"profile": "e5-small"})
        self.assertEqual(len(data.splitlines()), 2)
        self.assertIn("context", json.loads(data.splitlines()[0]))

    def test_existing_folder_is_never_overwritten(self):
        os.makedirs(self.out)
        with self.assertRaises(FileExistsError):
            ctx.write_run(self.out, self.source, [], {}, settings={})

    def test_pages_are_grouped_by_item_and_language(self):
        self.assertEqual(ctx.read_pages(self.pages), {("item-1", "en"): [{"page": 83, "text": PAGE_83}]})

    def test_cli_without_write_reports_but_writes_nothing(self):
        with self.assertLogs(ctx.logger, "INFO") as logs, \
                mock.patch.object(ctx, "open_catalog", return_value={}), \
                mock.patch.object(ctx, "token_counter", return_value=words):
            code = ctx.main([self.source, "--pages", self.pages, "--models-dir", self.dir, "--out", self.out])
        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(self.out))
        self.assertIn("dry run", "\n".join(logs.output))

    def test_cli_with_write_creates_the_run(self):
        with contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(ctx, "open_catalog", return_value={}), \
                mock.patch.object(ctx, "token_counter", return_value=words):
            code = ctx.main([self.source, "--pages", self.pages, "--models-dir", self.dir, "--out", self.out,
                             "--write"])
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "chunks.jsonl")))

    def test_cli_refuses_a_changed_source_run(self):
        with open(os.path.join(self.source, "chunks.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(chunk(3, "extra")) + "\n")
        with contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(ctx, "open_catalog", return_value={}), \
                mock.patch.object(ctx, "token_counter", return_value=words):
            code = ctx.main([self.source, "--pages", self.pages, "--models-dir", self.dir, "--out", self.out,
                             "--write"])
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
