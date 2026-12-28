"""Tests for appai/cli/ocr_pages.py: the OCR run that feeds the ingest's OCR fallback (Phase 2 Req 1, problem 6).

Tesseract is replaced by a stub, so these run offline anywhere; the real engine is exercised by the documented
experiment run in looma-pipeline:dev. Checked here: dry run, one row per page and resolution, page selection,
path and page-range refusal, a missing engine, a failed page, no overwrite, and that ingest can read the output.
Run: python -m unittest discover -s tests -t .
"""

import hashlib
import json
import os
import unittest
from unittest import mock

from appai.cli import ocr_pages
from appai.common.ocr_text import OCR_SCHEMA, load_ocr_runs
from tests.support import make_pdf, temp_dir, write_file

ENGINE = {"name": "tesseract", "version": "5.5.0", "tessdata": {"eng": "e" * 64}}


def fake_ocr(png: bytes, langs: str) -> str:
    """Stands in for Tesseract: proves it got a PNG and the languages."""
    assert png.startswith(b"\x89PNG"), "ocr_image must receive a PNG"
    return f"page text {langs}\n"


class OcrPagesTest(unittest.TestCase):
    def setUp(self):
        self.content = temp_dir(self)
        self.out = temp_dir(self)
        self.data = make_pdf([["one"], ["two"], ["three"]])
        write_file(self.content, "PhET/book.pdf", self.data)
        patches = [mock.patch.object(ocr_pages.shutil, "which", return_value="/usr/bin/tesseract"),
                   mock.patch.object(ocr_pages, "engine_info", return_value=ENGINE)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_cli(self, *extra: str, run_id: str = "ocr-test") -> int:
        argv = ["--content-dir", self.content, "--out", self.out, "--run-id", run_id, "--langs", "eng", *extra]
        return ocr_pages.run(ocr_pages.parse_args(argv))

    def read(self, run_id: str = "ocr-test") -> tuple[list[dict], dict]:
        folder = os.path.join(self.out, run_id)
        with open(os.path.join(folder, "pages.jsonl"), encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
            return rows, json.load(handle)

    def test_dry_run_ocrs_and_writes_nothing(self):
        with mock.patch.object(ocr_pages, "ocr_image", side_effect=AssertionError("OCR in a dry run")):
            self.assertEqual(self.run_cli("--file", "PhET/book.pdf"), 0)
        self.assertEqual(os.listdir(self.out), [])

    def test_each_page_is_read_at_each_resolution_and_ingest_can_load_the_run(self):
        with mock.patch.object(ocr_pages, "ocr_image", side_effect=fake_ocr):
            self.assertEqual(self.run_cli("--file", "PhET/book.pdf", "--dpi", "300", "150", "--write"), 0)
        rows, report = self.read()
        sha = hashlib.sha256(self.data).hexdigest()
        self.assertEqual([(r["page"], r["variant"], r["dpi"]) for r in rows],
                         [(1, "150dpi", 150), (1, "300dpi", 300), (2, "150dpi", 150), (2, "300dpi", 300),
                          (3, "150dpi", 150), (3, "300dpi", 300)])
        self.assertEqual({(r["file"], r["file_sha256"], r["langs"], r["text"]) for r in rows},
                         {("PhET/book.pdf", sha, "eng", "page text eng\n")})  # raw text; ingest cleans it
        self.assertEqual((report["schema"], report["run_id"], report["engine"]), (OCR_SCHEMA, "ocr-test", ENGINE))
        self.assertEqual(report["inputs"], [{"file": "PhET/book.pdf", "sha256": sha, "pages": [1, 2, 3]}])
        self.assertEqual((report["counts"]["pages_ocred"], report["failures"]), (6, []))
        index = load_ocr_runs([os.path.join(self.out, "ocr-test")])
        self.assertEqual((sorted(index.variants("PhET/book.pdf", sha, 2)), index.problems), (["150dpi", "300dpi"], []))

    def test_pages_can_be_chosen(self):
        with mock.patch.object(ocr_pages, "ocr_image", side_effect=fake_ocr):
            self.run_cli("--file", "PhET/book.pdf@1,3", "--dpi", "300", "--write")
        self.assertEqual([r["page"] for r in self.read()[0]], [1, 3])

    def test_a_failed_page_is_reported_and_the_others_kept(self):
        def flaky(png: bytes, langs: str) -> str:
            if flaky.calls == 1:
                flaky.calls += 1
                raise ocr_pages.OcrError("tesseract exit 1: bad image")
            flaky.calls += 1
            return "ok"
        flaky.calls = 0
        with mock.patch.object(ocr_pages, "ocr_image", side_effect=flaky):
            code = self.run_cli("--file", "PhET/book.pdf", "--dpi", "300", "--workers", "1", "--write")
        rows, report = self.read()
        self.assertEqual((code, len(rows), len(report["failures"])), (1, 2, 1))
        self.assertEqual(report["failures"][0]["error"], "tesseract exit 1: bad image")

    def test_bad_requests_exit_2(self):
        cases = {"outside the content folder": ["--file", "../book.pdf"],
                 "missing file": ["--file", "PhET/none.pdf"],
                 "page out of range": ["--file", "PhET/book.pdf@4"],
                 "bad page list": ["--file", "PhET/book.pdf@x"],
                 "no file": []}
        for name, argv in cases.items():
            with self.subTest(name):
                self.assertEqual(self.run_cli(*argv, "--write"), 2)
        self.assertEqual(os.listdir(self.out), [])

    def test_missing_tesseract_exits_2(self):
        with mock.patch.object(ocr_pages.shutil, "which", return_value=None):
            self.assertEqual(self.run_cli("--file", "PhET/book.pdf", "--write"), 2)

    def test_an_existing_run_is_never_overwritten(self):
        with mock.patch.object(ocr_pages, "ocr_image", side_effect=fake_ocr):
            self.assertEqual(self.run_cli("--file", "PhET/book.pdf", "--write"), 0)
            self.assertEqual(self.run_cli("--file", "PhET/book.pdf", "--write"), 2)

    def test_page_lists(self):
        self.assertEqual(ocr_pages.parse_pages("1-3,5,3", 9), [1, 2, 3, 5])
        for bad in ("0", "4-2", "10", "a", ""):
            with self.subTest(bad), self.assertRaises(ocr_pages.ConfigError):
                ocr_pages.parse_pages(bad, 9)


if __name__ == "__main__":
    unittest.main()
