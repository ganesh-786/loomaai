"""Tests for appai/cli/chunk.py: dry run, output files, exit codes. Offline."""

import contextlib
import io
import json
import os
import unittest
from unittest import mock

from appai.cli.chunk import main
from tests.chunk_support import make_tokenizer_file, page_row, video_row, write_jsonl
from tests.support import temp_dir


class ChunkCliTest(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)
        self.tokenizer = make_tokenizer_file(self.dir)
        self.out = os.path.join(self.dir, "out")

    def run_cli(self, rows, *extra, name="in.jsonl"):
        path = write_jsonl(self.dir, name, rows)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            code = main(["--input", path, "--tokenizer", self.tokenizer, "--profile", "e5-small", "--out", self.out, *extra])
        return code, stream.getvalue()

    def read(self, run):
        with open(os.path.join(self.out, run, "chunks.jsonl"), encoding="utf-8") as handle:
            chunks = [json.loads(line) for line in handle]
        with open(os.path.join(self.out, run, "report.json"), encoding="utf-8") as handle:
            return chunks, json.load(handle)

    def test_dry_run_writes_nothing(self):
        code, text = self.run_cli([page_row(), video_row()])
        self.assertEqual((code, os.path.exists(self.out)), (0, False))
        self.assertIn("nothing written", text)

    def test_write_and_report(self):
        self.assertEqual(self.run_cli([page_row(), video_row(), page_row(78, "")], "--write", "--run-id", "r")[0], 0)
        chunks, report = self.read("r")
        self.assertEqual([c["schema"] for c in chunks], ["looma.chunk/1"] * 2)
        self.assertEqual(report["counts"]["chunks_by_source_type"], {"pdf": 1, "video": 1})
        self.assertEqual(report["empty_pages"], [{"item_id": "a" * 24, "pdf_page": 78}])
        self.assertEqual(set(report["config"]), {"profile", "max_tokens", "prefix", "target", "overlap"})
        self.assertEqual(len(report["tokenizer_sha256"]), 64)
        self.assertEqual(len(report["inputs"][0]["sha256"]), 64)

    def test_a_shared_set_is_named_and_measured_for_the_other_model(self):
        code, _ = self.run_cli([page_row(), video_row()], "--write", "--run-id", "r", "--chunk-set", "corpus5-200",
                               "--also-fits", f"horizon-mml-small-int8={self.tokenizer}")
        _, report = self.read("r")
        self.assertEqual((code, report["chunk_set"]), (0, "corpus5-200"))
        fit = report["also_fits"]["horizon-mml-small-int8"]
        # The video has 6 words and 2 full stops, plus 2 special tokens; 50 of the 512 tokens stay free for a header.
        self.assertEqual((fit["largest"], fit["max_tokens"], fit["header_room"]), (10, 512, 50))
        self.assertEqual(len(fit["tokenizer_sha256"]), 64)

    def test_chunks_that_do_not_fit_the_other_model_stop_the_run(self):
        words = " ".join(f"w{n}" for n in range(90))  # 92 tokens fit the 200 target; MiniLM has 128 - 50 = 78 free
        with self.assertLogs("appai.cli.chunk", "ERROR") as logs:
            code, _ = self.run_cli([page_row(text=words)], "--write", "--also-fits", f"minilm-l12={self.tokenizer}")
        self.assertEqual((code, os.path.exists(self.out)), (2, False))
        self.assertIn("1 of 1 chunks have over 78 tokens for minilm-l12 (largest 92", logs.output[0])

    def test_without_the_new_options_the_report_says_so(self):
        self.run_cli([page_row()], "--write", "--run-id", "r")
        report = self.read("r")[1]
        self.assertEqual((report["chunk_set"], report["also_fits"]), (None, {}))

    def test_short_chunks_and_missing_metadata_are_reported(self):
        long_text = " ".join(f"w{n}" for n in range(40)) + "."
        complete = page_row(text=long_text, derived={"title_en": "Heredity", "main_subject": "science"})
        self.run_cli([complete, page_row(item_id="c" * 24)], "--write", "--run-id", "r")
        chunks, report = self.read("r")
        # "passage", ":", "Cells", "divide", "." and 2 special tokens.
        short = next(c for c in chunks if c["item_id"] == "c" * 24)
        self.assertEqual(report["short_chunks"], [{"chunk_id": short["chunk_id"], "item_id": "c" * 24, "n_tokens": 7}])
        self.assertEqual(report["counts"]["missing_metadata"], {"main_subject": 1})
        self.assertEqual(report["counts"]["main_subject"], {"science": 1, "None": 1})
        self.assertEqual(report["counts"]["sample_passed"], {"False": 2})

    def table_page(self, header):
        text = "\n".join([header] + [" ".join(f"r{n}w{k}" for k in range(20)) for n in range(15)])
        return page_row(text=text, tables=[{"start": 0, "end": len(text), "rows": 16, "columns": 1, "header": header,
                                            "header_source": "first_row"}])

    def test_table_headers_are_counted_and_the_text_is_unchanged(self):
        self.run_cli([self.table_page("Names of the bees")], "--write", "--run-id", "r")
        chunks, report = self.read("r")
        self.assertEqual([c["table_header"] for c in chunks], [None] + ["Names of the bees"] * (len(chunks) - 1))
        self.assertNotIn("Names", chunks[1]["text"])
        self.assertEqual(report["counts"]["table_header"], {"first_row": len(chunks) - 1})

    def test_a_header_that_does_not_fit_a_model_is_left_out_and_counted(self):
        # 200-token chunks plus a 150-token header: over the 312 tokens that a 362-token limit leaves free.
        long_header = " ".join(f"h{n}" for n in range(150))
        with mock.patch.dict("appai.cli.chunk.PROFILES", {"horizon-mml-small-int8": (362, "")}):
            code, _ = self.run_cli([self.table_page(long_header)], "--write", "--run-id", "r",
                                   "--also-fits", f"horizon-mml-small-int8={self.tokenizer}")
        chunks, report = self.read("r")
        left_out = [c for c in chunks if c["table_header_source"] == "too_long"]
        self.assertEqual(code, 0)
        self.assertTrue(left_out)
        self.assertEqual({c["table_header"] for c in left_out}, {None})
        self.assertEqual(report["counts"]["table_header"]["too_long"], len(left_out))

    def test_two_runs_have_the_same_content_hash(self):
        for run in ("r1", "r2"):
            self.run_cli([page_row(), video_row()], "--write", "--run-id", run)
        self.assertEqual(self.read("r1")[1]["content_sha256"], self.read("r2")[1]["content_sha256"])
        self.assertEqual(self.read("r1")[0], self.read("r2")[0])

    def test_input_run_id_does_not_change_chunks_ids(self):
        self.run_cli([page_row()], "--write", "--run-id", "r1")
        self.run_cli([page_row(run_id="later")], "--write", "--run-id", "r2")
        self.assertEqual([c["chunk_id"] for c in self.read("r1")[0]], [c["chunk_id"] for c in self.read("r2")[0]])

    def test_rejected_rows_give_exit_1_and_keep_good_chunks(self):
        code, _ = self.run_cli([page_row(), "{bad", video_row(video_id=None)], "--write", "--run-id", "r")
        chunks, report = self.read("r")
        self.assertEqual((code, len(chunks)), (1, 1))
        self.assertEqual(report["counts"]["rejected"], {"bad_json": 1, "video_not_matched": 1})

    def test_existing_run_is_never_overwritten(self):
        self.run_cli([page_row()], "--write", "--run-id", "r")
        self.assertEqual(self.run_cli([page_row(text="New.")], "--write", "--run-id", "r")[0], 2)
        self.assertEqual(self.read("r")[0][0]["text"], "Cells divide.")
        self.assertEqual(os.listdir(self.out), ["r"])  # refused before anything was written

    def test_unsafe_run_id_is_refused(self):
        self.assertEqual(self.run_cli([page_row()], "--write", "--run-id", "../evil")[0], 2)

    def test_bad_settings_exit_2(self):
        for extra in (["--target", "600"], ["--overlap", "500"], ["--tokenizer", "/nope.json"], ["--input", "/nope"],
                      ["--chunk-set", "Has Spaces"], ["--also-fits", "mpnet"], ["--also-fits", "no-model=/t.json"],
                      ["--also-fits", "mpnet=/nope.json"]):
            with self.subTest(extra):
                self.assertEqual(self.run_cli([page_row()], *extra)[0], 2)

    def test_no_accepted_input_exits_1(self):
        self.assertEqual(self.run_cli([])[0], 1)

    def test_tracing_to_outside_services_is_off(self):
        self.assertEqual((os.environ["LANGCHAIN_TRACING_V2"], os.environ["LANGSMITH_TRACING"]), ("false", "false"))
