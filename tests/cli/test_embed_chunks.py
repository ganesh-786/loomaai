"""Tests for appai/cli/embed_chunks.py: dry run, output, read-back, failures, exit codes. Offline, no real model."""

import contextlib
import hashlib
import io
import json
import os
import shutil
import unittest
from unittest import mock

import numpy as np

from appai.cli import embed_chunks
from appai.common.chunk_embeddings import EmbeddingError, read_vectors
from appai.common.embedding_profiles import PROFILES, sha256_file
from tests.chunk_support import page_row, video_row
from tests.embed_support import DIMS, FakeSession, chunk_run, toy_model
from tests.support import temp_dir


class EmbedCliTest(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)
        self.model_dir, profile = toy_model(self.dir)
        self.out = os.path.join(self.dir, "vectors")
        self.session = FakeSession()
        self.enter(mock.patch.dict(PROFILES, {"e5-small": profile}))
        self.enter(mock.patch("appai.common.chunk_embeddings.open_session", lambda path, threads: self.session))
        self.run_dir = chunk_run(self.dir, self.model_dir)

    def enter(self, context):
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def cli(self, *extra, chunks=None, write=True, run_id="v1"):
        stream = io.StringIO()
        arguments = ["--chunks", chunks or self.run_dir, "--profile", "e5-small", "--model-dir", self.model_dir,
                     "--out", self.out, "--run-id", run_id, *(["--write"] if write else []), *extra]
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            code = embed_chunks.main(arguments)
        return code, stream.getvalue()

    def manifest(self, run="v1"):
        with open(os.path.join(self.out, run, "manifest.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def test_dry_run_checks_everything_and_writes_nothing(self):
        code, text = self.cli(write=False)
        self.assertEqual((code, os.path.exists(self.out)), (0, False))
        self.assertIn("nothing written", text)
        self.assertEqual(len(self.session.seen), 3)

    def test_output_is_complete_and_readable(self):
        self.assertEqual(self.cli()[0], 0)
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "v1"))), ["chunks.jsonl", "manifest.json", "vectors.npy"])
        chunks, vectors = read_vectors(os.path.join(self.out, "v1"))
        self.assertEqual((len(chunks), vectors.shape, vectors.dtype), (3, (3, DIMS), np.dtype("<f4")))

    def test_metadata_is_identical_before_and_after(self):
        self.cli()
        self.assertEqual(sha256_file(os.path.join(self.run_dir, "chunks.jsonl")),
                         sha256_file(os.path.join(self.out, "v1", "chunks.jsonl")))

    def test_each_vector_belongs_to_its_own_chunk(self):
        self.cli()
        chunks, vectors = read_vectors(os.path.join(self.out, "v1"))
        model = embed_chunks.load_embeddings(PROFILES["e5-small"], self.model_dir, 1)
        for chunk, vector in zip(chunks, vectors):
            np.testing.assert_allclose(model.embed_documents([chunk["text"]])[0], vector, atol=1e-7)

    def test_a_chunk_with_context_is_embedded_with_its_header_in_front(self):
        contextual = os.path.join(self.dir, "chunks-crmeta")
        shutil.copytree(self.run_dir, contextual)
        with open(os.path.join(contextual, "chunks.jsonl"), encoding="utf-8") as handle:
            chunks = [json.loads(line) for line in handle]
        for chunk in chunks:
            chunk["context"] = "Science · Grade 10 · Chapter: Heredity"
        data = "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks).encode()
        with open(os.path.join(contextual, "chunks.jsonl"), "wb") as handle:
            handle.write(data)
        with open(os.path.join(contextual, "report.json"), encoding="utf-8") as handle:
            report = json.load(handle)
        report["content_sha256"] = hashlib.sha256(data.rstrip(b"\n")).hexdigest()
        with open(os.path.join(contextual, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle)
        self.assertEqual(self.cli(chunks=contextual)[0], 0)
        stored, vectors = read_vectors(os.path.join(self.out, "v1"))
        model = embed_chunks.load_embeddings(PROFILES["e5-small"], self.model_dir, 1)
        self.assertEqual(self.manifest()["embedded_text"]["variant"], "context")
        for chunk, vector in zip(stored, vectors):
            np.testing.assert_allclose(
                model.embed_documents([chunk["context"] + "\n" + chunk["text"]])[0], vector, atol=1e-7)
            self.assertFalse(np.allclose(model.embed_documents([chunk["text"]])[0], vector, atol=1e-4))

    def test_manifest_records_what_is_needed_to_repeat_the_run(self):
        self.cli()
        manifest = self.manifest()
        self.assertEqual(manifest["schema"], "looma.vectors/1")
        self.assertEqual((manifest["source_type"], manifest["count"]), ("pdf", 3))
        self.assertEqual(manifest["profile"]["files"], PROFILES["e5-small"].files)
        self.assertEqual(manifest["profile"]["query_prefix"], "query: ")
        self.assertEqual(manifest["chunks"]["run_id"], "chunks-1")
        self.assertEqual(manifest["review_status"], {"unreviewed": 3})
        self.assertEqual(set(manifest["versions"]), {"python", "numpy", "tokenizers", "langchain-core", "onnxruntime"})
        self.assertIn("machine", manifest)

    def test_default_embeds_the_text_alone_and_says_so(self):
        _, text = self.cli()
        self.assertEqual(self.manifest()["embedded_text"], {"variant": "text", "header": "metadata-v1"})
        self.assertIn("text_variant=text", text)

    def test_each_variant_gives_its_own_vectors_from_the_same_chunks(self):
        for variant in ("text", "title", "full"):
            self.assertEqual(self.cli("--text-variant", variant, run_id=variant)[0], 0)
            self.assertEqual(self.manifest(variant)["embedded_text"]["variant"], variant)
        runs = [self.manifest(variant) for variant in ("text", "title", "full")]
        self.assertEqual(len({run["vectors"]["sha256"] for run in runs}), 3)
        self.assertEqual(len({run["chunks"]["sha256"] for run in runs}), 1)

    def test_header_vectors_are_those_of_the_header_and_the_text(self):
        self.cli("--text-variant", "full")
        chunks, vectors = read_vectors(os.path.join(self.out, "v1"))
        model = embed_chunks.load_embeddings(PROFILES["e5-small"], self.model_dir, 1)
        for chunk, vector in zip(chunks, vectors):
            by_hand = f"Heredity / वंशानुक्रम\nGrade 10\n{chunk['text']}"
            np.testing.assert_allclose(model.embed_documents([by_hand])[0], vector, atol=1e-7)

    def test_unknown_variant_exits_2(self):
        with self.assertRaises(SystemExit) as stopped:
            self.cli("--text-variant", "everything")
        self.assertEqual(stopped.exception.code, 2)

    def test_manifest_keeps_the_chunk_set_name(self):
        self.cli()
        self.assertIsNone(self.manifest()["chunks"]["chunk_set"])
        report_file = os.path.join(self.run_dir, "report.json")
        with open(report_file, encoding="utf-8") as handle:
            report = json.load(handle)
        with open(report_file, "w", encoding="utf-8") as handle:
            json.dump({**report, "chunk_set": "corpus6-200"}, handle)
        self.cli(run_id="v2")
        self.assertEqual(self.manifest("v2")["chunks"]["chunk_set"], "corpus6-200")

    def test_generated_run_ids_of_two_variants_differ(self):
        # Two variants started in the same second would otherwise write to the same folder.
        ids = []
        for variant in ("text", "title"):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                embed_chunks.main(["--chunks", self.run_dir, "--profile", "e5-small", "--model-dir", self.model_dir,
                                   "--text-variant", variant])
            ids.append(stream.getvalue().split()[0].split("Z-")[1])
        self.assertEqual(ids, ["e5-small-text", "e5-small-title"])

    def test_two_runs_give_the_same_vectors_file(self):
        self.cli(run_id="a")
        self.cli(run_id="b")
        self.assertEqual(self.manifest("a")["vectors"], self.manifest("b")["vectors"])

    def test_existing_run_is_never_overwritten(self):
        self.cli()
        before = sha256_file(os.path.join(self.out, "v1", "manifest.json"))
        calls = len(self.session.seen)
        self.assertEqual(self.cli()[0], 2)
        self.assertEqual(sha256_file(os.path.join(self.out, "v1", "manifest.json")), before)
        self.assertEqual(len(self.session.seen), calls)  # refused before the slow part

    def test_video_run_changes_no_pdf_output(self):
        self.cli(run_id="pdf")
        before = {name: sha256_file(os.path.join(self.out, "pdf", name)) for name in os.listdir(os.path.join(self.out, "pdf"))}
        video = chunk_run(self.dir, self.model_dir, [video_row()], "video")
        self.assertEqual(self.cli(chunks=video, run_id="video")[0], 0)
        self.assertEqual(self.manifest("video")["source_type"], "video")
        after = {name: sha256_file(os.path.join(self.out, "pdf", name)) for name in os.listdir(os.path.join(self.out, "pdf"))}
        self.assertEqual(before, after)

    def test_mixed_kinds_exit_1_and_write_nothing(self):
        mixed = chunk_run(self.dir, self.model_dir, [page_row(), video_row()], "mixed")
        self.assertEqual((self.cli(chunks=mixed)[0], os.path.exists(self.out)), (1, False))

    def test_bad_model_output_exits_1_and_writes_nothing(self):
        for name, change in (("nan", lambda h: h * np.nan), ("zero", lambda h: h * 0), ("dims", lambda h: h[:, :, :9])):
            with self.subTest(name):
                self.session = FakeSession(change)
                self.assertEqual((self.cli()[0], os.path.exists(self.out)), (1, False))

    def test_changed_model_file_exits_2(self):
        with open(os.path.join(self.model_dir, "model.fp32.onnx"), "ab") as handle:
            handle.write(b"x")
        self.assertEqual((self.cli()[0], os.path.exists(self.out)), (2, False))

    def test_bad_settings_exit_2(self):
        for extra in (["--chunks", "/nope"], ["--model-dir", "/nope"], ["--run-id", "../evil"], ["--threads", "0"]):
            with self.subTest(extra):
                self.assertEqual(self.cli(*extra)[0], 2)

    def test_missing_onnxruntime_exits_2_with_a_reason(self):
        with mock.patch("appai.common.chunk_embeddings.open_session", side_effect=ImportError("No module named 'onnxruntime'")):
            code, _ = self.cli()
        self.assertEqual((code, os.path.exists(self.out)), (2, False))

    def test_disk_error_leaves_no_finished_run(self):
        with mock.patch.object(embed_chunks.np, "save", side_effect=OSError("No space left on device")):
            self.assertEqual(self.cli()[0], 2)
        self.assertFalse(os.path.exists(os.path.join(self.out, "v1")))

    def test_kill_while_writing_leaves_no_finished_run(self):
        with mock.patch.object(embed_chunks.np, "save", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.cli()
        self.assertFalse(os.path.exists(os.path.join(self.out, "v1")))
        calls = len(self.session.seen)
        self.assertEqual(self.cli()[0], 2)  # the partial folder is reported, not silently reused
        self.assertEqual(len(self.session.seen), calls)  # and before the slow part

    def test_output_that_does_not_read_back_is_not_published(self):
        real_save = np.save

        def damaged(handle, array, **kwargs):
            array = array.copy()
            array[0, 0] += 0.5
            real_save(handle, array, **kwargs)
        with mock.patch.object(embed_chunks.np, "save", damaged):
            self.assertEqual(self.cli()[0], 1)
        self.assertFalse(os.path.exists(os.path.join(self.out, "v1")))

    def test_chunks_changed_while_the_run_reads_them_are_not_published(self):
        real_read = embed_chunks.read_chunks

        def read_then_change(*args):
            chunks = real_read(*args)
            with open(os.path.join(self.run_dir, "chunks.jsonl"), "ab") as handle:
                handle.write(json.dumps({**chunks[0], "grade_lo": 1}).encode() + b"\n")
            return chunks
        with mock.patch.object(embed_chunks, "read_chunks", read_then_change):
            self.assertEqual(self.cli()[0], 1)
        self.assertFalse(os.path.exists(os.path.join(self.out, "v1")))

    def test_same_length_change_while_reading_is_not_published(self):
        real_read = embed_chunks.read_chunks

        def read_then_change(*args):
            chunks = real_read(*args)
            path = os.path.join(self.run_dir, "chunks.jsonl")
            with open(path, "rb") as handle:
                data = handle.read()
            with open(path, "wb") as handle:
                handle.write(data.replace(b'"grade_lo": 10', b'"grade_lo": 11'))
            return chunks
        with mock.patch.object(embed_chunks, "read_chunks", read_then_change):
            self.assertEqual(self.cli()[0], 1)
        self.assertFalse(os.path.exists(os.path.join(self.out, "v1")))

    def test_read_vectors_refuses_changed_files(self):
        self.cli()
        run = os.path.join(self.out, "v1")
        for name in ("vectors.npy", "chunks.jsonl"):
            with self.subTest(name):
                path = os.path.join(run, name)
                with open(path, "rb") as handle:
                    original = handle.read()
                with open(path, "wb") as handle:
                    handle.write(original[:-2] + bytes([original[-2] ^ 1]) + original[-1:])
                with self.assertRaisesRegex(EmbeddingError, name):
                    read_vectors(run)
                with open(path, "wb") as handle:
                    handle.write(original)
        read_vectors(run)

    def test_read_vectors_refuses_a_wrong_count(self):
        self.cli()
        path = os.path.join(self.out, "v1", "manifest.json")
        manifest = {**self.manifest(), "count": 4}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        with self.assertRaisesRegex(EmbeddingError, "counts"):
            read_vectors(os.path.join(self.out, "v1"))

    def test_no_network_or_tracing_settings_are_left_on(self):
        for name, value in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("LANGSMITH_TRACING", "false")):
            self.assertEqual(os.environ[name], value)
