"""Tests for appai/common/chunk_embeddings.py and embedding_profiles.py: gates E2-E5. Offline, no real model."""

import dataclasses
import hashlib
import json
import os
import unittest

import numpy as np
from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from unittest import mock

from appai.common import chunk_embeddings
from appai.common.chunk_embeddings import (EmbeddingError, OnnxEmbeddings, StaticEmbeddings, check_vectors,
                                           embed_chunks, load_embeddings, read_chunks)
from appai.common.chunking import TokenCounter
from appai.common.embedding_profiles import CLS, MEAN, PROFILES, SENTENCE, STATIC, sha256_file, verify_model
from tests.chunk_support import page_row, video_row
from tests.embed_support import DIMS, FakeSession, chunk_run, toy_model
from tests.support import temp_dir


class ProfilesTest(unittest.TestCase):
    def setUp(self):
        self.model_dir, self.profile = toy_model(temp_dir(self))

    def test_right_files_pass(self):
        verify_model(self.profile, self.model_dir)

    def test_one_changed_byte_in_any_file_stops(self):
        for name in ("model.fp32.onnx", "tokenizer.json"):
            with self.subTest(name):
                path = os.path.join(self.model_dir, name)
                with open(path, "rb") as handle:
                    original = handle.read()
                with open(path, "wb") as handle:
                    handle.write(original[:-1] + bytes([original[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, name):
                    verify_model(self.profile, self.model_dir)
                with open(path, "wb") as handle:
                    handle.write(original)

    def test_missing_file_stops(self):
        os.remove(os.path.join(self.model_dir, "tokenizer.json"))
        with self.assertRaises(OSError):
            verify_model(self.profile, self.model_dir)

    def test_real_profiles_are_pinned(self):
        for name, profile in PROFILES.items():
            with self.subTest(name):
                self.assertRegex(profile.revision, r"^[0-9a-f]{40}$")
                self.assertTrue(profile.files)
                self.assertTrue(all(len(digest) == 64 for digest in profile.files.values()))
                self.assertIn("tokenizer.json", profile.files)
        self.assertEqual((PROFILES["e5-small"].passage_prefix, PROFILES["e5-small"].query_prefix),
                         ("passage: ", "query: "))
        self.assertEqual((PROFILES["mpnet"].passage_prefix, PROFILES["mpnet"].query_prefix), ("", ""))

    def test_the_chunking_command_uses_the_same_settings(self):
        from appai.cli.chunk import PROFILES as chunk_profiles
        self.assertEqual(chunk_profiles, {"e5-small": (512, "passage: "), "mpnet": (384, ""),
                                          "e5-base": (512, "passage: "), "minilm-l12": (128, ""),
                                          "bge-m3": (8192, ""), "harrier-270m-int8": (32768, ""),
                                          "embeddinggemma-2-int8": (8192, "title: none | text: "),
                                          "e5-small-int8": (512, "passage: "), "minilm-l12-int8": (128, ""),
                                          "granite-97m-r2-int8": (32768, ""), "horizon-mml-small-int8": (512, ""),
                                          "potion-ml-128m-int8": (512, "")})

    def test_pooling_of_each_real_profile(self):
        # From each model's 1_Pooling/config.json at the pinned revision.
        self.assertEqual({name: profile.pooling for name, profile in PROFILES.items()},
                         {"e5-small": MEAN, "mpnet": MEAN, "e5-base": MEAN, "minilm-l12": MEAN, "bge-m3": CLS,
                          "harrier-270m-int8": SENTENCE, "embeddinggemma-2-int8": SENTENCE, "e5-small-int8": MEAN,
                          "minilm-l12-int8": MEAN, "granite-97m-r2-int8": CLS, "horizon-mml-small-int8": SENTENCE,
                          "potion-ml-128m-int8": MEAN})

    def test_only_gemma_has_a_title_slot_and_it_matches_its_plain_prefix(self):
        # The model card: "title: none" stands for a passage without a title.
        self.assertEqual([name for name, profile in PROFILES.items() if profile.title_prefix],
                         ["embeddinggemma-2-int8"])
        gemma = PROFILES["embeddinggemma-2-int8"]
        self.assertEqual(gemma.title_prefix.format(title="none"), gemma.passage_prefix)

    def test_a_title_slot_needs_its_placeholder_and_an_onnx_model(self):
        with self.assertRaisesRegex(ValueError, "title_prefix"):
            dataclasses.replace(self.profile, title_prefix="title: ")
        with self.assertRaisesRegex(ValueError, "title_prefix"):
            dataclasses.replace(PROFILES["potion-ml-128m-int8"], title_prefix="title: {title} ")

    def test_unknown_pooling_is_refused(self):
        with self.assertRaisesRegex(ValueError, "pooling"):
            dataclasses.replace(self.profile, pooling="max")

    def test_candidates_have_no_cutoff_so_search_does_not_offer_them(self):
        for name in ("e5-base", "minilm-l12", "bge-m3", "harrier-270m-int8", "e5-small-int8",
                     "minilm-l12-int8", "granite-97m-r2-int8", "horizon-mml-small-int8", "potion-ml-128m-int8"):
            self.assertIsNone(PROFILES[name].min_score, name)

    def test_int8_candidates_pin_their_quantized_files_and_use_their_cards_prompts(self):
        # Prompts from each model's own files at the pinned revision: EmbeddingGemma 2's
        # config_sentence_transformers.json ("Retrieval-query", "Retrieval-document") and harrier's README
        # ("web_search_query"; "no need to add instructions to the document side").
        harrier, gemma = PROFILES["harrier-270m-int8"], PROFILES["embeddinggemma-2-int8"]
        for profile in (harrier, gemma):
            with self.subTest(profile.name):
                self.assertEqual(profile.model_file, "onnx/model_quantized.onnx")
                self.assertIn("onnx/model_quantized.onnx_data", profile.files)
                self.assertIn(profile.model_file, profile.files)
        self.assertEqual((harrier.dims, gemma.dims), (640, 768))
        self.assertEqual(harrier.query_prefix,
                         "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ")
        self.assertEqual((gemma.query_prefix, gemma.passage_prefix),
                         ("task: search result | query: ", "title: none | text: "))
        self.assertEqual((harrier.license, gemma.license), ("mit", "apache-2.0"))

    def test_round_two_int8_candidates_pin_their_files_sizes_and_runtimes(self):
        # Experiment 2026-12-10 §1. e5-small and MiniLM int8 are local quantizations kept beside the fp32 file
        # (same folder, same tokenizer); granite, Horizon and potion are their repos' own files at the pinned revision.
        e5, minilm = PROFILES["e5-small-int8"], PROFILES["minilm-l12-int8"]
        self.assertEqual((e5.model_file, minilm.model_file), ("int8/model.int8.onnx", "int8/model.int8.onnx"))
        self.assertEqual((e5.revision, e5.files["tokenizer.json"]),
                         (PROFILES["e5-small"].revision, PROFILES["e5-small"].files["tokenizer.json"]))
        self.assertEqual((minilm.revision, minilm.max_tokens), (PROFILES["minilm-l12"].revision, 128))
        granite, horizon = PROFILES["granite-97m-r2-int8"], PROFILES["horizon-mml-small-int8"]
        self.assertEqual((granite.model_file, granite.dims, granite.license),
                         ("onnx/model_quint8_avx2.onnx", 384, "apache-2.0"))
        self.assertEqual((horizon.model_file, horizon.dims, horizon.max_tokens), ("onnx/model_quantized.onnx", 1024, 512))
        potion = PROFILES["potion-ml-128m-int8"]
        self.assertEqual((potion.runtime, potion.model_file, potion.dims, potion.license),
                         (STATIC, "model.safetensors", 256, "mit"))
        for profile in (e5, minilm, granite, horizon, potion):
            with self.subTest(profile.name):
                self.assertIn(profile.model_file, profile.files)
                self.assertEqual(profile.packages, ("numpy",) if profile is potion else ("onnxruntime",))

    def test_fp32_profiles_keep_their_model_file(self):
        for name in ("e5-small", "e5-base", "minilm-l12", "bge-m3"):
            self.assertEqual(PROFILES[name].model_file, "model.fp32.onnx", name)


class ChunkRunCase(unittest.TestCase):
    """A small chunk run and the ways to change it."""

    def setUp(self):
        self.dir = temp_dir(self)
        self.model_dir, self.profile = toy_model(self.dir)
        self.run = chunk_run(self.dir, self.model_dir)

    def read(self, profile=None):
        return read_chunks(self.run, profile or self.profile, os.path.join(self.model_dir, "tokenizer.json"))

    def rewrite(self, change, keep_report=False):
        """Changes the chunks; unless keep_report, the report's hash is updated to match (a consistent forgery)."""
        path = os.path.join(self.run, "chunks.jsonl")
        with open(path, encoding="utf-8") as handle:
            chunks = [json.loads(line) for line in handle]
        chunks = change(chunks) or chunks
        lines = [json.dumps(c, ensure_ascii=False, sort_keys=True) for c in chunks]
        with open(path, "w", encoding="utf-8") as handle:
            handle.writelines(line + "\n" for line in lines)
        if not keep_report:
            self.report(content_sha256=hashlib.sha256("\n".join(lines).encode()).hexdigest())

    def report(self, **changes):
        path = os.path.join(self.run, "report.json")
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        report.update(changes)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle)

    def refuses(self, pattern):
        with self.assertRaisesRegex(EmbeddingError, pattern):
            self.read()


class ReadChunksTest(ChunkRunCase):
    def test_good_run_is_read_in_order_with_all_metadata(self):
        chunks = self.read()
        with open(os.path.join(self.run, "chunks.jsonl"), encoding="utf-8") as handle:
            self.assertEqual(chunks, [json.loads(line) for line in handle])
        self.assertEqual(len(chunks), 3)

    def test_changed_metadata_is_refused(self):
        def change(chunks):
            chunks[0]["grade_lo"] = 1
        self.rewrite(change, keep_report=True)
        self.refuses("content_sha256")

    def test_changed_text_is_refused_even_with_a_matching_report(self):
        def change(chunks):
            chunks[1]["text"] += "!"
        self.rewrite(change)
        self.refuses("text_sha256")

    def test_wrong_token_count_is_refused(self):
        def change(chunks):
            chunks[1]["n_tokens"] += 1
        self.rewrite(change)
        self.refuses("n_tokens")

    def test_text_over_the_limit_is_refused(self):
        small = dataclasses.replace(self.profile, max_tokens=4)
        with self.assertRaisesRegex(EmbeddingError, "over the limit 4"):
            self.read(small)

    def test_blank_text_is_refused(self):
        for text in ("", " \n "):
            def change(chunks):
                chunks[0]["text"] = text
                chunks[0]["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            with self.subTest(repr(text)):
                self.rewrite(change)
                self.refuses("blank")

    def test_context_is_accepted_and_embedded_in_front_of_the_text(self):
        def change(chunks):
            chunks[0]["context"] = "Science · Grade 10 · Chapter: Heredity"
        self.rewrite(change)
        chunks = self.read()
        self.assertEqual(chunk_embeddings.embedding_text(chunks[0]),
                         "Science · Grade 10 · Chapter: Heredity\n" + chunks[0]["text"])
        self.assertEqual(chunk_embeddings.embedding_text(chunks[1]), chunks[1]["text"])

    def test_blank_context_is_refused(self):
        def change(chunks):
            chunks[0]["context"] = "  "
        self.rewrite(change)
        self.refuses("blank context")

    def test_context_that_takes_a_chunk_over_the_model_limit_is_refused(self):
        longest = max(chunk["n_tokens"] for chunk in self.read())
        def change(chunks):
            for chunk in chunks:
                chunk["context"] = "Science Grade Chapter Heredity Section Activity"
        self.rewrite(change)
        with self.assertRaisesRegex(EmbeddingError, "with its context, over the limit"):
            self.read(dataclasses.replace(self.profile, max_tokens=longest))

    def test_bad_ids_are_refused(self):
        def duplicate(chunks):
            chunks[1]["chunk_id"] = chunks[0]["chunk_id"]

        def not_uuid(chunks):
            chunks[0]["chunk_id"] = "x"
        self.rewrite(duplicate)
        self.refuses("chunk_id")
        self.rewrite(not_uuid)
        self.refuses("chunk_id")

    def test_missing_chunk_is_refused(self):
        for position in (0, 1, 2):
            with self.subTest(position):
                self.run = chunk_run(self.dir, self.model_dir, run_id=f"m{position}")
                self.rewrite(lambda chunks: chunks[:position] + chunks[position + 1:])
                self.refuses("chunk_no")

    def test_repeated_chunk_number_is_refused(self):
        def change(chunks):
            chunks[1]["chunk_no"] = 1
        self.rewrite(change)
        self.refuses("chunk_no")

    def test_chunks_of_another_model_or_chunker_are_refused(self):
        for chunker in ("pdf-v2:mpnet:200/50", "pdf-v2:e5-small-x:200/50", "nonsense", None):
            def change(chunks):
                for chunk in chunks:
                    chunk["chunker"] = chunker
            with self.subTest(chunker):
                self.rewrite(change)
                self.refuses("chunker")

    def test_chunks_of_an_older_or_wrong_kind_chunker_are_refused(self):
        for row, good, bad in ((page_row(), "pdf-v2", "pdf-v1"), (page_row(), "pdf-v2", "video-v2"),
                               (video_row(), "video-v2", "video-v1"), (video_row(), "video-v2", "pdf-v2")):
            with self.subTest(good=good, bad=bad):
                self.run = chunk_run(self.dir, self.model_dir, [row], f"old-{good}-{bad}")
                self.read()

                def change(chunks):
                    for chunk in chunks:
                        chunk["chunker"] = chunk["chunker"].replace(good, bad)
                self.rewrite(change)
                self.refuses("chunker.*" + bad)

    def test_two_chunkers_in_one_run_are_refused(self):
        def change(chunks):
            chunks[2]["chunker"] = "pdf-v2:e5-small:300/50"
        self.rewrite(change)
        self.refuses("chunker")

    def test_pdf_and_video_in_one_run_are_refused(self):
        self.run = chunk_run(self.dir, self.model_dir, [page_row(), video_row()], "mixed")
        self.refuses("one kind")

    def test_video_run_is_accepted_on_its_own(self):
        self.run = chunk_run(self.dir, self.model_dir, [video_row()], "video")
        self.assertEqual({c["source_type"] for c in self.read()}, {"video"})

    def test_unknown_kind_or_schema_is_refused(self):
        for key, value in (("source_type", "audio"), ("source_type", None), ("schema", "looma.chunk/9")):
            def change(chunks):
                for chunk in chunks:
                    chunk[key] = value
            with self.subTest(key=key, value=value):
                self.run = chunk_run(self.dir, self.model_dir, run_id=f"k{key}{value}".replace("/", "").replace(".", ""))
                self.rewrite(change)
                self.refuses("source_type|schema")

    def test_missing_or_wrongly_typed_fields_are_refused(self):
        for key in ("text", "chunk_id", "chunk_no", "chunk_count", "n_tokens", "text_sha256", "item_id", "lang"):
            with self.subTest(key):
                self.run = chunk_run(self.dir, self.model_dir, run_id=f"f-{key}")
                self.rewrite(lambda chunks: chunks[0].pop(key) and None)
                with self.assertRaises(EmbeddingError):
                    self.read()
                self.run = chunk_run(self.dir, self.model_dir, run_id=f"t-{key}")

                def change(chunks):
                    chunks[0][key] = ["wrong"]
                self.rewrite(change)
                with self.assertRaises(EmbeddingError):
                    self.read()

    def test_broken_files_are_refused(self):
        path = os.path.join(self.run, "chunks.jsonl")
        for data in (b"{bad\n", b"\xff\n", b"[1]\n", b""):
            with self.subTest(data):
                with open(path, "wb") as handle:
                    handle.write(data)
                self.refuses("line 1|no chunks")

    def test_missing_report_is_a_setting_error(self):
        os.remove(os.path.join(self.run, "report.json"))
        with self.assertRaises(OSError):
            self.read()

    def test_report_that_is_not_json_is_refused(self):
        for data in ("{", "[]"):
            with open(os.path.join(self.run, "report.json"), "w", encoding="utf-8") as handle:
                handle.write(data)
            self.refuses("report.json")


class SharedChunkSetTest(ChunkRunCase):
    """A set cut with another model's counter, as `chunk --also-fits` writes it."""

    def setUp(self):
        super().setUp()
        self.other = dataclasses.replace(self.profile, name="other-model", passage_prefix="")
        self.fits = {"largest": max(self.sizes()), "max_tokens": 512, "header_room": 50,
                     "tokenizer_sha256": self.profile.files["tokenizer.json"]}

    def sizes(self):
        counter = TokenCounter(os.path.join(self.model_dir, "tokenizer.json"), 512)
        return [counter.full(chunk["text"]) for chunk in self.read()]

    def refuses_other(self, pattern, **changes):
        self.report(also_fits={"other-model": {**self.fits, **changes}})
        with self.assertRaisesRegex(EmbeddingError, pattern):
            self.read(self.other)

    def test_a_set_measured_for_this_model_is_accepted_unchanged(self):
        self.report(also_fits={"other-model": self.fits})
        self.assertEqual(self.read(self.other), self.read())

    def test_a_set_not_measured_for_this_model_is_refused(self):
        with self.assertRaisesRegex(EmbeddingError, "chunker.*other-model"):
            self.read(self.other)
        self.report(also_fits={"third-model": self.fits})
        with self.assertRaisesRegex(EmbeddingError, "chunker.*other-model"):
            self.read(self.other)

    def test_a_set_measured_with_another_tokenizer_or_limit_is_refused(self):
        self.refuses_other("tokenizer", tokenizer_sha256="0" * 64)
        self.refuses_other("limit", max_tokens=8192)

    def test_a_wrong_measurement_is_refused(self):
        self.refuses_other("largest", largest=self.fits["largest"] + 1)

    def test_an_older_chunker_is_refused_in_a_shared_set_too(self):
        def change(chunks):
            for chunk in chunks:
                chunk["chunker"] = chunk["chunker"].replace("pdf-v2", "pdf-v1")
        self.rewrite(change)
        self.refuses_other("chunker.*pdf-v1")


class TextVariantTest(ChunkRunCase):
    """read_chunks() counts the text that will really be embedded, header included."""

    def read(self, profile=None, variant="full"):
        return read_chunks(self.run, profile or self.profile, os.path.join(self.model_dir, "tokenizer.json"), variant)

    def test_a_header_over_the_limit_is_refused(self):
        longest = max(chunk["n_tokens"] for chunk in self.read())
        with self.assertRaisesRegex(EmbeddingError, "with its header, over the limit"):
            self.read(dataclasses.replace(self.profile, max_tokens=longest))

    def test_a_second_header_is_refused(self):
        def change(chunks):
            chunks[0]["context"] = "Science"
        self.rewrite(change)
        self.refuses("already has a context")
        self.assertEqual(len(self.read(variant="text")), 3)


class OnnxEmbeddingsTest(unittest.TestCase):
    def setUp(self):
        self.model_dir, self.profile = toy_model(temp_dir(self))
        self.session = FakeSession()
        self.model = self.make(self.session)

    def make(self, session, **changes):
        tokenizer = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))
        return OnnxEmbeddings(session, tokenizer, dataclasses.replace(self.profile, **changes))

    def test_is_a_langchain_embeddings(self):
        self.assertIsInstance(self.model, Embeddings)

    def test_vectors_have_the_right_shape_and_length(self):
        vectors = np.array(self.model.embed_documents(["One two.", "Three."]))
        self.assertEqual(vectors.shape, (2, DIMS))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)

    def test_value_is_the_normalized_mean_of_all_token_rows(self):
        tokenizer = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))
        ids = tokenizer.encode("passage: One two.").ids
        hidden = FakeSession().run(None, {"input_ids": np.array([ids])})[0][0]
        mean = hidden.mean(axis=0)
        np.testing.assert_allclose(self.model.embed_documents(["One two."])[0], mean / np.linalg.norm(mean), atol=1e-6)

    def test_cls_pooling_is_the_normalized_first_token_row(self):
        tokenizer = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))
        ids = tokenizer.encode("passage: One two.").ids
        first = FakeSession().run(None, {"input_ids": np.array([ids])})[0][0][0]
        vector = self.make(FakeSession(), pooling=CLS).embed_documents(["One two."])[0]
        np.testing.assert_allclose(vector, first / np.linalg.norm(first), atol=1e-6)
        self.assertFalse(np.allclose(vector, self.model.embed_documents(["One two."])[0]))  # differs from the mean

    def test_order_and_batching_do_not_change_a_vector(self):
        texts = ["A b c.", "D.", "E f."]
        together = self.model.embed_documents(texts)
        self.assertEqual(together, [self.model.embed_documents([text])[0] for text in texts])
        self.assertEqual(together[::-1], self.model.embed_documents(texts[::-1]))
        self.assertTrue(all(shape[0] == 1 for shape, _ in self.session.seen))  # one text per call

    def token_rows(self, call):
        self.session.seen.clear()
        call()
        return [shape[1] for shape, _ in self.session.seen]

    def test_passage_and_query_prefixes_are_different(self):
        # The toy tokenizer knows no words, so prefixes of different lengths show which one was used.
        model = self.make(self.session, passage_prefix="p p p ", query_prefix="q ")
        self.assertEqual(self.token_rows(lambda: model.embed_documents(["x"])), [6])
        self.assertEqual(self.token_rows(lambda: model.embed_query("x")), [4])

    def test_newlines_are_embedded_as_spaces(self):
        seen, real = [], Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))

        class Spy:
            no_truncation = no_padding = staticmethod(lambda: None)

            @staticmethod
            def encode(text):
                seen.append(text)
                return real.encode(text)
        model = OnnxEmbeddings(self.session, Spy(), self.profile)
        model.embed_documents(["a\nb"])
        model.embed_query("a\nb")
        self.assertEqual(seen, ["passage: a b", "query: a b"])

    def test_a_title_slot_replaces_the_plain_prefix(self):
        profile = dataclasses.replace(self.profile, passage_prefix="title: none | text: ",
                                      title_prefix="title: {title} | text: ")
        chunk = {"text": "Genes.", "title": "Heredity"}
        model = OnnxEmbeddings(self.session, self.model._tokenizer, profile)
        by_hand = self.make(self.session, passage_prefix="title: Heredity | text: ").embed_documents(["Genes."])
        self.assertEqual(embed_chunks(model, [chunk], profile, "title"), by_hand)
        self.assertEqual(embed_chunks(model, [chunk], profile, "text"), model.embed_documents(["Genes."]))

    def test_blank_text_is_refused(self):
        for text in ("", "  \n"):
            with self.assertRaisesRegex(EmbeddingError, "blank"):
                self.model.embed_documents(["ok", text])
            with self.assertRaisesRegex(EmbeddingError, "blank"):
                self.model.embed_query(text)

    def test_text_over_the_limit_is_refused_not_cut(self):
        model = self.make(self.session, max_tokens=8, passage_prefix="", query_prefix="")
        model.embed_documents(["w " * 6])
        with self.assertRaisesRegex(EmbeddingError, "over the limit 8"):
            model.embed_documents(["w " * 7])
        with self.assertRaisesRegex(EmbeddingError, "over the limit 8"):
            model.embed_query("w " * 7)

    def test_tokenizer_truncation_and_padding_are_switched_off(self):
        tokenizer = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))
        tokenizer.enable_truncation(6)
        tokenizer.enable_padding(length=6)
        model = OnnxEmbeddings(self.session, tokenizer, dataclasses.replace(self.profile, passage_prefix=""))
        self.assertEqual(self.token_rows(lambda: model.embed_documents(["a", "a b c d e f"])), [3, 8])

    def test_empty_list(self):
        self.assertEqual(self.model.embed_documents([]), [])

    def test_model_without_token_type_ids(self):
        session = FakeSession()
        session.get_inputs = lambda: [type("I", (), {"name": n}) for n in ("input_ids", "attention_mask")]
        self.make(session).embed_query("x")
        self.assertEqual(session.seen[0][1], ["attention_mask", "input_ids"])

    def test_zero_vector_from_the_model_is_refused(self):
        with self.assertRaisesRegex(EmbeddingError, "zero|finite"):
            self.make(FakeSession(lambda hidden: hidden * 0)).embed_documents(["x"])

    def test_a_models_own_sentence_embedding_is_used_and_normalized(self):
        session = SentenceSession()
        vector = self.make(session, pooling=SENTENCE).embed_query("Genes carry traits.")
        expected = SentenceSession.VECTOR / np.linalg.norm(SentenceSession.VECTOR)
        np.testing.assert_allclose(vector, expected, rtol=1e-6)
        self.assertEqual(session.asked, [["sentence_embedding"]])  # not the token rows, not mean-pooled

    def test_empty_media_inputs_get_zero_rows(self):
        # EmbeddingGemma 2's ONNX graph also takes image, video and audio features; a text-only call gives none.
        session = SentenceSession(media=True)
        self.make(session, pooling=SENTENCE).embed_documents(["x"])
        feed = session.feeds[0]
        for name in ("image_features", "video_features", "audio_features"):
            self.assertEqual((feed[name].shape, feed[name].dtype), ((0, 512), np.float32))
        self.assertNotIn("token_type_ids", feed)

    def test_load_embeddings_opens_the_profiles_model_file(self):
        folder = os.path.join(temp_dir(self), "m")
        os.makedirs(os.path.join(folder, "onnx"))
        for name in ("onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data"):
            with open(os.path.join(folder, name), "wb") as handle:
                handle.write(name.encode())
        with open(os.path.join(self.model_dir, "tokenizer.json"), "rb") as src, \
                open(os.path.join(folder, "tokenizer.json"), "wb") as dst:
            dst.write(src.read())
        names = ("onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data", "tokenizer.json")
        profile = dataclasses.replace(PROFILES["harrier-270m-int8"],
                                      files={n: sha256_file(os.path.join(folder, n)) for n in names})
        with mock.patch.object(chunk_embeddings, "open_session", return_value=SentenceSession()) as opened:
            load_embeddings(profile, folder)
        self.assertEqual(opened.call_args.args[0], os.path.join(folder, "onnx/model_quantized.onnx"))


class SentenceSession:
    """An ONNX session whose model returns its own pooled vector as "sentence_embedding" (harrier, EmbeddingGemma 2)."""

    VECTOR = np.arange(1, DIMS + 1, dtype=np.float32)

    def __init__(self, media: bool = False):
        self.media, self.asked, self.feeds = media, [], []

    def get_inputs(self):
        names = [("input_ids", ["b", "s"]), ("attention_mask", ["b", "s"])]
        if self.media:
            names += [(f"{kind}_features", [f"num_{kind}_tokens", 512]) for kind in ("image", "video", "audio")]
        return [type("Input", (), {"name": name, "shape": shape}) for name, shape in names]

    def get_outputs(self):
        return [type("Output", (), {"name": name}) for name in ("last_hidden_state", "sentence_embedding")]

    def run(self, names, feed):
        self.asked.append(names)
        self.feeds.append(feed)
        return [self.VECTOR[None, :].copy()]


def write_static_model(folder, rows, dtype="I8", shape=None):
    """Writes a model2vec-style model.safetensors: one tensor "embeddings", one row per token id."""
    matrix = np.asarray(rows, dtype=np.int8)
    header = json.dumps({"embeddings": {"dtype": dtype, "shape": list(shape or matrix.shape),
                                        "data_offsets": [0, matrix.nbytes]}}).encode()
    with open(os.path.join(folder, "model.safetensors"), "wb") as handle:
        handle.write(len(header).to_bytes(8, "little") + header + matrix.tobytes())


class StaticEmbeddingsTest(unittest.TestCase):
    """potion (model2vec): the vector is the mean of the token rows, scaled to length 1. No transformer runs."""

    # Token ids: [UNK] 0, genes 1, carry 2, traits 3. Row 0 is non-zero so a kept [UNK] would show in the result.
    ROWS = [[9, 9, 9, 9], [3, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, -5]]

    def setUp(self):
        self.folder = temp_dir(self)
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "genes": 1, "carry": 2, "traits": 3}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing(single="[UNK] $A [UNK]", special_tokens=[("[UNK]", 0)])
        tokenizer.save(os.path.join(self.folder, "tokenizer.json"))
        write_static_model(self.folder, self.ROWS)
        self.profile = self.pin(dataclasses.replace(PROFILES["potion-ml-128m-int8"], dims=4, max_tokens=3))

    def pin(self, profile):
        return dataclasses.replace(profile, files={name: sha256_file(os.path.join(self.folder, name))
                                                   for name in ("model.safetensors", "tokenizer.json")})

    def make(self):
        return load_embeddings(self.profile, self.folder)

    def test_load_embeddings_gives_a_static_langchain_embeddings(self):
        model = self.make()
        self.assertIsInstance(model, StaticEmbeddings)
        self.assertIsInstance(model, Embeddings)

    def test_value_is_the_normalized_mean_of_the_token_rows_without_special_tokens(self):
        # The post-processor would add [UNK] at both ends; model2vec encodes without special tokens.
        np.testing.assert_allclose(self.make().embed_query("genes carry"), np.array([3, 4, 0, 0]) / 5, rtol=1e-6)

    def test_unknown_tokens_are_dropped_as_model2vec_does(self):
        np.testing.assert_allclose(self.make().embed_query("genes zebra"), [1, 0, 0, 0], rtol=1e-6)

    def test_text_of_only_unknown_tokens_is_refused(self):
        with self.assertRaisesRegex(EmbeddingError, "no known token"):
            self.make().embed_documents(["zebra okapi"])

    def test_blank_text_is_refused(self):
        with self.assertRaisesRegex(EmbeddingError, "blank"):
            self.make().embed_query("  ")

    def test_text_over_the_limit_is_refused_not_cut(self):
        with self.assertRaisesRegex(EmbeddingError, "4 tokens, over the limit 3"):
            self.make().embed_query("genes carry traits genes")

    def test_vectors_do_not_depend_on_their_neighbours_or_on_newlines(self):
        model = self.make()
        self.assertEqual(model.embed_documents(["genes", "traits\ncarry"])[1], model.embed_query("traits carry"))

    def test_passage_and_query_prefixes_are_applied(self):
        profile = dataclasses.replace(self.profile, passage_prefix="genes ", query_prefix="traits ")
        model = load_embeddings(profile, self.folder)
        np.testing.assert_allclose(model.embed_documents(["carry"])[0], np.array([3, 4, 0, 0]) / 5, rtol=1e-6)
        np.testing.assert_allclose(model.embed_query("carry"), np.array([0, 4, 0, -5]) / np.sqrt(41), rtol=1e-6)

    def test_unknown_token_of_a_unigram_tokenizer_is_found(self):
        # potion's tokenizer is Unigram, which names its unknown token by id ("unk_id"), not by text.
        unigram = Tokenizer(models.Unigram([("<pad>", 0.0), ("[UNK]", 0.0), ("a", -1.0)], unk_id=1))
        self.assertEqual(chunk_embeddings.unknown_token_id(unigram), 1)
        self.assertEqual(chunk_embeddings.unknown_token_id(Tokenizer.from_file(
            os.path.join(self.folder, "tokenizer.json"))), 0)

    def test_a_matrix_of_the_wrong_type_or_size_is_refused(self):
        for dtype, shape, problem in (("F32", None, "I8"), ("I8", [4, 5], "dims"), ("I8", [3, 4], "rows")):
            with self.subTest(problem):
                write_static_model(self.folder, self.ROWS, dtype=dtype, shape=shape)
                with self.assertRaisesRegex(ValueError, problem):
                    load_embeddings(self.pin(self.profile), self.folder)


class CheckVectorsTest(unittest.TestCase):
    def setUp(self):
        vectors = np.random.default_rng(0).standard_normal((3, DIMS)).astype(np.float32)
        self.vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).tolist()
        self.profile = PROFILES["e5-small"]

    def test_good_vectors_come_back_as_float32(self):
        out = check_vectors(self.vectors, 3, self.profile)
        self.assertEqual((out.dtype, out.shape), (np.dtype("<f4"), (3, DIMS)))

    def test_bad_vectors_are_refused(self):
        cases = {"count": self.vectors[:2], "dimension": [v[:100] for v in self.vectors],
                 "ragged": [self.vectors[0], self.vectors[1][:5], self.vectors[2]],
                 "nan": [[float("nan")] * DIMS] + self.vectors[1:], "inf": [[float("inf")] * DIMS] + self.vectors[1:],
                 "zero": [[0.0] * DIMS] + self.vectors[1:], "length": [[2 * x for x in self.vectors[0]]] + self.vectors[1:],
                 "none": []}
        for name, vectors in cases.items():
            reason = {"nan": "not finite", "inf": "not finite", "zero": "length", "length": "length",
                      "ragged": "differ in size"}.get(name, "shape")
            with self.subTest(name), self.assertRaisesRegex(EmbeddingError, reason):
                check_vectors(vectors, 3, self.profile)
