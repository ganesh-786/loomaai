"""Unit tests for appai/web_gemma/streamlit_app.py, the entry of the EmbeddingGemma 2 Search demo (app #2).

What: checks that the entry
- runs the Search page in local mode (the question is embedded in the app) with EmbeddingGemma 2 int8 as the only
  model, whatever the environment says, and in public mode (question box capped, no addresses in errors); the model
  is offered as a measured model with its cutoff 0.72, not as a "(candidate)";
- takes QDRANT_URL, QDRANT_API_KEY and CONTENT_BASE_URL from the environment or else from Streamlit secrets, and stops
  with a clear message before any Qdrant client is made or any file is downloaded when a required one is missing;
- downloads the model's pinned files at the pinned revision, only those missing or different, checks every file's
  sha256, removes a file that doesn't match, and stops with a clear message when the download fails;
- (gate G4 of docs/experiments/2026-12-09-demo-embeddinggemma.md) never names a Qdrant collection other than
  EmbeddingGemma 2's two, even when the cluster holds the live demo's e5-small collections and their model files
  are present;
and that appai/web_gemma/requirements.txt pins every package, adds onnxruntime at the version that built the stored
vectors, and installs no torch, sentence-transformers or transformers.
Why: feat/p5-20-demo-embeddinggemma. The second public demo shares a Qdrant Cloud cluster with the live e5-small demo
(the user's decision, 2026-12-09), so it must stay inside its own collections; and Qdrant Cloud can't embed questions
for this model, so the app must fetch the exact model files that built the stored vectors.
How: python -m unittest tests.web.test_streamlit_app_gemma (needs streamlit; run in the loomaai image, see
docs/testing.md)
Inputs: small fake model files in a temporary folder, a fake download function, and fake Qdrant clients. No Qdrant,
no network, no real model.
Side effects: temporary folders and environment variables, restored after each test.
"""

import dataclasses
import hashlib
import importlib.util
import os
import re
import unittest
from types import SimpleNamespace
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.pages.test_search_page import APPAI, TIMEOUT, FakeQdrant, FakeRetriever
from tests.support import temp_dir

import common.retrieval  # noqa: E402,F401  (APPAI is on sys.path through tests.pages.test_search_page)
from common.chunk_index import collection_name  # noqa: E402
from common.embedding_profiles import PROFILES  # noqa: E402

ENTRY = os.path.join(os.path.abspath(APPAI), "web_gemma", "streamlit_app.py")
REQUIREMENTS = os.path.join(os.path.abspath(APPAI), "web_gemma", "requirements.txt")
DEMO_REQUIREMENTS = os.path.join(os.path.abspath(APPAI), "web", "requirements.txt")
MODEL = "embeddinggemma-2-int8"
GEMMA_COLLECTIONS = {collection_name(kind, PROFILES[MODEL]) for kind in ("pdf", "video")}
SETTINGS = ("SEARCH_INFERENCE", "SEARCH_MODELS_DIR", "SEARCH_PROFILE", "SEARCH_SHOW_CANDIDATES",
            "SEARCH_ALLOWED_PROFILES", "SEARCH_PUBLIC", "QDRANT_URL", "QDRANT_API_KEY", "CONTENT_BASE_URL")
SECRETS = {"QDRANT_URL": "https://cluster.invalid", "QDRANT_API_KEY": "read-only-test-key"}
# Small stand-ins for the pinned files: their real hashes are of 300 MB downloads.
FAKE_FILES = {"onnx/model_quantized.onnx": b"graph", "onnx/model_quantized.onnx_data": b"weights",
              "tokenizer.json": b"tokenizer"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_profile():
    """EmbeddingGemma 2's profile (same repo, revision and collections) pinned to the small stand-in files."""
    return dataclasses.replace(PROFILES[MODEL], files={path: sha256(data) for path, data in FAKE_FILES.items()})


def write_files(folder: str, files: dict[str, bytes]) -> None:
    for path, data in files.items():
        full = os.path.join(folder, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as handle:
            handle.write(data)


def load_entry():
    """Imports the entry file by path (appai/web_gemma is not a package); its page runs only as __main__."""
    spec = importlib.util.spec_from_file_location("streamlit_app_gemma_under_test", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeDownload:
    """Stands in for huggingface_hub.hf_hub_download: records each call and writes the given bytes, or raises."""

    def __init__(self, files: dict[str, bytes] | None = None, error: Exception | None = None):
        self.files, self.error, self.calls = dict(FAKE_FILES if files is None else files), error, []

    def __call__(self, repo_id, filename, revision, local_dir, **kwargs):
        self.calls.append({"repo_id": repo_id, "filename": filename, "revision": revision, "local_dir": local_dir})
        if self.error:
            raise self.error
        if filename in self.files:
            write_files(local_dir, {filename: self.files[filename]})
        return os.path.join(local_dir, filename)


class ApplySettingsTest(unittest.TestCase):
    def setUp(self):
        self.entry = load_entry()

    def test_local_public_mode_with_embeddinggemma_only_is_forced_whatever_the_environment_says(self):
        environ = {"SEARCH_INFERENCE": "cloud", "SEARCH_PROFILE": "e5-small", "SEARCH_ALLOWED_PROFILES": "e5-small",
                   "SEARCH_PUBLIC": "0", **SECRETS}
        self.assertEqual(self.entry.apply_settings({}, environ), [])
        self.assertEqual((environ["SEARCH_INFERENCE"], environ["SEARCH_PROFILE"], environ["SEARCH_ALLOWED_PROFILES"],
                          environ["SEARCH_PUBLIC"]), ("local", MODEL, MODEL, "1"))

    def test_the_candidate_switch_is_left_alone_because_the_model_has_a_measured_cutoff(self):
        environ = dict(SECRETS)
        self.entry.apply_settings({}, environ)
        self.assertNotIn("SEARCH_SHOW_CANDIDATES", environ)

    def test_the_models_folder_defaults_to_a_cache_folder_and_the_environment_can_move_it(self):
        environ = dict(SECRETS)
        self.entry.apply_settings({}, environ)
        self.assertEqual(environ["SEARCH_MODELS_DIR"], self.entry.DEFAULT_MODELS_DIR)
        environ = {**SECRETS, "SEARCH_MODELS_DIR": "/data/models"}
        self.entry.apply_settings({}, environ)
        self.assertEqual(environ["SEARCH_MODELS_DIR"], "/data/models")

    def test_settings_come_from_the_secrets_when_the_environment_has_none(self):
        environ = {}
        secrets = {**SECRETS, "CONTENT_BASE_URL": "https://looma.website/content"}
        self.assertEqual(self.entry.apply_settings(secrets, environ), [])
        for name, value in secrets.items():
            self.assertEqual(environ[name], value)

    def test_the_environment_wins_over_the_secrets_and_pasted_values_are_trimmed(self):
        environ = {"QDRANT_URL": " https://from-env.invalid\n"}
        self.entry.apply_settings({**SECRETS, "QDRANT_API_KEY": "key\n"}, environ)
        self.assertEqual((environ["QDRANT_URL"], environ["QDRANT_API_KEY"]), ("https://from-env.invalid", "key"))

    def test_missing_or_empty_required_settings_are_reported(self):
        self.assertEqual(self.entry.apply_settings({"QDRANT_API_KEY": "  "}, {}), ["QDRANT_URL", "QDRANT_API_KEY"])


class FetchModelTest(unittest.TestCase):
    def setUp(self):
        self.entry, self.profile, self.models_dir = load_entry(), fake_profile(), temp_dir(self)
        self.folder = os.path.join(self.models_dir, MODEL)

    def test_missing_files_are_downloaded_at_the_pinned_revision_and_checked(self):
        download = FakeDownload()
        self.assertEqual(self.entry.fetch_model(self.profile, self.models_dir, download), self.folder)
        self.assertEqual(sorted(call["filename"] for call in download.calls), sorted(FAKE_FILES))
        for call in download.calls:
            self.assertEqual((call["repo_id"], call["revision"], call["local_dir"]),
                             (self.profile.repo, self.profile.revision, self.folder))

    def test_files_already_there_with_the_right_hash_are_not_downloaded_again(self):
        write_files(self.folder, FAKE_FILES)
        download = FakeDownload()
        self.entry.fetch_model(self.profile, self.models_dir, download)
        self.assertEqual(download.calls, [])

    def test_a_file_already_there_with_another_hash_is_downloaded_again(self):
        write_files(self.folder, {**FAKE_FILES, "tokenizer.json": b"an older tokenizer"})
        download = FakeDownload()
        self.entry.fetch_model(self.profile, self.models_dir, download)
        self.assertEqual([call["filename"] for call in download.calls], ["tokenizer.json"])

    def test_a_failed_download_raises_a_clear_error(self):
        with self.assertRaises(self.entry.ModelDownloadError) as caught:
            self.entry.fetch_model(self.profile, self.models_dir, FakeDownload(error=OSError("connection reset")))
        self.assertIn("onnx/model_quantized.onnx", str(caught.exception))

    def test_a_downloaded_file_that_does_not_match_its_hash_is_removed_and_refused(self):
        download = FakeDownload({**FAKE_FILES, "tokenizer.json": b"something else"})
        with self.assertRaises(self.entry.ModelDownloadError) as caught:
            self.entry.fetch_model(self.profile, self.models_dir, download)
        self.assertIn("tokenizer.json", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "tokenizer.json")))

    def test_a_download_that_writes_nothing_is_refused(self):
        with self.assertRaises(self.entry.ModelDownloadError):
            self.entry.fetch_model(self.profile, self.models_dir, FakeDownload(files={}))


class RecordingQdrant(FakeQdrant):
    """FakeQdrant (every model's collections, e5-small's included) that records each collection name it is asked
    about and answers searches with nothing."""

    asked: list[str] = []

    def collection_exists(self, name):
        RecordingQdrant.asked.append(name)
        return super().collection_exists(name)

    def count(self, collection_name, count_filter=None, exact=True):
        RecordingQdrant.asked.append(collection_name)
        return super().count(collection_name, count_filter, exact)

    def query_points_groups(self, collection_name, **kwargs):
        RecordingQdrant.asked.append(collection_name)
        return SimpleNamespace(groups=[])


class FakeEmbeddings:
    def embed_query(self, question):
        return [0.0] * PROFILES[MODEL].dims


class FakeCounter:
    max_tokens = PROFILES[MODEL].max_tokens

    def __init__(self, *args):
        pass

    def full(self, question):
        return len(question.split())


class EntryCase(unittest.TestCase):
    """Runs the entry file with AppTest, so the real page runs through it. Subclasses say what is replaced."""

    def patches(self) -> dict:
        """{target: fake} for mock.patch, besides the profile and the environment."""
        raise NotImplementedError

    def setUp(self):
        st.cache_resource.clear()
        st.cache_data.clear()
        self.addCleanup(st.cache_resource.clear)
        self.addCleanup(st.cache_data.clear)
        FakeQdrant.list_error = FakeQdrant.count_error = None
        FakeQdrant.made, RecordingQdrant.asked = [], []
        self.addCleanup(setattr, FakeQdrant, "made", [])
        self.addCleanup(setattr, FakeQdrant, "list_error", None)
        environ = mock.patch.dict(os.environ)  # restores every variable the entry sets
        environ.start()
        self.addCleanup(environ.stop)
        for name in SETTINGS:
            os.environ.pop(name, None)
        # The model folder holds EmbeddingGemma 2's (stand-in) files and e5-small's, so only the allowlist can keep
        # e5-small out of the model list.
        models_dir = temp_dir(self)
        write_files(os.path.join(models_dir, MODEL), FAKE_FILES)
        write_files(os.path.join(models_dir, "e5-small"), {path: b"" for path in PROFILES["e5-small"].files})
        os.environ["SEARCH_MODELS_DIR"] = models_dir
        self.download = FakeDownload(error=AssertionError("downloaded although the files are there"))
        self.searches, self.builds = [], []
        profile = mock.patch.dict(PROFILES, {MODEL: fake_profile()})
        profile.start()
        self.addCleanup(profile.stop)
        for target, fake in {"huggingface_hub.hf_hub_download": self.download, **self.patches()}.items():
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_entry(self, secrets: dict | None = None) -> AppTest:
        app = AppTest.from_file(ENTRY, default_timeout=TIMEOUT)
        for name, value in (secrets or {}).items():
            app.secrets[name] = value
        app.run()
        self.assertFalse(app.exception, [error.value for error in app.exception])
        return app


class EntryPageTest(EntryCase):
    """Fake retrievers: what the entry sets up and what the page offers."""

    def patches(self) -> dict:
        return {"qdrant_client.QdrantClient": FakeQdrant, "common.retrieval.build_retrievers": self.fake_build}

    def fake_build(self, client, source_types, profile, model_dir, min_score=None, **limits):
        self.builds.append({"profile": profile.name, "model_dir": model_dir,
                            "inference": limits.get("inference", "local")})
        return {kind: FakeRetriever(kind, self.searches, {}) for kind in source_types}

    def test_missing_secrets_stop_the_page_before_any_client_or_download(self):
        os.environ["SEARCH_MODELS_DIR"] = temp_dir(self)  # empty: a download would be needed
        app = self.run_entry()
        self.assertEqual(len(app.error), 1)
        self.assertIn("QDRANT_URL", app.error[0].value)
        self.assertIn("QDRANT_API_KEY", app.error[0].value)
        self.assertEqual((FakeQdrant.made, self.download.calls), ([], []))

    def test_a_failed_model_download_stops_the_page_with_a_clear_message(self):
        os.environ["SEARCH_MODELS_DIR"] = temp_dir(self)
        self.download.error = OSError("https://huggingface.co unreachable")
        app = self.run_entry(SECRETS)
        self.assertEqual(len(app.error), 1)
        self.assertIn("search model", app.error[0].value)
        self.assertEqual(FakeQdrant.made, [])

    def test_with_its_secrets_the_page_runs_locally_with_the_key_and_offers_only_embeddinggemma(self):
        app = self.run_entry(SECRETS)
        self.assertFalse(app.error, [error.value for error in app.error])
        self.assertEqual(FakeQdrant.made[0], {"url": "https://cluster.invalid", "api_key": "read-only-test-key",
                                              "timeout": 60})
        # A measured model since 2026-12-10 (min_score 0.72, docs/experiments/2026-12-10-gemma-min-score.md): not a
        # "(candidate)", no note, and its score box starts at its cutoff.
        self.assertEqual(app.radio(key="model").options, [MODEL])
        self.assertEqual(app.number_input(key=f"min_score-{MODEL}").value, 0.72)
        self.assertEqual(len(app.warning), 0)
        self.assertEqual(app.text_input(key="question").proto.max_chars, 500)
        app.text_input(key="question").input("what is heredity").run()
        self.assertFalse(app.exception, [error.value for error in app.exception])
        self.assertEqual(self.builds, [{"profile": MODEL,
                                        "model_dir": os.path.join(os.environ["SEARCH_MODELS_DIR"], MODEL),
                                        "inference": "local"}])
        self.assertEqual(len(self.searches), 2)  # PDFs and videos

    def test_errors_do_not_show_the_cluster_address(self):
        FakeQdrant.list_error = OSError("https://cluster.invalid refused")
        app = self.run_entry(SECRETS)
        self.assertEqual(len(app.error), 1)
        self.assertNotIn("cluster.invalid", app.error[0].value)


class IsolationTest(EntryCase):
    """Gate G4: the real retrievers, with only the model and its tokenizer replaced."""

    def patches(self) -> dict:
        return {"qdrant_client.QdrantClient": RecordingQdrant,
                "common.retrieval.load_embeddings": lambda profile, folder: FakeEmbeddings(),
                "common.retrieval.TokenCounter": FakeCounter}

    def test_the_app_names_no_collection_but_embeddinggemmas_two(self):
        # Every collection name the page asks Qdrant about (counts, existence, searches) must be one of
        # EmbeddingGemma 2's, although the fake cluster also holds e5-small's collections (the live demo's) and
        # e5-small's files are in the model folder.
        app = self.run_entry(SECRETS)
        for question in ("what is heredity", "वंशानुक्रम"):
            app.text_input(key="question").input(question).run()
            self.assertFalse(app.exception, [error.value for error in app.exception])
            self.assertFalse(app.error, [error.value for error in app.error])
        self.assertEqual(set(RecordingQdrant.asked), GEMMA_COLLECTIONS)


class RequirementsTest(unittest.TestCase):
    """Streamlit Community Cloud installs the requirements file next to the entry file first."""

    @staticmethod
    def pins(path: str) -> tuple[dict[str, str], list[str]]:
        with open(path, encoding="utf-8") as handle:
            lines = [line.split("#")[0].strip() for line in handle]
        pins = dict(line.split("==", 1) for line in lines if line and "==" in line)
        unpinned = [line for line in lines if line and not re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[\w.]+", line)]
        return pins, unpinned

    def setUp(self):
        self.pins_, self.unpinned = self.pins(REQUIREMENTS)

    def test_every_package_is_pinned_to_one_version(self):
        self.assertEqual(self.unpinned, [])

    def test_onnxruntime_is_the_version_that_built_the_stored_vectors(self):
        # 1.31.1: the vector runs' manifests (2026-12-09_vectors_corpus-v2-*_embeddinggemma-2-int8) and G0.
        self.assertEqual(self.pins_.get("onnxruntime"), "1.31.1")

    def test_it_is_the_live_demos_requirements_plus_onnxruntime_only(self):
        demo, _ = self.pins(DEMO_REQUIREMENTS)
        self.assertEqual({name: version for name, version in self.pins_.items() if name != "onnxruntime"}, demo)

    def test_no_torch_or_transformers_is_installed(self):
        runtimes = {"torch", "sentence-transformers", "transformers"}
        self.assertEqual(runtimes & {name.lower() for name in self.pins_}, set())


if __name__ == "__main__":
    unittest.main()
