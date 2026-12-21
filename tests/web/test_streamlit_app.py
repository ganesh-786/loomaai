"""Unit tests for appai/web/streamlit_app.py, the entry point of the public Search demo, and its requirements file.

What: checks that the entry always runs the Search page in cloud mode; takes QDRANT_URL, QDRANT_API_KEY and
CONTENT_BASE_URL from the environment or else from Streamlit secrets; stops with a clear message, before any Qdrant
client is made, when a required setting is missing; and needs no model folder. Also checks
appai/web/requirements.txt: every package pinned, qdrant-client at the version with cloud inference, and none of the
local model runtimes (torch, onnxruntime, sentence-transformers, transformers).
Why: the public demo (feat/p5-17-public-search-demo) runs on Streamlit Community Cloud, about 1 GB of RAM, where the
470 MB model and torch don't fit (measured 2026-12-07: the page with e5-small loaded, 1,179 MiB). A forgotten secret
must say so, not fall back to localhost and look like an outage.
How: python -m unittest tests.web.test_streamlit_app (needs streamlit; run in the loomaai image, see docs/testing.md)
Inputs: the fake Qdrant client and fake retrievers of tests/pages/test_search_page.py. No Qdrant, no network.
Side effects: environment variables, restored after each test.
"""

import importlib.util
import os
import re
import unittest
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.pages.test_search_page import APPAI, TIMEOUT, FakeQdrant, FakeRetriever

ENTRY = os.path.join(os.path.abspath(APPAI), "web", "streamlit_app.py")
REQUIREMENTS = os.path.join(os.path.abspath(APPAI), "web", "requirements.txt")
SETTINGS = ("SEARCH_INFERENCE", "SEARCH_MODELS_DIR", "SEARCH_PROFILE", "SEARCH_SHOW_CANDIDATES", "QDRANT_URL",
            "QDRANT_API_KEY", "CONTENT_BASE_URL")
SECRETS = {"QDRANT_URL": "https://cluster.invalid", "QDRANT_API_KEY": "read-only-test-key"}


def load_entry():
    """Imports the entry file by path (appai/web is not a package); its page runs only as __main__."""
    spec = importlib.util.spec_from_file_location("streamlit_app_under_test", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ApplySettingsTest(unittest.TestCase):
    def setUp(self):
        self.entry = load_entry()

    def test_cloud_mode_is_forced_even_if_the_environment_says_local(self):
        environ = {"SEARCH_INFERENCE": "local", **SECRETS}
        self.assertEqual(self.entry.apply_settings({}, environ), [])
        self.assertEqual(environ["SEARCH_INFERENCE"], "cloud")

    def test_settings_come_from_the_secrets_when_the_environment_has_none(self):
        environ = {}
        secrets = {**SECRETS, "CONTENT_BASE_URL": "https://looma.website/content"}
        self.assertEqual(self.entry.apply_settings(secrets, environ), [])
        for name, value in secrets.items():
            self.assertEqual(environ[name], value)

    def test_the_environment_wins_over_the_secrets(self):
        environ = {"QDRANT_URL": "https://from-env.invalid", "QDRANT_API_KEY": "env-key"}
        self.entry.apply_settings(SECRETS, environ)
        self.assertEqual((environ["QDRANT_URL"], environ["QDRANT_API_KEY"]), ("https://from-env.invalid", "env-key"))

    def test_pasted_values_are_trimmed(self):
        # A key copied from a web page often ends in a newline; Qdrant would then refuse it as a wrong key.
        environ = {}
        self.entry.apply_settings({"QDRANT_URL": " https://cluster.invalid\n", "QDRANT_API_KEY": "key\n"}, environ)
        self.assertEqual((environ["QDRANT_URL"], environ["QDRANT_API_KEY"]), ("https://cluster.invalid", "key"))

    def test_missing_or_empty_required_settings_are_reported(self):
        self.assertEqual(self.entry.apply_settings({"QDRANT_API_KEY": "  "}, {}), ["QDRANT_URL", "QDRANT_API_KEY"])

    def test_the_content_address_is_optional(self):
        environ = {}
        self.assertEqual(self.entry.apply_settings(SECRETS, environ), [])
        self.assertNotIn("CONTENT_BASE_URL", environ)  # the page then uses looma.website

    def test_no_secrets_file_means_no_secrets_and_no_streamlit_error_box(self):
        # A local run with environment variables has no secrets.toml. Reading st.secrets then draws Streamlit's own
        # "No secrets found" box before raising (streamlit 1.41.1 runtime/secrets.py, _parse), so the entry asks first.
        secrets = mock.MagicMock()
        secrets.load_if_toml_exists.return_value = False
        secrets.keys.side_effect = secrets.__iter__.side_effect = AssertionError("read st.secrets without a file")
        with mock.patch.object(self.entry.st, "secrets", secrets):
            self.assertEqual(self.entry.read_secrets(), {})


class EntryPageTest(unittest.TestCase):
    """Runs the entry file with AppTest, so the real page runs through it."""

    def setUp(self):
        st.cache_resource.clear()
        st.cache_data.clear()
        self.addCleanup(st.cache_resource.clear)
        self.addCleanup(st.cache_data.clear)
        FakeQdrant.list_error = FakeQdrant.count_error = None
        FakeQdrant.made = []
        self.addCleanup(setattr, FakeQdrant, "made", [])
        environ = mock.patch.dict(os.environ)  # restores every variable the entry sets
        environ.start()
        self.addCleanup(environ.stop)
        for name in SETTINGS:
            os.environ.pop(name, None)
        self.searches, self.builds = [], []
        for target, fake in (("qdrant_client.QdrantClient", FakeQdrant),
                             ("common.retrieval.build_retrievers", self.fake_build)):
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_build(self, client, source_types, profile, model_dir, min_score=None, **limits):
        self.builds.append({"profile": profile.name, "model_dir": model_dir, "inference": limits.get("inference")})
        return {kind: FakeRetriever(kind, self.searches, {}) for kind in source_types}

    def run_entry(self, secrets: dict | None = None) -> AppTest:
        app = AppTest.from_file(ENTRY, default_timeout=TIMEOUT)
        for name, value in (secrets or {}).items():
            app.secrets[name] = value
        app.run()
        self.assertFalse(app.exception, [error.value for error in app.exception])
        return app

    def test_missing_secrets_stop_the_page_before_any_client_is_made(self):
        app = self.run_entry()
        self.assertEqual(len(app.error), 1)
        self.assertIn("QDRANT_URL", app.error[0].value)
        self.assertIn("QDRANT_API_KEY", app.error[0].value)
        self.assertEqual(FakeQdrant.made, [])

    def test_with_its_secrets_the_page_runs_in_cloud_mode_without_a_model_folder(self):
        app = self.run_entry(SECRETS)
        self.assertFalse(app.error, [error.value for error in app.error])
        self.assertEqual(FakeQdrant.made[0], {"url": "https://cluster.invalid", "api_key": "read-only-test-key",
                                              "timeout": 60, "cloud_inference": True})
        self.assertEqual(app.radio(key="model").options, ["e5-small"])
        app.text_input(key="question").input("what is heredity").run()
        self.assertFalse(app.exception, [error.value for error in app.exception])
        self.assertEqual(self.builds, [{"profile": "e5-small", "model_dir": None, "inference": "cloud"}])
        self.assertEqual(len(self.searches), 2)  # PDFs and videos

    def test_a_local_setting_in_the_deploy_cannot_switch_off_cloud_mode(self):
        os.environ["SEARCH_INFERENCE"] = "local"
        self.run_entry(SECRETS)
        self.assertTrue(FakeQdrant.made[0].get("cloud_inference"))


class RequirementsTest(unittest.TestCase):
    """Streamlit Community Cloud installs the requirements file next to the entry file first."""

    def setUp(self):
        with open(REQUIREMENTS, encoding="utf-8") as handle:
            lines = [line.split("#")[0].strip() for line in handle]
        self.pins = dict(line.split("==", 1) for line in lines if line)
        self.unpinned = [line for line in lines if line and not re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[\w.]+", line)]

    def test_every_package_is_pinned_to_one_version(self):
        self.assertEqual(self.unpinned, [])

    def test_qdrant_client_is_the_version_with_cloud_inference(self):
        self.assertEqual(self.pins.get("qdrant-client"), "1.20.0")

    def test_no_local_model_runtime_is_installed(self):
        runtimes = {"torch", "onnxruntime", "sentence-transformers", "transformers"}
        self.assertEqual(runtimes & {name.lower() for name in self.pins}, set())


if __name__ == "__main__":
    unittest.main()
