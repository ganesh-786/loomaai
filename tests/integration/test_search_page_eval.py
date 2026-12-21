"""Integration test: the real Search page, with every model, against the evaluation Qdrant (read-only).

What: runs appai/pages/02_Search.py with Streamlit's AppTest, the real model files and a real Qdrant, with
SEARCH_SHOW_CANDIDATES=1. For each ready model it picks the model, asks one heredity question and checks that the
ranked list holds both videos and PDFs, with no error (on 2026-12-03 every model got a video collection; the
candidates' come from the rebuilt video input, data/ingest/2026-12-03_video-rebuilt-from-ashok-snapshot). It sets
"Max results" to 100 so the one ranked list (feat/p5-15-search-demo-ux) keeps every result above the cutoff, as the
two columns of 10 each did before; kinds are counted by the card icon. For a candidate it also checks the
"no minimum score" note and the 0.00 box.
It prints each model's load time, video and PDF counts, first card and the process memory (VmRSS) after the search, so the
one-model limit (ModelSlot in the page) can be seen. These are dev-machine numbers, not Box numbers.
Gate (fixed 2026-12-03, before the run): all five models in one process under a 3 GB container memory cap
(docker run --memory 3g --memory-swap 3g), with no OOM kill and at least one PDF result each.
Why: the unit tests (tests/pages/test_search_page.py) use fakes. This one shows the candidates really load and
search their own collections (docs/search-ui.md, "Candidate models").
How: needs INTEGRATION=1, SEARCH_IT_QDRANT_URL (the evaluation Qdrant, such as http://looma-qdrant-eval:6333 on
loomanet) and SEARCH_MODELS_DIR (one folder per model). Run in the loomaai image with HF_HUB_OFFLINE=1:
    python -m unittest -v tests.integration.test_search_page_eval
SEARCH_IT_MODELS (space-separated) limits the models; default: every model the page offers.
Side effects: reads Qdrant and the model files. Writes nothing. No network beyond Qdrant.
"""

import os
import sys
import time
import unittest

ENABLED = os.environ.get("INTEGRATION") == "1" and "SEARCH_IT_QDRANT_URL" in os.environ \
    and "SEARCH_MODELS_DIR" in os.environ
QUESTION = "What is heredity?"  # golden K-type question; every model put chapter 10S04 first (2026-12-02 run)
TIMEOUT = 600  # seconds per page run: bge-m3 loads 2.27 GB of weights
APPAI = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "appai"))
PAGE = os.path.join(APPAI, "pages", "02_Search.py")


def vm_rss_mib() -> float:
    """Resident memory of this process now, in MiB (Linux /proc). It falls when an unloaded model is freed."""
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    raise OSError("VmRSS not found in /proc/self/status")


@unittest.skipUnless(ENABLED, "needs INTEGRATION=1, SEARCH_IT_QDRANT_URL and SEARCH_MODELS_DIR")
class SearchPageEvalQdrantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, APPAI)  # the page imports common.*
        os.environ["QDRANT_URL"] = os.environ["SEARCH_IT_QDRANT_URL"]
        os.environ["SEARCH_SHOW_CANDIDATES"] = "1"
        os.environ.setdefault("CONTENT_BASE_URL", "https://looma.website/content")  # links only; never fetched

    def test_every_offered_model_finds_pdfs(self):
        from streamlit.testing.v1 import AppTest
        from common.embedding_profiles import PROFILES

        page = AppTest.from_file(PAGE, default_timeout=TIMEOUT).run()
        self.assertFalse(page.error, [error.value for error in page.error])
        offered = page.radio(key="model").options
        wanted = os.environ.get("SEARCH_IT_MODELS", "").split() or list(PROFILES)
        print(f"\noffered: {offered}")
        page.number_input(key="max_items").set_value(100)
        page.text_input(key="question").input(QUESTION)
        checked = []
        for name in wanted:
            label = f"{name} (candidate)" if PROFILES[name].min_score is None else name
            if label not in offered:
                self.fail(f"{name} is not offered: its files or its collection are missing")
            with self.subTest(model=name):
                started = time.perf_counter()
                page.radio(key="model").set_value(name).run()
                seconds = time.perf_counter() - started
                self.assertFalse(page.exception, [error.value for error in page.exception])
                self.assertFalse(page.error, [error.value for error in page.error])
                # Card titles look like "**1. 📄 Heredity**"; the icon says the kind.
                cards = [block.value for block in page.markdown
                         if block.value.startswith("**") and block.value[2:3].isdigit()]
                counts = {kind: sum(icon in card.split(" ", 2)[1] for card in cards)
                          for kind, icon in (("Videos", "🎬"), ("PDFs", "📄"))}
                for kind, count in counts.items():
                    self.assertGreater(count, 0, f"{name}: no {kind} result for {QUESTION!r}")
                first_card = cards[0]  # the best result of either kind
                if PROFILES[name].min_score is None:
                    self.assertEqual(page.number_input(key=f"min_score-{name}").value, 0.0)
                    self.assertTrue(any("no minimum score" in note.value for note in page.warning))
                print(f"{name}: {seconds:.1f} s, videos {counts['Videos']}, PDFs {counts['PDFs']}, "
                      f"first card {first_card}, VmRSS {vm_rss_mib():.0f} MiB "
                      "(not Box numbers)")
                checked.append(name)
        self.assertEqual(checked, wanted)


if __name__ == "__main__":
    unittest.main()
