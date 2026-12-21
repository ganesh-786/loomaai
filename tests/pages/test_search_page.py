"""Unit tests for the Search page (appai/pages/02_Search.py): the demo view, its filters and its candidate models.

What: runs the real page with Streamlit's AppTest.
- Demo view (feat/p5-15-search-demo-ux): the model, minimum score, max results and scores sit in one collapsed
  "Settings for testers" panel in a narrow column (1/4) right of the search column (3/4), which holds the question
  box and the cards; the page opens on e5-small unless SEARCH_PROFILE says otherwise. Videos and PDFs
  form one list ranked by score, cut to "Max results". Each card shows its rank, grade and the passage that matched.
  A type control searches only the chosen kind; there is no grade filter (the index is Grade 10 only), so every
  search is unfiltered. A coverage line counts what is indexed; if counting fails, search still works.
  No result gives an explanation, not an empty page. An example question fills the box and searches.
- Word check (docs/experiments/2026-12-10-gemma-min-score.md, W1/W2): a question with no letter in any script ("2+2",
  "१२३", "???", an emoji) runs no search, loads no model and asks for words; a question with a letter in any script
  is searched, and so is every question of golden set v2. EmbeddingGemma 2 int8 has the measured cutoff 0.72.
- Candidates: models under test (no measured min_score) are offered only when SEARCH_SHOW_CANDIDATES is on, are
  labelled "(candidate)", start their score box at 0.00 with a note, and search with the box's value. Measured
  models keep their cutoffs. Only one model is in memory: the old one is released before the next one loads.
- Failure paths: Qdrant unreachable, a model that fails to load, a question that can't be searched.
Why: the page is shown to Skip as the English semantic search demo; the candidates are offered for manual checks
(docs/search-ui.md). A default deploy must show no engineering controls and never hide a failure.
How: python -m unittest tests.pages.test_search_page (needs streamlit; run in the loomaai image, see docs/testing.md)
Inputs: empty model files in a temporary folder, a fake Qdrant client and fake retrievers. No model is loaded.
Side effects: temporary folders and environment variables, both restored after each test. No Qdrant, no network.
"""

import csv
import os
import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import streamlit as st
from qdrant_client.http.exceptions import ResponseHandlingException
from streamlit.testing.v1 import AppTest

from tests.support import temp_dir

# The page imports `common.*` (it runs with PYTHONPATH=appai), so the test does the same. Fakes must use these
# modules, not `appai.common.*`: the same file imported under two names gives two different NotIndexedError classes.
APPAI = os.path.join(os.path.dirname(__file__), "..", "..", "appai")
sys.path.insert(0, os.path.abspath(APPAI))
import common.retrieval  # noqa: E402  (needs the path above)
from common.chunk_index import collection_name  # noqa: E402
from common.embedding_profiles import PROFILES  # noqa: E402

PAGE = os.path.join(os.path.abspath(APPAI), "pages", "02_Search.py")
MEASURED = [name for name, profile in PROFILES.items() if profile.min_score is not None]
CANDIDATES = [name for name, profile in PROFILES.items() if profile.min_score is None]
TIMEOUT = 30  # seconds per page run; the first run imports langchain and qdrant-client
STORED = {"pdf": 21, "video": 13}  # items per kind, as on the eval Qdrant (checked 2026-12-03)


class FakeQdrant:
    """Lists the collections of every model: PDFs for all, videos for the measured ones (as on the eval Qdrant).

    Class attributes let a test make listing or counting fail, as an unreachable Qdrant would.
    """

    list_error: Exception | None = None
    count_error: Exception | None = None
    made: list[dict] = []  # the keyword arguments of each client the page made, for the cloud-mode tests

    def __init__(self, **kwargs):
        FakeQdrant.made.append(kwargs)
        names = [collection_name("pdf", profile) for profile in PROFILES.values()]
        names += [collection_name("video", PROFILES[name]) for name in MEASURED]
        self.collections = [SimpleNamespace(name=name) for name in names]

    def get_collections(self):
        if FakeQdrant.list_error:
            raise FakeQdrant.list_error
        return SimpleNamespace(collections=self.collections)

    def collection_exists(self, name):
        return name in {collection.name for collection in self.collections}

    def count(self, collection_name, count_filter=None, exact=True):
        if FakeQdrant.count_error:
            raise FakeQdrant.count_error
        return SimpleNamespace(count=STORED[collection_name.split("-")[1]])


def result(item_id: str, score: float, kind: str = "pdf", text: str = "text", **metadata):
    """One ItemResult with one chunk."""
    chunk = {"source_type": kind, "file": f"{item_id}.pdf", "title": item_id, **metadata}
    if kind == "video":
        chunk.update(fn=f"{item_id}.mp4", fp="../content/Khan/science/biology/videos/", src="khan")
    return common.retrieval.ItemResult(item_id, item_id, score, [common.retrieval.ChunkResult(score, text, chunk)])


class FakeRetriever:
    """Records each search. By default the video one has nothing stored, like a candidate on the eval Qdrant.

    answers maps a kind to a list of results or to an exception to raise.
    """

    def __init__(self, kind: str, calls: list, answers: dict):
        self.kind, self.calls, self.answers = kind, calls, answers

    def search(self, question, filters=common.retrieval.SearchFilters(), min_score=None, items=None):
        self.calls.append((self.kind, question, min_score, items, filters))
        answer = self.answers.get(self.kind)
        if answer is None:
            if self.kind == "video":
                raise common.retrieval.NotIndexedError("no video collection")
            answer = [result("Heredity", 0.5)]
        if isinstance(answer, Exception):
            raise answer
        return answer


class SearchPageTest(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()  # the page caches the Qdrant client and the loaded models between runs
        st.cache_data.clear()      # and the item counts of the coverage line
        self.addCleanup(st.cache_resource.clear)
        self.addCleanup(st.cache_data.clear)
        FakeQdrant.list_error = FakeQdrant.count_error = None
        FakeQdrant.made = []
        self.addCleanup(setattr, FakeQdrant, "list_error", None)
        self.addCleanup(setattr, FakeQdrant, "count_error", None)
        self.addCleanup(setattr, FakeQdrant, "made", [])
        models_dir = temp_dir(self)
        for profile in PROFILES.values():
            for file_name in profile.files:
                path = os.path.join(models_dir, profile.name, file_name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").close()
        self.env = {"SEARCH_MODELS_DIR": models_dir, "QDRANT_URL": "http://qdrant.invalid:6333",
                    "SEARCH_PROFILE": "mpnet", "CONTENT_BASE_URL": "https://looma.website/content"}
        self.searches, self.builds, self.answers = [], [], {}
        for target, fake in (("qdrant_client.QdrantClient", FakeQdrant),
                             ("common.retrieval.build_retrievers", self.fake_build)):
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_build(self, client, source_types, profile, model_dir, min_score=None, **limits):
        self.builds.append((profile.name, min_score))
        self.build_args = {"model_dir": model_dir, "inference": limits.get("inference", "local")}
        return {kind: FakeRetriever(kind, self.searches, self.answers) for kind in source_types}

    def run_page(self, switch: str | None = None, check_errors: bool = True) -> AppTest:
        env = dict(self.env)
        if switch is not None:
            env["SEARCH_SHOW_CANDIDATES"] = switch
        patcher = mock.patch.dict(os.environ, env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("SEARCH_SHOW_CANDIDATES", "SEARCH_PROFILE", "SEARCH_MODELS_DIR", "SEARCH_INFERENCE",
                     "QDRANT_API_KEY", "SEARCH_ALLOWED_PROFILES", "SEARCH_PUBLIC"):
            if name not in env:
                os.environ.pop(name, None)
        page = AppTest.from_file(PAGE, default_timeout=TIMEOUT).run()
        self.assertFalse(page.exception, [error.value for error in page.exception])
        if check_errors:
            self.assertFalse(page.error, [error.value for error in page.error])
        return page

    def pick(self, page: AppTest, model: str) -> AppTest:
        page.radio(key="model").set_value(model).run()
        self.assertFalse(page.exception, [error.value for error in page.exception])
        return page

    def ask(self, page: AppTest, question: str = "what is heredity") -> AppTest:
        page.text_input(key="question").input(question).run()
        self.assertFalse(page.exception, [error.value for error in page.exception])
        return page

    @staticmethod
    def card_titles(page: AppTest) -> list[str]:
        """The bold first line of each card, such as '**1. 📄 Heredity**', in page order."""
        return [block.value for block in page.markdown if block.value.startswith("**") and block.value[2:3].isdigit()]

    @staticmethod
    def captions(page: AppTest) -> list[str]:
        return [caption.value for caption in page.caption]

    # Demo view

    def test_engineering_controls_are_inside_one_collapsed_section(self):
        page = self.run_page()
        self.assertEqual([(box.label, box.proto.expanded) for box in page.expander],
                         [(":material/tune: Settings for testers", False)])
        settings = page.expander[0]
        settings.radio(key="model")  # each raises KeyError if the control is outside the section
        settings.number_input(key="min_score-mpnet")
        settings.number_input(key="max_items")
        settings.toggle(key="show_scores")

    def test_the_tester_settings_are_a_narrow_column_on_the_right_of_the_search(self):
        page = self.ask(self.run_page())
        holders = [column for column in page.columns if len(column.expander)]
        self.assertEqual(len(holders), 1)
        self.assertEqual(holders[0].weight, 0.25)  # st.columns([3, 1]): weights are stored as fractions
        search = [column for column in page.columns if column.weight == 0.75]
        self.assertEqual(len(search), 1)
        search[0].text_input(key="question")  # raises KeyError if the box is not in the wide column
        self.assertIn("**1. 📄 Heredity**", [block.value for block in search[0].markdown])  # the cards too

    def test_without_a_profile_setting_the_page_opens_on_e5_small(self):
        del self.env["SEARCH_PROFILE"]
        self.assertEqual(self.run_page().radio(key="model").value, "e5-small")

    def test_the_coverage_line_counts_what_is_indexed(self):
        self.assertIn("Searching 21 textbook chapters and PDFs and 13 videos.", self.captions(self.run_page()))

    def test_the_coverage_line_says_when_a_kind_is_not_indexed(self):
        page = self.pick(self.run_page("1"), CANDIDATES[0])
        self.assertIn("Searching 21 textbook chapters and PDFs. Videos are not indexed yet.", self.captions(page))

    def test_a_failed_count_hides_the_numbers_but_search_still_works(self):
        FakeQdrant.count_error = ResponseHandlingException(ConnectionError("connection refused"))
        page = self.ask(self.run_page())
        self.assertIn("Can't count what is indexed right now.", self.captions(page))
        self.assertEqual(len(page.error), 0)
        self.assertEqual(self.card_titles(page), ["**1. 📄 Heredity**"])

    def test_videos_and_pdfs_are_ranked_together_best_first(self):
        self.answers.update(video=[result("DNA", 0.90, "video")],
                            pdf=[result("Heredity", 0.95), result("Classification", 0.50)])
        page = self.ask(self.run_page())
        self.assertEqual(self.card_titles(page), ["**1. 📄 Heredity**", "**2. 🎬 DNA**", "**3. 📄 Classification**"])
        self.assertTrue(any(caption.startswith("3 results, best first") for caption in self.captions(page)))

    def test_max_results_applies_to_the_whole_list(self):
        self.answers.update(video=[result("DNA", 0.90, "video")],
                            pdf=[result("Heredity", 0.95), result("Classification", 0.50)])
        page = self.ask(self.run_page())
        page.number_input(key="max_items").set_value(2).run()
        self.assertEqual(self.card_titles(page), ["**1. 📄 Heredity**", "**2. 🎬 DNA**"])
        self.assertEqual({call[3] for call in self.searches[-2:]}, {2})

    def test_each_card_shows_its_grade_and_the_passage_that_matched(self):
        self.answers.update(video=[result("DNA", 0.6, "video", text="Deoxyribonucleic\nacid")],
                            pdf=[result("Heredity", 0.9, text="Genes carry traits.", grade_lo=10, grade_hi=10)])
        page = self.ask(self.run_page())
        text = "\n".join(block.value for block in page.markdown) + "\n".join(self.captions(page))
        for expected in ("Grade 10", "Grade not set", "> Genes carry traits\\.", "> Deoxyribonucleic acid"):
            self.assertIn(expected, text)

    def test_scores_are_shown_only_when_a_tester_asks(self):
        page = self.ask(self.run_page())
        self.assertFalse([caption for caption in self.captions(page) if caption.startswith("Score ")])
        page.toggle(key="show_scores").set_value(True).run()
        self.assertIn("Score 0.500", self.captions(page))

    def test_the_type_control_searches_only_that_kind(self):
        page = self.ask(self.run_page())
        before = len(self.searches)
        page.radio(key="kind").set_value("Textbooks and PDFs").run()
        self.assertEqual([call[0] for call in self.searches[before:]], ["pdf"])

    def test_a_kind_not_indexed_explains_itself(self):
        page = self.pick(self.ask(self.run_page("1")), CANDIDATES[0])
        page.radio(key="kind").set_value("Videos").run()
        notes = [info.value for info in page.info]
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("No confident match", notes[0])
        self.assertIn("Videos are not indexed yet.", notes[0])

    def test_the_page_offers_no_grade_filter_and_searches_unfiltered(self):
        # Removed on 2026-12-03: the index holds Grade 10 only, so a grade menu would promise what the data can't do.
        page = self.ask(self.run_page())
        self.assertEqual((len(page.selectbox), len(page.checkbox)), (0, 0))
        self.assertEqual({call[4] for call in self.searches}, {common.retrieval.SearchFilters()})

    def test_no_match_explains_what_the_search_covers(self):
        self.answers.update(pdf=[], video=[])
        notes = [info.value for info in self.ask(self.run_page()).info]
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("No confident match", notes[0])
        self.assertIn("21 textbook chapters and PDFs and 13 videos", notes[0])

    def test_an_example_question_fills_the_box_and_searches(self):
        page = self.run_page()
        example = page.button(key="example-1").label
        page.button(key="example-1").click().run()
        self.assertEqual(page.text_input(key="question").value, example)
        self.assertEqual({call[1] for call in self.searches}, {example})
        # The same example again after the box was edited: it fills the box again.
        self.ask(page, "something else")
        page.button(key="example-1").click().run()
        self.assertEqual(page.text_input(key="question").value, example)

    def test_the_examples_come_from_the_golden_set_in_its_order(self):
        labels = [self.run_page().button(key=f"example-{index}").label for index in range(4)]
        self.assertEqual(labels, ["What is heredity?", "Why do children look like their parents?",
                                  "Mendel's experiment", "How do planets cook rice?"])

    # Word check and EmbeddingGemma 2's cutoff (docs/experiments/2026-12-10-gemma-min-score.md)

    def test_a_question_without_letters_runs_no_search_loads_no_model_and_asks_for_words(self):
        # Such strings scored 0.74-0.82 with EmbeddingGemma 2, above most real answers: no cutoff can hide them.
        for question in ("2+2", "1+1=?", "12345", "???", "😀", "...", "२+२", "१२३४५", "।।", "  5 * 3  "):
            with self.subTest(question=question):
                notes = [info.value for info in self.ask(self.run_page(), question).info]
                self.assertEqual(len(notes), 1, notes)
                self.assertIn("Type your question in words", notes[0])
                self.assertEqual((self.searches, self.builds), ([], []))

    def test_a_question_with_a_letter_in_any_script_is_searched(self):
        for question in ("hi", "what is 2+2", "DNA", "के छ?", "२+२ कति हुन्छ?", "ल"):
            with self.subTest(question=question):
                self.searches.clear()
                self.ask(self.run_page(), question)
                self.assertEqual({call[1] for call in self.searches}, {question})

    def test_the_word_check_lets_every_golden_question_through(self):
        # Gate W2: the check must never stop a real (or off-topic but worded) question of the golden set.
        golden = os.path.join(os.path.dirname(__file__), "..", "..", "eval", "golden", "golden-v2.csv")
        with open(golden, encoding="utf-8-sig", newline="") as handle:
            questions = [row["query"] for row in csv.DictReader(handle)]
        self.assertEqual(len(questions), 160)
        page = self.run_page()
        for question in questions:
            self.ask(page, question)
            self.assertEqual(self.searches[-1][1], question)
            self.assertEqual([info.value for info in page.info if "in words" in info.value], [])

    def test_embeddinggemma_2_is_measured_with_cutoff_0_72_and_searches_with_it(self):
        self.assertEqual(PROFILES["embeddinggemma-2-int8"].min_score, 0.72)
        self.env["SEARCH_PROFILE"] = "embeddinggemma-2-int8"
        page = self.run_page()  # no candidate switch: a measured model is offered without it
        self.assertIn("embeddinggemma-2-int8", page.radio(key="model").options)
        self.assertEqual(page.number_input(key="min_score-embeddinggemma-2-int8").value, 0.72)
        self.assertEqual(len(page.warning), 0)
        self.ask(page)
        self.assertEqual(self.builds, [("embeddinggemma-2-int8", None)])
        self.assertEqual({call[2] for call in self.searches}, {0.72})

    # Failure paths

    def test_an_unreachable_qdrant_is_reported(self):
        FakeQdrant.list_error = ResponseHandlingException(ConnectionError("connection refused"))
        page = self.run_page(check_errors=False)
        self.assertEqual(len(page.error), 1)
        self.assertIn("can't reach Qdrant", page.error[0].value)

    def test_a_question_that_cant_be_searched_is_reported(self):
        self.answers.update(pdf=common.retrieval.RetrievalError("the question has 600 tokens, over the limit 512"))
        page = self.run_page()
        page.text_input(key="question").input("x " * 600).run()
        self.assertIn("This question can't be searched", page.error[0].value)

    # Candidates

    def test_candidates_are_hidden_when_the_switch_is_unset(self):
        page = self.run_page(None)
        self.assertEqual(page.radio(key="model").options, MEASURED)
        self.assertEqual(len(page.warning), 0)

    def test_only_a_clear_yes_turns_the_switch_on(self):
        for switch, shown in (("1", True), ("true", True), ("YES", True), (" on ", True),
                              ("0", False), ("", False), ("false", False), ("maybe", False)):
            with self.subTest(switch=switch):
                st.cache_resource.clear()
                options = self.run_page(switch).radio(key="model").options
                self.assertEqual(options == MEASURED, not shown, options)

    def test_candidates_are_labelled_and_measured_models_are_not(self):
        options = self.run_page("1").radio(key="model").options
        expected = [name if PROFILES[name].min_score is not None else f"{name} (candidate)" for name in PROFILES]
        self.assertEqual(options, expected)

    def test_a_candidate_starts_at_zero_with_a_note(self):
        for name in CANDIDATES:
            with self.subTest(model=name):
                page = self.pick(self.run_page("1"), name)
                self.assertEqual(page.number_input(key=f"min_score-{name}").value, 0.0)
                notes = [warning.value for warning in page.warning]
                self.assertEqual(len(notes), 1, notes)
                self.assertIn(name, notes[0])
                self.assertIn("no minimum score", notes[0])

    def test_a_measured_model_keeps_its_cutoff_and_has_no_note_when_candidates_are_shown(self):
        for name in MEASURED:
            with self.subTest(model=name):
                page = self.pick(self.run_page("1"), name)
                self.assertEqual(page.number_input(key=f"min_score-{name}").value, PROFILES[name].min_score)
                self.assertEqual(len(page.warning), 0)

    def test_a_candidate_searches_with_the_value_in_its_box_and_says_so(self):
        page = self.ask(self.pick(self.run_page("1"), CANDIDATES[0]))
        self.assertEqual(self.builds, [(CANDIDATES[0], 0.0)])
        self.assertEqual({call[2] for call in self.searches}, {0.0})
        page.number_input(key=f"min_score-{CANDIDATES[0]}").set_value(0.55).run()
        self.assertEqual(self.searches[-1][2], 0.55)
        summary = [caption for caption in self.captions(page) if caption.startswith("1 result, best first")]
        self.assertEqual(len(summary), 1, self.captions(page))
        self.assertIn(f"{CANDIDATES[0]} (candidate", summary[0])

    def test_a_measured_model_is_built_with_its_own_cutoff(self):
        self.ask(self.pick(self.run_page("1"), MEASURED[0]))
        self.assertEqual(self.builds, [(MEASURED[0], None)])
        self.assertEqual({call[2] for call in self.searches}, {PROFILES[MEASURED[0]].min_score})

    def test_only_one_model_is_loaded_at_a_time(self):
        # A, then B, then A again: A was unloaded for B, so it is loaded again.
        first = self.env["SEARCH_PROFILE"]
        second = next(name for name in MEASURED if name != first)
        page = self.ask(self.run_page("1"))
        for name in (second, first):
            self.pick(page, name)
        self.assertEqual([name for name, _ in self.builds], [first, second, first])

    def test_more_searches_with_the_same_model_load_it_once(self):
        page = self.ask(self.run_page("1"))
        for question in ("what is a gene", "what is DNA"):
            self.ask(page, question)
        self.assertEqual(len(self.builds), 1)
        self.assertEqual(len(self.searches), 3 * 2)  # three questions, two kinds each

    def test_the_old_model_is_released_before_the_new_one_is_built(self):
        # The integration run of 2026-12-03 was OOM-killed when a third model loaded while two were still held.
        alive_at_build = []
        original = self.fake_build

        def build_and_check(*args, **kwargs):
            alive_at_build.append([ref() is not None for ref in getattr(self, "previous", [])])
            retrievers = original(*args, **kwargs)
            self.previous = [weakref.ref(retriever) for retriever in retrievers.values()]
            return retrievers

        with mock.patch("common.retrieval.build_retrievers", build_and_check):
            page = self.ask(self.run_page("1"))
            self.pick(page, CANDIDATES[0])
        self.assertEqual(alive_at_build, [[], [False, False]])

    def test_freed_memory_is_returned_on_every_switch(self):
        libc = mock.Mock()
        with mock.patch("ctypes.CDLL", return_value=libc):
            page = self.ask(self.run_page("1"))
            self.pick(page, CANDIDATES[0])
            self.ask(page, "what is DNA")  # same model: nothing to release
        self.assertEqual(libc.malloc_trim.call_args_list, [mock.call(0), mock.call(0)])

    def test_the_page_works_where_malloc_trim_is_missing(self):
        for missing in (OSError("libc.so.6: cannot open shared object file"), AttributeError("malloc_trim")):
            with self.subTest(error=type(missing).__name__):
                st.cache_resource.clear()
                with mock.patch("ctypes.CDLL", side_effect=missing):
                    page = self.ask(self.run_page("1"))
                    self.pick(page, CANDIDATES[0])
                self.assertEqual(len(page.error), 0)
                self.assertEqual(self.builds[-1][0], CANDIDATES[0])

    def test_a_model_that_fails_to_load_leaves_the_page_usable(self):
        broken = CANDIDATES[0]
        original = self.fake_build

        def build_or_fail(client, source_types, profile, *args, **kwargs):
            if profile.name == broken:
                raise ValueError(f"model.fp32.onnx in /models/{broken} is not the pinned {broken} file")
            return original(client, source_types, profile, *args, **kwargs)

        with mock.patch("common.retrieval.build_retrievers", build_or_fail):
            page = self.ask(self.run_page("1"))
            page.radio(key="model").set_value(broken).run()
            self.assertIn("Search is not working", page.error[0].value)
            self.pick(page, MEASURED[0])
            self.assertEqual(len(page.error), 0)
            self.assertEqual(self.builds[-1][0], MEASURED[0])

    # Cloud mode (feat/p5-17-public-search-demo): Qdrant Cloud embeds the question, so no model folder is needed

    def cloud_env(self, **extra):
        del self.env["SEARCH_MODELS_DIR"]
        del self.env["SEARCH_PROFILE"]
        self.env.update(SEARCH_INFERENCE="cloud", QDRANT_URL="https://cluster.invalid:6333",
                        QDRANT_API_KEY="read-only-test-key", **extra)

    def test_local_mode_makes_a_client_without_cloud_arguments(self):
        self.run_page()
        # qdrant-client 1.12.1 (local and Box) has no cloud_inference argument, so it must not be passed there.
        self.assertTrue(FakeQdrant.made)
        self.assertTrue(all("cloud_inference" not in kwargs and "api_key" not in kwargs for kwargs in FakeQdrant.made))

    def test_cloud_mode_needs_no_model_folder_and_offers_only_e5_small(self):
        self.cloud_env(SEARCH_SHOW_CANDIDATES="1")  # candidates stay hidden: they have no cloud model
        page = self.run_page()
        self.assertEqual(page.radio(key="model").options, ["e5-small"])

    def test_cloud_mode_makes_the_client_with_the_key_and_cloud_inference(self):
        self.cloud_env()
        self.run_page()
        self.assertTrue(FakeQdrant.made)
        self.assertTrue(all(kwargs.get("api_key") == "read-only-test-key" and kwargs.get("cloud_inference") is True
                            and kwargs.get("url") == "https://cluster.invalid:6333" for kwargs in FakeQdrant.made))

    def test_cloud_mode_searches_without_a_model_folder(self):
        self.cloud_env()
        page = self.ask(self.run_page())
        self.assertEqual(self.builds[-1][0], "e5-small")
        self.assertEqual(self.build_args, {"model_dir": None, "inference": "cloud"})
        self.assertIn("**1. 📄 Heredity**", self.card_titles(page))

    def test_cloud_mode_caps_the_question_box(self):
        self.assertEqual(self.run_page().text_input(key="question").proto.max_chars, 0)  # 0: no cap locally
        self.cloud_env()
        self.assertEqual(self.run_page().text_input(key="question").proto.max_chars, 500)

    def test_cloud_mode_errors_do_not_show_the_cluster_address(self):
        self.cloud_env()
        FakeQdrant.list_error = ResponseHandlingException(OSError("https://cluster.invalid:6333 refused"))
        page = self.run_page(check_errors=False)
        self.assertEqual(len(page.error), 1)
        self.assertIn("Search is not working", page.error[0].value)
        self.assertNotIn("cluster.invalid", page.error[0].value)

    def test_cloud_mode_search_errors_do_not_show_the_cluster_address(self):
        self.cloud_env()
        self.answers["pdf"] = ResponseHandlingException(OSError("https://cluster.invalid:6333 timed out"))
        page = self.ask(self.run_page(), "what is heredity")
        self.assertEqual(len(page.error), 1)
        self.assertNotIn("cluster.invalid", page.error[0].value)

    # Public demo with the model in the app (feat/p5-20-demo-embeddinggemma): local mode against a keyed Qdrant

    def test_local_mode_sends_the_api_key_when_one_is_set(self):
        self.env["QDRANT_API_KEY"] = "read-only-test-key"
        self.run_page()
        self.assertTrue(FakeQdrant.made)
        self.assertTrue(all(kwargs.get("api_key") == "read-only-test-key" and "cloud_inference" not in kwargs
                            for kwargs in FakeQdrant.made))

    def test_the_allowlist_offers_only_the_listed_models(self):
        self.env.update(SEARCH_ALLOWED_PROFILES="embeddinggemma-2-int8", SEARCH_PROFILE="embeddinggemma-2-int8")
        page = self.run_page(switch="1")
        # A measured model since 2026-12-10 (min_score 0.72), so not labelled a candidate.
        self.assertEqual(page.radio(key="model").options, ["embeddinggemma-2-int8"])

    def test_spaces_and_empty_entries_in_the_allowlist_are_ignored(self):
        self.env["SEARCH_ALLOWED_PROFILES"] = " mpnet, ,e5-small "
        # Candidates on, so without the allowlist the list would be longer.
        self.assertEqual(self.run_page(switch="1").radio(key="model").options, ["e5-small", "mpnet"])

    def test_an_unknown_name_in_the_allowlist_is_reported_not_ignored(self):
        self.env["SEARCH_ALLOWED_PROFILES"] = "embeddinggemma-2"
        page = self.run_page(check_errors=False)
        self.assertEqual(len(page.error), 1)
        self.assertIn("embeddinggemma-2", page.error[0].value)
        self.assertEqual(self.builds, [])

    def test_public_mode_caps_the_question_box(self):
        self.env["SEARCH_PUBLIC"] = "1"
        self.assertEqual(self.run_page().text_input(key="question").proto.max_chars, 500)

    def test_public_mode_errors_do_not_show_the_qdrant_address(self):
        self.env["SEARCH_PUBLIC"] = "1"
        FakeQdrant.list_error = ResponseHandlingException(OSError("http://qdrant.invalid:6333 refused"))
        page = self.run_page(check_errors=False)
        self.assertEqual(len(page.error), 1)
        self.assertNotIn("qdrant.invalid", page.error[0].value)

    def test_public_mode_search_errors_do_not_show_the_qdrant_address(self):
        self.env["SEARCH_PUBLIC"] = "1"
        self.answers["pdf"] = ResponseHandlingException(OSError("http://qdrant.invalid:6333 timed out"))
        page = self.ask(self.run_page(), "what is heredity")
        self.assertEqual(len(page.error), 1)
        self.assertNotIn("qdrant.invalid", page.error[0].value)

    def test_a_wrong_inference_setting_is_reported_not_guessed(self):
        self.env["SEARCH_INFERENCE"] = "gpu"
        page = self.run_page(check_errors=False)
        self.assertIn("SEARCH_INFERENCE must be local or cloud", page.error[0].value)
        self.assertEqual(self.builds, [])


if __name__ == "__main__":
    unittest.main()
