"""Search page: ask a question in your own words, get the videos and PDF pages that answer it, and open them.

What: one search box, example questions and a type control (all, textbooks and PDFs, videos). No grade filter: the
index holds Grade 10 only (decided with the user, 2026-12-03); each card still shows its grade. The
results form one list ranked by score across videos and PDFs. Each card shows its rank, grade, subject, chapter,
page and the passage that matched, with a button that opens the PDF at that page or plays the video. A line under
the title says how much the search covers; no result gives an explanation instead of an empty page.
A question with no letter in any script ("2+2", "१२३", "???", an emoji) is not searched: the page asks for words.
Embedding models score such strings as high as real questions (EmbeddingGemma 2: 0.74-0.82), so no minimum score can
hide them (docs/experiments/2026-12-10-gemma-min-score.md).
The model, minimum score, max results and scores sit in a collapsed "Settings for testers" panel in a narrow
column on the right of the search (below it on a phone).
The page opens on e5-small (SEARCH_PROFILE overrides it). The question is embedded with the chosen model and
searched in that model's collections only. Only models that are ready are offered: see ready_profiles() in
common/retrieval.py.
Why: this page is the English semantic search demo for Skip (feat/p5-15-search-demo-ux). A reader must see why a
result matched, the best result first whatever its kind, and no engineering controls unless they open them.
e5-small is the working default model, not a decision: docs/comparisons/embedding-models.md has no pick yet.

Candidate models: with SEARCH_SHOW_CANDIDATES=1 the page also offers the models under test, which have no measured
cutoff yet (min_score None in common/embedding_profiles.py), so people can compare them by hand. They are labelled
"(candidate)", their score box starts at 0.00 (every result shown), a note says no cutoff is measured, and the
result line names the model as a candidate. Off by default, so a normal deploy offers only measured models.

Cloud mode (SEARCH_INFERENCE=cloud, the public demo, feat/p5-17-public-search-demo): Qdrant Cloud embeds the
question, so no model folder is needed and only models with a cloud model (e5-small) are offered. The question box
takes at most MAX_CLOUD_QUESTION_CHARS characters, and errors on the page don't show the cluster's address (the app's
log has the details).

EmbeddingGemma 2 demo (feat/p5-20-demo-embeddinggemma, appai/web_gemma/streamlit_app.py): local mode against Qdrant
Cloud, because Qdrant Cloud can't embed questions for that model. SEARCH_ALLOWED_PROFILES limits the models offered
(that demo allows EmbeddingGemma 2 only, so it never names the live demo's e5-small collections in the same cluster);
SEARCH_PUBLIC=1 gives a local-mode page the public caps of cloud mode (question length, no addresses in errors).

How: a Streamlit page of the loomaai app (appai/main.py), served at /loomaai/Search; the public demos run it alone
from appai/web/streamlit_app.py (e5-small) and appai/web_gemma/streamlit_app.py (EmbeddingGemma 2).
Settings (environment): SEARCH_INFERENCE (local, the default, or cloud), SEARCH_MODELS_DIR (required in local mode),
SEARCH_PROFILE, SEARCH_SHOW_CANDIDATES, SEARCH_ALLOWED_PROFILES (comma-separated model names; unset: all),
SEARCH_PUBLIC, QDRANT_URL, QDRANT_API_KEY (sent whenever it is set; public demos get a read-only key),
CONTENT_BASE_URL.
See docs/search-ui.md and docs/deploy-public-demo.md.
Side effects: reads Qdrant and, in local mode, the model files; writes nothing.
"""

import ctypes
import gc
import logging
import os
import threading

import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from common.chunk_sources import PDF, VIDEO
from common.content_resolver import DEFAULT_CONTENT_URL, check_base_url
from common.embedding_profiles import PROFILES
from common.retrieval import (CLOUD, MAX_CLOUD_QUESTION_CHARS, ItemResult, NotIndexedError, RetrievalError, Retriever,
                              build_retrievers, inference_mode, ready_profiles, stored_items)
from common.search_cards import Card, coverage, escape_markdown, make_card, rank_together

logger = logging.getLogger(__name__)
SECTIONS = (PDF, VIDEO)  # every kind searched; textbooks first in the coverage line and on equal scores
ICONS = {VIDEO: "🎬", PDF: "📄"}
KIND_CHOICES = {"All": SECTIONS, "Textbooks and PDFs": (PDF,), "Videos": (VIDEO,)}
# The working default (docs/comparisons/embedding-models.md: "No pick yet"): measured cutoff, no torch, runs on ARM.
# Chosen for the demo by the user on 2026-12-03.
DEFAULT_PROFILE = "e5-small"
MAX_ITEMS = 10  # default for the "Max results" box: one screen of cards, all above the minimum score
COUNT_TTL_S = 300  # the coverage counts are read again after 5 minutes, so a re-index shows without a restart
# From the English golden set (eval/golden/heredity-10S04-en-v1.csv: T01, S01, K08, N01), in that order, not picked
# by how well they do. The last one is off-topic on purpose: the search should find nothing for it.
EXAMPLES = ("What is heredity?", "Why do children look like their parents?", "Mendel's experiment",
            "How do planets cook rice?")
# A candidate has no measured cutoff, so its box starts by hiding nothing. Its scores still can't be compared with
# another model's.
CANDIDATE_MIN_SCORE = 0.0
SWITCH_ON = {"1", "true", "yes", "on"}  # SEARCH_SHOW_CANDIDATES values that turn it on; anything else is off
# A bounded page, as on a search engine: full-width cards on a wide screen are hard to scan. 80rem leaves the search
# column (3/4) about 58rem, a comfortable line length, next to the settings column. The colors are see-through, so
# they work on a dark and a light theme.
STYLE = """<style>
[data-testid="stMainBlockContainer"] {max-width: 80rem; padding: 3rem 2rem 2rem;}
[class*="st-key-card-"] {border-color: rgba(128, 128, 128, 0.25);}
[class*="st-key-card-"] [data-testid="stVerticalBlock"] {gap: 0.2rem;}
[class*="st-key-card-"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
[class*="st-key-card-"] [data-testid="stCaptionContainer"] {margin-bottom: 0; color: inherit; opacity: 1;}
[class*="st-key-card-"] p {margin-bottom: 0;}
[class*="st-key-card-"] blockquote {margin: 0.3rem 0 0; padding: 0 0 0 0.75rem; opacity: 0.85;}
[class*="st-key-card-"] :is(button, a) {padding-left: 0.25rem; padding-right: 0.25rem; white-space: nowrap;}
</style>"""


@st.cache_resource
def qdrant(url: str, cloud: bool = False) -> QdrantClient:
    """One client, shared between users.

    In cloud mode it sends QDRANT_API_KEY (read here, so the key is never a cache argument) and lets Qdrant Cloud
    embed the questions. cloud_inference is passed only then: the local install's qdrant-client 1.12.1 doesn't know
    it (it came with the 1.15 line; the public demos pin 1.20.0). In local mode the key is sent only when it is set:
    the EmbeddingGemma 2 demo embeds questions itself but reads Qdrant Cloud, and a local Qdrant needs no key.
    """
    key = os.getenv("QDRANT_API_KEY") or None
    if cloud:
        return QdrantClient(url=url, api_key=key, timeout=60, cloud_inference=True)
    return QdrantClient(url=url, timeout=60, **({"api_key": key} if key else {}))


@st.cache_data(ttl=COUNT_TTL_S, show_spinner=False)
def item_counts(qdrant_url: str, profile_name: str, cloud: bool = False) -> dict[str, int | None]:
    """Items stored per kind for the model, for the coverage line. Errors are not cached, so the next run retries.

    Raises:
        ApiException: Qdrant can't be reached or refuses the query.
    """
    return {kind: stored_items(qdrant(qdrant_url, cloud), kind, PROFILES[profile_name]) for kind in SECTIONS}


def candidates_enabled() -> bool:
    """True when SEARCH_SHOW_CANDIDATES asks for the models under test. Unset or any other value means off."""
    return os.getenv("SEARCH_SHOW_CANDIDATES", "").strip().lower() in SWITCH_ON


def allowed_profiles() -> list[str] | None:
    """The models SEARCH_ALLOWED_PROFILES allows (comma-separated; spaces and empty entries ignored), or None for all.

    ready_profiles() refuses an unknown name, so a typo is reported instead of leaving the page with no model.
    """
    names = [name.strip() for name in os.getenv("SEARCH_ALLOWED_PROFILES", "").split(",") if name.strip()]
    return names or None


def public_mode(cloud: bool) -> bool:
    """True for a public deploy: cloud mode, or SEARCH_PUBLIC on. Its question box is capped and its errors show no
    address (the app's log keeps the details for its owner)."""
    return cloud or os.getenv("SEARCH_PUBLIC", "").strip().lower() in SWITCH_ON


def is_candidate(profile_name: str) -> bool:
    """A model under test: no cutoff has been measured for it."""
    return PROFILES[profile_name].min_score is None


class ModelSlot:
    """The one loaded model, shared between users, and the lock that guards it.

    Only one model is kept in memory. Streamlit's own cache (max_entries) drops an old entry only after the new one
    is built, so while a model loads, every kept model is in memory too: the integration run of 2026-12-03 was
    OOM-killed at 3 GB loading a third model while two were kept (docs/search-ui.md). bge-m3 alone is a 1.9 GiB
    process (dev VM, not Box numbers).
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.key: tuple[str, str, str] | None = None
        self.retrievers: dict[str, Retriever] | None = None


def return_freed_memory() -> None:
    """Asks glibc to give memory freed by the old model back to the system.

    Without it, the process kept 250-400 MiB of a released ONNX model (measured 2026-12-03, dev VM). Torch's own
    libraries (about 730 MiB once mpnet has been used) are not freed by this or anything else in-process.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc (macOS, Alpine): nothing to trim, the page works the same
        logger.debug("malloc_trim is not available; freed memory stays with the process")


@st.cache_resource
def model_slot() -> ModelSlot:
    """The page's single model slot, made once per server process."""
    return ModelSlot()


def load_retrievers(profile_name: str, models_dir: str | None, qdrant_url: str,
                    cloud: bool = False) -> dict[str, Retriever]:
    """Returns the retrievers of the picked model, loading it if another model is loaded.

    The old model is released before the new one loads, so two are never in memory together. Each switch reloads
    (3-11 s measured on the dev VM). Users who pick different models at the same time wait for each other's load.
    A candidate is built with CANDIDATE_MIN_SCORE, because build_retrievers() refuses a model without a cutoff; the
    page passes the box's value with every search anyway. In cloud mode nothing is loaded: Qdrant embeds the question.

    Raises:
        ValueError, OSError, ImportError: see build_retrievers(). The slot is then empty, so the next pick loads again.
    """
    slot, key = model_slot(), (profile_name, models_dir, qdrant_url, cloud)
    with slot.lock:
        if slot.key != key:
            slot.key = slot.retrievers = None
            gc.collect()  # free the old model now, before the new one is read; a search still running keeps its own
            return_freed_memory()
            min_score = CANDIDATE_MIN_SCORE if is_candidate(profile_name) else None
            if cloud:
                slot.retrievers = build_retrievers(qdrant(qdrant_url, True), SECTIONS, PROFILES[profile_name], None,
                                                   min_score=min_score, inference=CLOUD, chunks_per_item=1)
            else:
                with st.spinner("Loading the search model..."):
                    slot.retrievers = build_retrievers(qdrant(qdrant_url), SECTIONS, PROFILES[profile_name],
                                                       os.path.join(models_dir, profile_name), min_score=min_score,
                                                       chunks_per_item=1)
            slot.key = key
        return slot.retrievers


@st.dialog("Video", width="large")
def play(card: Card) -> None:
    """Plays the video in a popup. The browser loads it from the content server, not from this app."""
    st.markdown(f"**{escape_markdown(card.title)}**")
    st.video(card.url, autoplay=True)


def use_example(example: str) -> None:
    """Puts an example into the question box (a Streamlit callback: it runs before the page is drawn again)."""
    st.session_state["question"] = example


def show_card(card: Card, rank: int, show_score: bool, key: str) -> None:
    """Draws one result: rank, icon and title; grade, subject, chapter and page; the passage; the action."""
    with st.container(border=True, key=f"card-{key}"):
        text, action = st.columns([5, 1], vertical_alignment="center")
        text.markdown(f"**{rank}. {ICONS[card.kind]} {escape_markdown(card.title)}**")
        facts = [f":gray-background[{escape_markdown(tag)}]" for tag in (card.grade, card.subject, card.chapter) if tag]
        if card.details:
            facts.append(f":gray[{escape_markdown(' · '.join(card.details))}]")
        text.caption(" ".join(facts))
        if card.passage:
            text.markdown(f"> {escape_markdown(card.passage)}")
        if show_score:
            text.caption(f"Score {card.score:.3f}")
        with action:
            if card.url is None:
                st.caption(f"Not available: {card.problem}")
            elif card.kind == VIDEO:
                if st.button("▶ Play", key=f"play-{key}", type="primary", use_container_width=True):
                    play(card)
            else:
                st.link_button("Open", card.url, type="primary", use_container_width=True)


def has_words(question: str) -> bool:
    """Whether the question has at least one letter, in any script (Latin, Devanagari, ...).

    Digits (also Devanagari ones), operators, punctuation such as the danda, and emoji are not letters, so "2+2",
    "१२३४५", "।।" and "😀" have no words. A Devanagari consonant is a letter, so any Nepali word passes.
    """
    return any(character.isalpha() for character in question)


def find(retriever: Retriever, question: str, min_score: float, max_items: int) -> list[ItemResult] | None:
    """Returns the results, or None when nothing of this kind is stored yet."""
    try:
        return retriever.search(question, min_score=min_score, items=max_items)
    except NotIndexedError:
        return None


def tester_settings(ready: list[str]) -> tuple[str, float, int, bool]:
    """Draws the collapsed "Settings for testers" panel, one control under the other to fit the narrow right column.
    Returns the model, minimum score, max results and whether to show scores."""
    # The icon is in the label, not icon=: Streamlit 1.41's AppTest takes an expander with an icon for st.status.
    with st.expander(":material/tune: Settings for testers", expanded=False):
        preferred = os.getenv("SEARCH_PROFILE") or DEFAULT_PROFILE
        profile = st.radio("Model", ready, index=ready.index(preferred) if preferred in ready else 0,
                           key="model",
                           format_func=lambda name: f"{name} (candidate)" if is_candidate(name) else name,
                           help="The question is embedded with this model and searched in its index only. "
                                "A (candidate) model is under test and has no measured minimum score.")
        # One box per model (its own key), so each model keeps its own value when you switch between them.
        # Scores of different models can't be compared, so each starts at its own measured cutoff (a candidate at 0).
        default = CANDIDATE_MIN_SCORE if is_candidate(profile) else PROFILES[profile].min_score
        if is_candidate(profile):
            st.warning(f"{profile} is a candidate under test: no minimum score has been measured for it, so the box "
                       f"starts at {CANDIDATE_MIN_SCORE:.2f} and every result is shown. Its scores can't be compared "
                       "with another model's. See docs/comparisons/embedding-models.md.")
        min_score = st.number_input(f"Minimum score ({profile})", 0.0, 1.0, default, 0.01, format="%.2f",
                                    key=f"min_score-{profile}",
                                    help="Results below this score are hidden. No score hides every off-topic "
                                         "question: short chit-chat often scores like a real one. Measured rates: "
                                         "docs/experiments/.")
        if min_score != default and st.button(f"Reset to {default:.2f}"):
            del st.session_state[f"min_score-{profile}"]
            st.rerun()
        # Shared by all models: how many cards to show is about the screen, not the model.
        max_items = st.number_input("Max results", 1, 100, MAX_ITEMS, 1, key="max_items",
                                    help="Most results in the list, after the minimum score cutoff.")
        show_scores = st.toggle("Show scores", key="show_scores",
                                help="Cosine score of each result's best passage, for this model only.")
    return profile, min_score, max_items, show_scores


def search_page() -> None:
    """The whole page."""
    st.markdown(STYLE, unsafe_allow_html=True)  # fixed text only, nothing from the data
    st.subheader("Search Looma")
    try:
        mode = inference_mode(os.getenv("SEARCH_INFERENCE"))
    except ValueError as error:  # a typo must not silently search another way
        st.error(f"{error}. See docs/deploy-public-demo.md.")
        return
    cloud = mode == CLOUD
    public = public_mode(cloud)
    qdrant_url = os.getenv("QDRANT_URL") or "http://localhost:46333"
    models_dir = None if cloud else os.getenv("SEARCH_MODELS_DIR")
    if not cloud and not models_dir:
        st.error("Set SEARCH_MODELS_DIR to the folder with one folder per model. See docs/search-ui.md.")
        return
    try:
        ready = [profile.name for profile in ready_profiles(qdrant(qdrant_url, cloud), models_dir, SECTIONS,
                                                            include_candidates=candidates_enabled(), inference=mode,
                                                            allowed=allowed_profiles())]
    except ValueError as error:  # a bad allowlist, checked before Qdrant is asked: a setting, not an outage
        st.error(f"SEARCH_ALLOWED_PROFILES is wrong: {error}. See docs/deploy-public-demo.md.")
        return
    except Exception as error:  # Qdrant down or unreachable; any client error ends here
        if public:  # the address stays in the app's log, for its owner; visitors don't need it
            logger.error("can't reach Qdrant at %s: %s", qdrant_url, error)
            st.error("Search is not working: the search index can't be reached right now. Try again in a minute.")
        else:
            st.error(f"Search is not working: can't reach Qdrant at {qdrant_url}: {error}")
        return
    if not ready:
        if cloud:
            st.error("No search model is ready: the index holds no e5-small collection yet. "
                     "See docs/deploy-public-demo.md.")
        elif public:
            st.error("No search model is ready: the index holds no collection of the allowed model yet, or its "
                     "files are missing. See docs/deploy-public-demo.md.")
        else:
            st.error(f"No search model is ready. Each needs its files in {models_dir}/<model> and its chunks stored "
                     "in Qdrant. See docs/search-ui.md.")
        return

    # Search on the left, the collapsed tester settings in a narrow column on the right (on a phone the columns
    # stack, so the settings come after the results). The right column is drawn first because its settings decide
    # the coverage line and the results; each column keeps its place on screen whatever order it is filled in.
    search_area, settings_area = st.columns([3, 1], gap="large")
    with settings_area:
        profile, min_score, max_items, show_scores = tester_settings(ready)
    with search_area:
        search_column(profile, min_score, max_items, show_scores, models_dir, qdrant_url, cloud, public)


def search_column(profile: str, min_score: float, max_items: int, show_scores: bool, models_dir: str | None,
                  qdrant_url: str, cloud: bool = False, public: bool = False) -> None:
    """Draws the coverage line, the question box, the examples, the type control and the results.

    public (see public_mode()) caps the question box and keeps addresses out of the error messages."""
    try:
        covered = coverage(item_counts(qdrant_url, profile, cloud))
    except (ApiException, OSError) as error:  # the counts only describe the index; search can still work
        logger.warning("can't count the items of %s at %s: %s", profile, qdrant_url, error)
        covered = None
    st.caption(covered or "Can't count what is indexed right now.")
    # A public page counts characters (cloud mode has no local tokenizer): see MAX_CLOUD_QUESTION_CHARS in
    # retrieval.py. It also bounds the work one visitor's question costs a public app that embeds it itself.
    question = st.text_input("What do you want to learn?", key="question",
                             max_chars=MAX_CLOUD_QUESTION_CHARS if public else None,
                             placeholder="Ask in your own words, such as: why do children look like their parents?")
    # Buttons, not st.pills: Streamlit 1.41's AppTest can't drive a single-choice pills or segmented control.
    st.caption("Try an example from the English test set (the last one is off-topic on purpose: the search should "
               "find nothing for it):")
    for index, (column, example) in enumerate(zip(st.columns([len(text) for text in EXAMPLES]), EXAMPLES)):
        column.button(example, key=f"example-{index}", on_click=use_example, args=(example,))
    kind_choice = st.radio("Show", list(KIND_CHOICES), horizontal=True, key="kind")
    if not question.strip():
        return
    if not has_words(question):
        # Checked before any model or Qdrant call: the result would be noise (the near-empty page-number chunks
        # rank first) with a score above most real answers, and on a public app it costs an embedding for nothing.
        st.info("Type your question in words, such as: why do children look like their parents?")
        return

    kinds = KIND_CHOICES[kind_choice]
    model = f"{profile} (candidate: no measured minimum score)" if is_candidate(profile) else profile
    try:
        content_url = check_base_url(os.getenv("CONTENT_BASE_URL") or DEFAULT_CONTENT_URL)
        retrievers = load_retrievers(profile, models_dir, qdrant_url, cloud)
        results = {kind: find(retrievers[kind], question, min_score, max_items) for kind in kinds}
        ranked = rank_together(results, max_items)
        if not ranked:
            st.info(" ".join(part for part in ("No confident match for this question.", covered,
                                               "Try other words.") if part))
            return
        st.caption(f"{len(ranked)} {'result' if len(ranked) == 1 else 'results'}, best first · model {model}")
        for rank, (kind, item) in enumerate(ranked, start=1):
            show_card(make_card(item, content_url), rank, show_scores, key=f"{kind}-{item.item_id}")
    except RetrievalError as error:
        st.error(f"This question can't be searched: {error}")
    except (ValueError, OSError, ImportError, ApiException) as error:
        if public:  # client errors can name the cluster; the details go to the app's log only
            logger.error("search failed for %s at %s: %s", profile, qdrant_url, error)
            st.error("Search is not working right now. Try again in a minute.")
        else:
            st.error(f"Search is not working: {error}")


st.set_page_config(page_title="Search Looma", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
search_page()
