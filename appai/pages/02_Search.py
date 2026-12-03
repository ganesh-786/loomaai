"""Search page: ask a question, get the videos and PDF pages that answer it, and open them.

The user picks the model. The question is embedded with that model and searched in that model's collections only.
Only models that are ready are offered: see ready_profiles() in common/retrieval.py.

Candidate models: with SEARCH_SHOW_CANDIDATES=1 the page also offers the models under test, which have no measured
cutoff yet (min_score None in common/embedding_profiles.py), so people can compare them by hand. They are labelled
"(candidate)", their score box starts at 0.00 (every result shown) and a note says no cutoff is measured. Off by
default, so a normal deploy offers only measured models. Why: the golden-set comparison
(docs/comparisons/embedding-models.md) has no labelled result yet.

Settings (environment): SEARCH_MODELS_DIR (required), SEARCH_PROFILE, SEARCH_SHOW_CANDIDATES, QDRANT_URL,
CONTENT_BASE_URL. See docs/search-ui.md.
Side effects: reads Qdrant and the model files; writes nothing.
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
from common.retrieval import ItemResult, NotIndexedError, RetrievalError, Retriever, build_retrievers, ready_profiles
from common.search_cards import Card, escape_markdown, make_card

logger = logging.getLogger(__name__)
SECTIONS = {VIDEO: "🎬 Videos", PDF: "📄 Textbooks and PDFs"}  # shown left to right
MAX_ITEMS = 10  # default for the "Max results" box: most cards in a column, all above the minimum score
# A candidate has no measured cutoff, so its box starts by hiding nothing. Its scores still can't be compared with
# another model's.
CANDIDATE_MIN_SCORE = 0.0
SWITCH_ON = {"1", "true", "yes", "on"}  # SEARCH_SHOW_CANDIDATES values that turn it on; anything else is off
# On a wide screen the page fits the window and each column of cards scrolls by itself. On a phone, where the columns
# are stacked, the page scrolls as usual. 21.5rem is the height of everything above and below the
# cards. The panel colors are see-through, so they work on a dark and a light theme.
STYLE = """<style>
[data-testid="stMainBlockContainer"] {padding: 3.5rem 2rem 0;}
[class*="st-key-card-"] [data-testid="stVerticalBlock"] {gap: 0.25rem;}
[class*="st-key-card-"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
[class*="st-key-card-"] [data-testid="stCaptionContainer"] {margin-bottom: 0; color: inherit; opacity: 1;}
[class*="st-key-card-"] p {margin-bottom: 0;}
[class*="st-key-card-"] :is(button, a) {padding-left: 0.25rem; padding-right: 0.25rem; white-space: nowrap;}
[class*="st-key-list-"] {gap: 0.5rem;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-card-"]) {
  border-color: rgba(128, 128, 128, 0.20);
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-panel-video) {
  background: rgba(128, 128, 128, 0.12); border-color: rgba(128, 128, 128, 0.20);
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-panel-pdf) {
  background: rgba(128, 128, 128, 0.05); border-color: rgba(128, 128, 128, 0.20);
}
@media (min-width: 641px) {
  [class*="st-key-list-"] {
    flex: none; height: calc(100vh - 21.5rem); overflow-y: auto; flex-wrap: nowrap; padding-right: 0.5rem;
  }
  [class*="st-key-list-"] > div {flex-shrink: 0;}
}
</style>"""


@st.cache_resource
def qdrant(url: str) -> QdrantClient:
    """One client, shared between users."""
    return QdrantClient(url=url, timeout=60)


def candidates_enabled() -> bool:
    """True when SEARCH_SHOW_CANDIDATES asks for the models under test. Unset or any other value means off."""
    return os.getenv("SEARCH_SHOW_CANDIDATES", "").strip().lower() in SWITCH_ON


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


def load_retrievers(profile_name: str, models_dir: str, qdrant_url: str) -> dict[str, Retriever]:
    """Returns the retrievers of the picked model, loading it if another model is loaded.

    The old model is released before the new one loads, so two are never in memory together. Each switch reloads
    (3-11 s measured on the dev VM). Users who pick different models at the same time wait for each other's load.
    A candidate is built with CANDIDATE_MIN_SCORE, because build_retrievers() refuses a model without a cutoff; the
    page passes the box's value with every search anyway.

    Raises:
        ValueError, OSError, ImportError: see build_retrievers(). The slot is then empty, so the next pick loads again.
    """
    slot, key = model_slot(), (profile_name, models_dir, qdrant_url)
    with slot.lock:
        if slot.key != key:
            slot.key = slot.retrievers = None
            gc.collect()  # free the old model now, before the new one is read; a search still running keeps its own
            return_freed_memory()
            min_score = CANDIDATE_MIN_SCORE if is_candidate(profile_name) else None
            with st.spinner("Loading the search model..."):
                slot.retrievers = build_retrievers(qdrant(qdrant_url), tuple(SECTIONS), PROFILES[profile_name],
                                                   os.path.join(models_dir, profile_name), min_score=min_score,
                                                   chunks_per_item=1)
            slot.key = key
        return slot.retrievers


@st.dialog("Video", width="large")
def play(card: Card) -> None:
    """Plays the video in a popup. The browser loads it from the content server, not from this app."""
    st.markdown(f"**{escape_markdown(card.title)}**")
    st.video(card.url, autoplay=True)


def show_card(card: Card, key: str) -> None:
    """Draws one result."""
    with st.container(border=True, key=f"card-{key}"):
        text, action = st.columns([4, 1], vertical_alignment="center")
        facts = [f":gray-background[{escape_markdown(tag)}]" for tag in (card.subject, card.chapter) if tag]
        if card.details:
            facts.append(f":gray[{escape_markdown(' · '.join(card.details))}]")
        text.markdown(f"**{escape_markdown(card.title)}**")
        text.caption(" ".join(facts))
        with action:
            if card.url is None:
                st.caption(f"Not available: {card.problem}")
            elif card.kind == VIDEO:
                if st.button("▶ Play", key=f"play-{key}", type="primary", use_container_width=True):
                    play(card)
            else:
                st.link_button("Open", card.url, type="primary", use_container_width=True)


def find(retriever: Retriever, question: str, min_score: float, max_items: int) -> list[ItemResult] | None:
    """Returns the results, or None when nothing of this kind is stored yet."""
    try:
        return retriever.search(question, min_score=min_score, items=max_items)
    except NotIndexedError:
        return None


def show_section(kind: str, items: list[ItemResult] | None, content_url: str) -> None:
    """Draws one kind of content: its name, how many are shown, and the cards."""
    with st.container(border=True, key=f"panel-{kind}"):
        st.markdown(f"##### {SECTIONS[kind]} ({len(items or [])})")
        with st.container(key=f"list-{kind}"):
            if not items:
                st.markdown("Not in the search index yet." if items is None else "No match found.")
            for item in items or []:
                show_card(make_card(item, content_url), key=f"{kind}-{item.item_id}")


def search_page() -> None:
    """The whole page."""
    st.markdown(STYLE, unsafe_allow_html=True)  # fixed text only, nothing from the data
    st.subheader("Search Looma")
    models_dir, qdrant_url = os.getenv("SEARCH_MODELS_DIR"), os.getenv("QDRANT_URL") or "http://localhost:46333"
    if not models_dir:
        st.error("Set SEARCH_MODELS_DIR to the folder with one folder per model. See docs/search-ui.md.")
        return
    try:
        ready = [profile.name for profile in ready_profiles(qdrant(qdrant_url), models_dir, tuple(SECTIONS),
                                                            include_candidates=candidates_enabled())]
    except Exception as error:  # Qdrant down or unreachable; any client error ends here
        st.error(f"Search is not working: can't reach Qdrant at {qdrant_url}: {error}")
        return
    if not ready:
        st.error(f"No search model is ready. Each needs its files in {models_dir}/<model> and its chunks stored in "
                 "Qdrant. See docs/search-ui.md.")
        return
    preferred = os.getenv("SEARCH_PROFILE") or "mpnet"
    profile = st.radio("Model", ready, index=ready.index(preferred) if preferred in ready else 0, horizontal=True,
                       key="model", format_func=lambda name: f"{name} (candidate)" if is_candidate(name) else name,
                       help="The question is embedded with this model and searched in its index only. "
                            "A (candidate) model is under test and has no measured minimum score.")
    # One box per model (its own key), so each model keeps its own value when you switch between them.
    # Scores of different models can't be compared, so each starts at its own measured cutoff (a candidate at 0.00).
    default = CANDIDATE_MIN_SCORE if is_candidate(profile) else PROFILES[profile].min_score
    if is_candidate(profile):
        st.warning(f"{profile} is a candidate under test: no minimum score has been measured for it, so the box "
                   f"starts at {CANDIDATE_MIN_SCORE:.2f} and every result is shown. Its scores can't be compared "
                   "with another model's. See docs/comparisons/embedding-models.md.")
    score_box, max_box, _ = st.columns([1, 1, 3])
    min_score = score_box.number_input(f"Minimum score ({profile})", 0.0, 1.0, default, 0.01, format="%.2f",
                                 key=f"min_score-{profile}",
                                 help="Results below this score are hidden.")
    # Shared by all models: how many cards fit is about the screen, not the model.
    max_items = max_box.number_input("Max results", 1, 100, MAX_ITEMS, 1, key="max_items",
                                     help="Top results shown in each column, after the minimum score cutoff.")
    if min_score != default and st.button(f"Reset to {default:.2f}"):
        del st.session_state[f"min_score-{profile}"]
        st.rerun()
    question = st.text_input("What do you want to learn?", placeholder="why are identical twins different")
    if not question.strip():
        return
    try:
        content_url = check_base_url(os.getenv("CONTENT_BASE_URL") or DEFAULT_CONTENT_URL)
        retrievers = load_retrievers(profile, models_dir, qdrant_url)
        results = {kind: find(retriever, question, min_score, max_items) for kind, retriever in retrievers.items()}
        total = sum(len(items or []) for items in results.values())
        st.caption(f"Showing {total} {'resource' if total == 1 else 'resources'}")
        for column, (kind, items) in zip(st.columns(len(results), gap="medium"), results.items()):
            with column:
                show_section(kind, items, content_url)
    except RetrievalError as error:
        st.error(f"This question can't be searched: {error}")
    except (ValueError, OSError, ImportError, ApiException) as error:
        st.error(f"Search is not working: {error}")


st.set_page_config(page_title="Search Looma", page_icon="🔎", layout="wide")
search_page()
