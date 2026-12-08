"""Streamlit Community Cloud entry: the Search page alone, with EmbeddingGemma only.

What: runs appai/pages/02_Search.py as a one-page app. On first start it downloads the one model it serves from
Hugging Face, at the revision pinned in embedding_profiles.py, and checks every file's SHA-256.
Why: the hosted demo for feedback. The other pages are left out (they need MongoDB, Ollama and LLM API keys), and the
model files are too big for GitHub (331 MB), so they are fetched at start.
How: Streamlit Cloud, main file path search_demo/app.py; it installs search_demo/requirements.txt. Locally:
    QDRANT_URL=http://localhost:46333 env/bin/streamlit run search_demo/app.py
Settings (environment; Streamlit puts root-level keys of its Secrets into the environment at start):
    QDRANT_URL (required), QDRANT_API_KEY (Qdrant Cloud), SEARCH_PROFILE (default embeddinggemma-2),
    SEARCH_MODELS_DIR (default ~/looma-models), SEARCH_SHOW_CANDIDATES (default 1 while the model has no cutoff),
    CONTENT_BASE_URL (default https://looma.website/content).
Side effects: writes the model files to SEARCH_MODELS_DIR/<profile>.
"""

import logging
import os
import runpy
import sys
import urllib.request
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent / "appai"
sys.path.insert(0, str(APP_DIR))  # the page imports `common.…`, as it does when appai/main.py runs it

from common.embedding_profiles import PROFILES, Profile, verify_model  # noqa: E402  (needs the path above)

DEMO_PROFILE = "embeddinggemma-2"
HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
logger = logging.getLogger(__name__)


def remote_path(name: str) -> str:
    """Where a pinned file lives in an onnx-community repo: ONNX files under onnx/, the rest at the top."""
    return f"onnx/{name}" if name.endswith((".onnx", ".onnx_data")) else name


@st.cache_resource(show_spinner=False)  # once per server process; no spinner, so set_page_config stays first
def download_model(profile_name: str, models_dir: str) -> None:
    """Downloads the files of the profile that are missing, then checks all of them against their pinned SHA-256.

    Raises:
        ValueError: a file is not the pinned one.
        OSError, urllib.error.URLError: a download failed.
    """
    profile: Profile = PROFILES[profile_name]
    target = Path(models_dir) / profile.name
    target.mkdir(parents=True, exist_ok=True)
    for name in profile.files:
        path = target / name
        if path.is_file():
            continue
        url = HF_URL.format(repo=profile.repo, revision=profile.revision, path=remote_path(name))
        logger.warning("downloading %s", url)
        partial = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)  # only whole files get the real name, so a stopped download is fetched again
    verify_model(profile, str(target))


os.environ.setdefault("SEARCH_PROFILE", DEMO_PROFILE)
os.environ.setdefault("SEARCH_MODELS_DIR", os.path.expanduser("~/looma-models"))
if PROFILES[os.environ["SEARCH_PROFILE"]].min_score is None:  # no measured cutoff yet: offered as a candidate
    os.environ.setdefault("SEARCH_SHOW_CANDIDATES", "1")
download_model(os.environ["SEARCH_PROFILE"], os.environ["SEARCH_MODELS_DIR"])
runpy.run_path(str(APP_DIR / "pages" / "02_Search.py"), run_name="__main__")
