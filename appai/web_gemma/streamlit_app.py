"""Entry point of the EmbeddingGemma 2 Search demo (app #2): the Search page alone, with EmbeddingGemma 2 int8 only.

What: runs appai/pages/02_Search.py unchanged, in local mode with EmbeddingGemma 2 int8 as the only model offered
(SEARCH_ALLOWED_PROFILES) and the public caps on (SEARCH_PUBLIC). It first copies QDRANT_URL, QDRANT_API_KEY and
CONTENT_BASE_URL from the environment or, when the environment lacks them, from the app's Streamlit secrets; if a
required one is missing it says which and stops, before any Qdrant client is made or any file is downloaded. Then it
makes sure the model's pinned files are in the model folder, downloading only those missing or different, at the
pinned revision, and checks each file's sha256; a failed download or a wrong file stops the page with a message.
Why: feat/p5-20-demo-embeddinggemma. EmbeddingGemma 2 int8 is the proposed primary model of the six checks
(docs/experiments/2026-12-09-six-checks-corpus-v2.md). Qdrant Cloud has no inference model for it, so the app embeds
the questions itself with the same int8 files that built the stored vectors. The demo shares the live e5-small demo's
Qdrant Cloud cluster (the user's decision, 2026-12-09), so it is held to EmbeddingGemma 2's two collections: the
allowlist here, and only those collections published for it (appai/cli/publish_index.py). Memory: the page with this
model peaked at 774 MiB in a clean install under a 1 GB cap (gate G0 of
docs/experiments/2026-12-09-demo-embeddinggemma.md; Streamlit Community Cloud gives about 1 GB).
How: on Streamlit Community Cloud, branch feat/p5-20-demo-embeddinggemma, main file path
appai/web_gemma/streamlit_app.py and Python 3.12; it installs appai/web_gemma/requirements.txt (next to this file).
Locally, from the repository root:
    QDRANT_URL=... QDRANT_API_KEY=... streamlit run appai/web_gemma/streamlit_app.py
Setup and checks: docs/deploy-public-demo.md.
Inputs: QDRANT_URL and QDRANT_API_KEY (required; a read-only key, never the manage key), CONTENT_BASE_URL (optional;
the page defaults to looma.website), SEARCH_MODELS_DIR (optional; default DEFAULT_MODELS_DIR).
Outputs: the Search page.
Side effects: sets the page's settings in this process's environment; on the first start (or after a restart that
lost the files) downloads about 346 MB from Hugging Face into the model folder; the page then reads Qdrant Cloud.
Writes nothing else.
"""

import logging
import os
import runpy
import sys
from collections.abc import Callable, Mapping, MutableMapping

import huggingface_hub
import streamlit as st

APPAI = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APPAI not in sys.path:
    sys.path.insert(0, APPAI)  # the page and this file import `common.*`, as under appai/main.py

from common.embedding_profiles import PROFILES, Profile, sha256_file  # noqa: E402  (needs the path above)

logger = logging.getLogger(__name__)
PAGE = os.path.join(APPAI, "pages", "02_Search.py")
MODEL = "embeddinggemma-2-int8"  # the only model this demo offers and searches with
REQUIRED = ("QDRANT_URL", "QDRANT_API_KEY")
OPTIONAL = ("CONTENT_BASE_URL",)
# Outside the repository checkout, so a downloaded model never shows up as a change in it.
DEFAULT_MODELS_DIR = os.path.join(os.path.expanduser("~"), ".cache", "looma-models")


class ModelDownloadError(Exception):
    """The model's pinned files can't be put in the model folder."""


def apply_settings(secrets: Mapping[str, object], environ: MutableMapping[str, str]) -> list[str]:
    """Puts the page's settings in `environ`: local and public mode, EmbeddingGemma 2 only, and the Qdrant settings.

    The mode and model are forced: this entry exists for this one model, so a stray SEARCH_INFERENCE=cloud or
    SEARCH_ALLOWED_PROFILES=e5-small in the deploy could only search another model's collections. A Qdrant setting
    already in `environ` wins over the secrets (as for any environment setting); values are trimmed, because a key
    pasted from a web page often ends in a newline and Qdrant would refuse it.

    Args:
        secrets: the app's Streamlit secrets, or {} when there are none.
        environ: the environment to fill, normally os.environ.

    Returns:
        The required settings still missing or empty, in REQUIRED order; [] when the page can run.
    """
    environ.update(SEARCH_INFERENCE="local", SEARCH_PROFILE=MODEL, SEARCH_ALLOWED_PROFILES=MODEL, SEARCH_PUBLIC="1",
                   # No cutoff has been measured for this model yet (min_score None), so the page offers it as a
                   # "(candidate)" with its score box at 0.00 and a note; without this it would offer nothing.
                   SEARCH_SHOW_CANDIDATES="1",
                   SEARCH_MODELS_DIR=(environ.get("SEARCH_MODELS_DIR") or "").strip() or DEFAULT_MODELS_DIR)
    for name in REQUIRED + OPTIONAL:
        value = (environ.get(name) or "").strip() or str(secrets.get(name) or "").strip()
        if value:
            environ[name] = value
        else:
            environ.pop(name, None)
    return [name for name in REQUIRED if not environ.get(name)]


def fetch_model(profile: Profile, models_dir: str, download: Callable[..., str] | None = None) -> str:
    """Puts the model's pinned files in <models_dir>/<model>, downloading only the ones missing or different.

    Each file comes from the profile's repository at its pinned revision, and its sha256 must be the pinned one: the
    stored vectors were made with exactly these files. A file that doesn't match is deleted, so the next start
    downloads it again instead of loading it.

    Args:
        profile: the model.
        models_dir: folder with one folder per model.
        download: replaces huggingface_hub.hf_hub_download (tests); same keyword arguments.

    Returns:
        The model's folder.

    Raises:
        ModelDownloadError: a download failed, or a file still doesn't match its pinned sha256.
    """
    download = download or huggingface_hub.hf_hub_download
    folder = os.path.join(models_dir, profile.name)
    for path, expected in profile.files.items():
        target = os.path.join(folder, path)
        if os.path.isfile(target) and sha256_file(target) == expected:
            continue
        try:
            download(repo_id=profile.repo, filename=path, revision=profile.revision, local_dir=folder)
        except (OSError, ValueError) as error:  # network, HTTP (requests' errors are OSErrors), disk, bad revision
            raise ModelDownloadError(f"{path} of {profile.repo}@{profile.revision} can't be downloaded: "
                                     f"{error}") from error
        found = sha256_file(target) if os.path.isfile(target) else None
        if found != expected:
            if found is not None:
                os.remove(target)
            raise ModelDownloadError(f"{path} of {profile.repo}@{profile.revision} doesn't match its pinned "
                                     f"sha256 ({'missing after the download' if found is None else found})")
    return folder


@st.cache_resource(show_spinner=False)
def ensure_model(models_dir: str) -> str:
    """fetch_model() once per server process. A failure is not cached, so the next visit tries again.

    No spinner: the page's st.set_page_config() must be the first Streamlit element (streamlit 1.41.1 raises
    otherwise), so nothing can be drawn before the page runs. The first visit after a cold start therefore waits on
    a blank page while about 346 MB download; the time is in docs/experiments/2026-12-09-demo-embeddinggemma.md (G5).
    """
    logger.warning("getting %s ready in %s (downloads only missing or changed files)", MODEL, models_dir)
    folder = fetch_model(PROFILES[MODEL], models_dir)
    logger.warning("%s ready", MODEL)
    return folder


def read_secrets() -> dict[str, object]:
    """The app's Streamlit secrets, or {} when it has no secrets file.

    load_if_toml_exists() is asked first because reading st.secrets without a file draws Streamlit's own error box on
    the page (streamlit 1.41.1, runtime/secrets.py) next to ours. A malformed file still raises, so it is not hidden.
    (The same as appai/web/streamlit_app.py; repeated here so the two demos' entries don't depend on each other.)
    """
    if not st.secrets.load_if_toml_exists():
        return {}
    return dict(st.secrets)


def main() -> None:
    """Checks the settings and the model files, then runs the Search page as if Streamlit had started it."""
    missing = apply_settings(read_secrets(), os.environ)
    if missing:
        st.error(f"The search demo is not set up: {' and '.join(missing)} missing from the app's secrets. "
                 "See docs/deploy-public-demo.md.")
        st.stop()
    try:
        ensure_model(os.environ["SEARCH_MODELS_DIR"])
    except ModelDownloadError as error:  # the details (file, revision, cause) go to the app's log
        logger.error("%s", error)
        st.error("The search model can't be downloaded right now, so search is not working. Try again in a few "
                 "minutes.")
        st.stop()
    runpy.run_path(PAGE, run_name="__main__")


if __name__ == "__main__":  # Streamlit runs the main file as __main__; the unit tests import it without running it
    main()
