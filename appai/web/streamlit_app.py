"""Entry point of the public Search demo: the Search page alone, with Qdrant Cloud embedding the questions.

What: runs appai/pages/02_Search.py unchanged, always in cloud mode (SEARCH_INFERENCE=cloud). It first copies the
settings below from the environment or, when the environment lacks them, from the app's Streamlit secrets; if a
required one is missing it says which and stops, before any Qdrant client is made.
Why: feat/p5-17-public-search-demo, so anyone can try the search, play the videos and open the PDFs without a Looma
device. Streamlit Community Cloud gives about 1 GB of RAM; the page with the local e5-small model used 1,179 MiB
(measured 2026-12-07), so the question is embedded by Qdrant Cloud Inference instead and no model is installed.
How: on Streamlit Community Cloud, main file path appai/web/streamlit_app.py and Python 3.12; it installs
appai/web/requirements.txt (next to this file). Locally, from the repository root:
    QDRANT_URL=... QDRANT_API_KEY=... streamlit run appai/web/streamlit_app.py
Setup and checks: docs/deploy-public-demo.md.
Inputs: QDRANT_URL and QDRANT_API_KEY (required; a read-only key, never the manage key), CONTENT_BASE_URL (optional;
the page defaults to looma.website).
Outputs: the Search page.
Side effects: sets those variables and SEARCH_INFERENCE in this process's environment; the page then reads Qdrant
Cloud. Writes nothing.
"""

import os
import runpy
import sys
from collections.abc import Mapping, MutableMapping

import streamlit as st

APPAI = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAGE = os.path.join(APPAI, "pages", "02_Search.py")
REQUIRED = ("QDRANT_URL", "QDRANT_API_KEY")
OPTIONAL = ("CONTENT_BASE_URL",)


def apply_settings(secrets: Mapping[str, object], environ: MutableMapping[str, str]) -> list[str]:
    """Puts the page's settings in `environ` for cloud mode.

    Cloud mode is forced: this entry has no model files, so a stray SEARCH_INFERENCE=local could only fail.
    A value already in `environ` wins over the secrets (as for any environment setting); values are trimmed, because a
    key pasted from a web page often ends in a newline and Qdrant would refuse it.

    Args:
        secrets: the app's Streamlit secrets, or {} when there are none.
        environ: the environment to fill, normally os.environ.

    Returns:
        The required settings still missing or empty, in REQUIRED order; [] when the page can run.
    """
    environ["SEARCH_INFERENCE"] = "cloud"
    for name in REQUIRED + OPTIONAL:
        value = (environ.get(name) or "").strip() or str(secrets.get(name) or "").strip()
        if value:
            environ[name] = value
        else:
            environ.pop(name, None)
    return [name for name in REQUIRED if not environ.get(name)]


def read_secrets() -> dict[str, object]:
    """The app's Streamlit secrets, or {} when it has no secrets file.

    load_if_toml_exists() is asked first because reading st.secrets without a file draws Streamlit's own error box on
    the page (streamlit 1.41.1, runtime/secrets.py) next to ours. A malformed file still raises, so it is not hidden.
    """
    if not st.secrets.load_if_toml_exists():
        return {}
    return dict(st.secrets)


def main() -> None:
    """Checks the settings, then runs the Search page as if Streamlit had started it."""
    if APPAI not in sys.path:
        sys.path.insert(0, APPAI)  # the page imports `common.*`, as under appai/main.py
    missing = apply_settings(read_secrets(), os.environ)
    if missing:
        st.error(f"The search demo is not set up: {' and '.join(missing)} missing from the app's secrets. "
                 "See docs/deploy-public-demo.md.")
        st.stop()
    runpy.run_path(PAGE, run_name="__main__")


if __name__ == "__main__":  # Streamlit runs the main file as __main__; the unit tests import it without running it
    main()
