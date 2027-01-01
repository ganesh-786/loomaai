"""Search the stored chunks from the terminal.

What: embeds a question, searches Qdrant and prints the best chunks by video or PDF, with a link to open each.
Why: shows what search returns before the app uses it.
How:
    python -m appai.cli.search_chunks "what is a Punnett square" --profile mpnet --model-dir <folder>
Inputs: a question, the local model folder, and a Qdrant collection of appai/cli/index_chunks.py.
Outputs: text on the terminal.
Side effects: none. Reads local files and Qdrant; no downloads.
Exit codes: 0 done (also when nothing was found); 1 the question can't be searched; 2 a setting is wrong or Qdrant
can't be reached.
"""

import os

# Set before any model library is imported: a missing model must fail, not be downloaded.
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import logging
import sys

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from ..common.chunk_sources import PDF, VIDEO
from ..common.content_resolver import DEFAULT_CONTENT_URL, ContentPathError, check_base_url, resolve_url
from ..common.embedding_profiles import PROFILES
from ..common.retrieval import RetrievalConfig, RetrievalError, SearchFilters, build_retriever
from ..common.stores.qdrant_store import QdrantStore
from .index_chunks import TIMEOUT

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Search the stored chunks.")
    parser.add_argument("question")
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True, help="model the chunks were embedded with")
    parser.add_argument("--model-dir", required=True, help="folder with that model's pinned files")
    parser.add_argument("--kind", choices=(VIDEO, PDF), default=VIDEO, help="content to search")
    parser.add_argument("--min-score", type=float, help="cutoff (default: the model's own)")
    parser.add_argument("--items", type=int, default=RetrievalConfig.items, help="most videos or PDFs")
    parser.add_argument("--chunks-per-item", type=int, default=RetrievalConfig.chunks_per_item,
                        help="most chunks of each")
    parser.add_argument("--lang", help="only this language, such as en")
    parser.add_argument("--ch-id", help="only this chapter, such as 10S04")
    parser.add_argument("--url", default=QdrantStore.default_url(), help="Qdrant (default: QDRANT_URL)")
    parser.add_argument("--content-url", default=os.getenv("CONTENT_BASE_URL") or DEFAULT_CONTENT_URL,
                        help="where Looma's content folder is served (default: CONTENT_BASE_URL, then looma.website)")
    return parser.parse_args(argv)


def link(chunk: dict, content_url: str) -> str:
    """The chunk's URL, or why there is none. One bad chunk must not hide the other results."""
    try:
        return resolve_url(chunk, content_url)
    except ContentPathError as error:
        return f"no link ({error})"


def run(args: argparse.Namespace) -> int:
    """Searches and prints; returns the exit code."""
    check_base_url(args.content_url)  # before the model is loaded
    retriever = build_retriever(QdrantClient(url=args.url, timeout=TIMEOUT), args.kind, PROFILES[args.profile],
                                args.model_dir, args.min_score, items=args.items,
                                chunks_per_item=args.chunks_per_item)
    results = retriever.search(args.question, SearchFilters(args.lang, args.ch_id))
    if not results:
        print("No result reached the minimum score.")
    for number, item in enumerate(results, start=1):
        print(f"{number}. {item.title} (score {item.score:.3f}, item {item.item_id})")
        print(f"   Open: {link(item.chunks[0].metadata, args.content_url)}")
        for chunk in item.chunks:
            print(f"   [{chunk.score:.3f}] chunk {chunk.metadata['chunk_no']} of {chunk.metadata['chunk_count']}: "
                  f"{' '.join(chunk.text.split())[:200]}...")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        return run(args)
    except RetrievalError as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, ImportError, ApiException) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
