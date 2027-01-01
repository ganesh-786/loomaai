"""Store one embedding run in a vector database.

What: checks the run, writes one point per chunk (id, vector, metadata) and reads every point back.
Why: the embedding step only writes files; search needs them in a vector database.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.index_chunks --vectors data/vectors/<run>                 # dry run
    ... --write                                                                   # writes to the database
Inputs: a run folder of appai/cli/embed_chunks.py and a database: --store, Qdrant by default (docs/qdrant.md; the
others are in docs/vector-stores.md).
Outputs: with --write, points in the collection chunks-<kind>-<model>-<revision>.
Side effects: the database only, and only that collection. Points are deleted only with --write --delete-stale. No
MongoDB.
Exit codes: 0 done; 1 the run or the stored points failed a check; 2 a setting is wrong or the database can't be
reached.
"""

import argparse
import logging
import os
import sys

from ..common.chunk_index import (ChunkIndexError, check_collection, delete_points, ensure_collection, load_run,
                                  stored_ids, upsert, verify)
from ..common.stores import DEFAULT_STORE, STORES, VectorStore, open_store, store_class
from ..common.stores.folder import STORES_DIR

logger = logging.getLogger(__name__)

TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "60"))  # seconds


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Store one embedding run in a vector database (dry run unless --write).")
    parser.add_argument("--vectors", required=True, help="run folder of appai.cli.embed_chunks")
    parser.add_argument("--store", choices=sorted(STORES), default=DEFAULT_STORE,
                        help=f"vector database (default: {DEFAULT_STORE})")
    parser.add_argument("--url", default=None,
                        help="address of the database, or its folder (default: the store's own: QDRANT_URL for "
                             f"qdrant, {STORES_DIR}/<store> for the others)")
    parser.add_argument("--write", action="store_true", help="write the points")
    parser.add_argument("--delete-stale", action="store_true",
                        help="with --write: delete old points of the same items that this run no longer has")
    args = parser.parse_args(argv)
    set_store_url(parser, args)
    return args


def set_store_url(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Without --url, uses the default address of --store. Ends the command when the store's package is missing."""
    try:
        store = store_class(args.store)
    except ImportError as error:
        parser.error(f"--store {args.store} can't be used: {error}")
    args.url = args.url or store.default_url()


def run(args: argparse.Namespace, store: VectorStore) -> int:
    """Runs the step; returns the exit code.

    Raises:
        ChunkIndexError: the run or the stored points failed a check.
        OSError, or one of store.errors: a file is missing, or the database failed.
    """
    index_run = load_run(args.vectors)
    exists = check_collection(store, index_run)
    stored, stale = stored_ids(store, index_run) if exists else (set(), set())
    deleted = 0
    if args.write:
        ensure_collection(store, index_run)
        upsert(store, index_run)
        verify(store, index_run)
        if args.delete_stale:  # after verify, so old points go only when the new ones are safely stored
            delete_points(store, index_run, stale)
            deleted = len(stale)
        store.tidy(index_run.collection)
    if len(stale) > deleted:
        logger.warning("%d stale points of the same items stay in search; remove them with --write --delete-stale",
                       len(stale) - deleted)
    total = store.count(index_run.collection) if exists or args.write else 0
    chunks = len(index_run.chunks)
    print(f"collection={index_run.collection} chunks={chunks} dims={index_run.profile.dims} "
          f"new={chunks - len(stored)} replaced={len(stored)} stale={len(stale)} deleted={deleted} "
          f"points_in_collection={total} "
          f"output={'written and verified' if args.write else 'dry-run (nothing written)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    store_errors = store_class(args.store).errors
    try:
        return run(args, open_store(args.store, args.url, TIMEOUT))
    except ChunkIndexError as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, *store_errors) as error:
        logger.error("%s: %s", args.url if isinstance(error, store_errors) else "setting", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
