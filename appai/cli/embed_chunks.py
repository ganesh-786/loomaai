"""Embed one chunking run (PDFs, videos or other resources) and write its vectors.

What: checks the chunks and the model, embeds every chunk, checks the vectors and writes them with a manifest.
Why: vectors are tested as files before any database is involved, and one run holds one kind, so the PDF, video and
resource indexes are built separately.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.embed_chunks --chunks data/chunks/<run> --profile e5-small --model-dir <folder>   # dry run
    ... --write                                                                                # writes the output
    ... --text-variant full                                       # embeds title, subject, grade and topics too
Inputs: a run folder of appai/cli/chunk.py and a local model folder (pinned files, appai/common/embedding_profiles.py).
Outputs: with --write, <out>/<run_id>/chunks.jsonl (an exact copy), vectors.npy and manifest.json (default out:
data/vectors, gitignored). Row i of vectors.npy belongs to line i of chunks.jsonl. The manifest names the text variant
and the chunk set, because vectors of different texts or chunk sizes must not share an index.
Side effects: local files only. No MongoDB, no Qdrant, no network, no downloads.
Exit codes: 0 done; 1 the chunks or the vectors failed a check; 2 a setting is wrong.
"""

import os

# Set before any model library is imported: a missing model must fail, not be downloaded.
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import datetime
import json
import logging
import platform
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from ..common.chunk_embeddings import (CHUNKS_FILE, MANIFEST_FILE, VECTORS_FILE, VECTORS_SCHEMA, EmbeddingError,
                                       check_vectors, embed_chunks, load_embeddings, read_chunks, read_vectors)
from ..common.embedding_inputs import CONTEXT, HEADER_METHOD, TEXT, VARIANTS
from ..common.embedding_profiles import PROFILES, sha256_file
from .chunk import RUN_ID

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = os.path.join("data", "vectors")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Embed one chunking run (dry run unless --write).")
    parser.add_argument("--chunks", required=True, help="run folder of appai.cli.chunk")
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True, help="embedding model")
    parser.add_argument("--model-dir", required=True, help="folder with that model's pinned files")
    parser.add_argument("--text-variant", choices=VARIANTS, default=TEXT,
                        help="what is embedded: the text alone, with its title, or with all metadata")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--write", action="store_true", help="write the vectors and the manifest")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="output root")
    parser.add_argument("--run-id", help="override the generated run id")
    return parser.parse_args(argv)


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:  # a copied-in package has no metadata
        return str(getattr(sys.modules.get(package), "__version__", "unknown"))


def write_run(final: str, chunks_file: str, vectors: np.ndarray, manifest: dict) -> None:
    """Writes a run next to its final place, reads it back, then renames it, so a finished folder is a whole one."""
    partial = final + ".partial"
    os.makedirs(partial)
    shutil.copyfile(chunks_file, os.path.join(partial, CHUNKS_FILE))
    vectors_file = os.path.join(partial, VECTORS_FILE)
    with open(vectors_file, "wb") as handle:
        np.save(handle, vectors, allow_pickle=False)
    manifest["vectors"]["sha256"] = sha256_file(vectors_file)
    with open(os.path.join(partial, MANIFEST_FILE), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.write("\n")
    if not np.array_equal(read_vectors(partial)[1], vectors):
        raise EmbeddingError(f"{partial}: the written vectors differ from the computed ones")
    os.rename(partial, final)


def run(args: argparse.Namespace) -> int:
    """Runs the embedding step; returns the exit code.

    Raises:
        EmbeddingError: the chunks or the vectors failed a check.
        ValueError, OSError, ImportError: a setting is wrong.
    """
    profile = PROFILES[args.profile]
    now = datetime.datetime.now(datetime.timezone.utc)
    run_id = args.run_id or f"vectors-{now:%Y%m%dT%H%M%SZ}-{args.profile}-{args.text_variant}"
    final = os.path.join(args.out, run_id)
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(f"--run-id {run_id!r}: use letters, digits, dot, dash and underscore")
    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    if args.write and (os.path.exists(final) or os.path.exists(final + ".partial")):
        raise ValueError(f"{final} already exists; choose another --run-id or remove it yourself")

    model = load_embeddings(profile, args.model_dir, args.threads)
    chunks_file = os.path.join(args.chunks, CHUNKS_FILE)
    chunks_sha256 = sha256_file(chunks_file)  # before reading, so a later change shows when the copy is read back
    chunks = read_chunks(args.chunks, profile, os.path.join(args.model_dir, "tokenizer.json"), args.text_variant)
    # Chunks of contextualize_chunks.py carry their own header, so their vectors are not "text" vectors.
    embedded = CONTEXT if any("context" in chunk for chunk in chunks) else args.text_variant
    started = time.monotonic()
    vectors = check_vectors(embed_chunks(model, chunks, profile, args.text_variant), len(chunks), profile)
    seconds = round(time.monotonic() - started, 1)

    if args.write:
        packages = ("numpy", "tokenizers", "langchain-core", *profile.packages)
        with open(os.path.join(args.chunks, "report.json"), encoding="utf-8") as handle:
            chunk_report = json.load(handle)
        write_run(final, chunks_file, vectors, {
            "schema": VECTORS_SCHEMA, "run_id": run_id, "created_at": now.isoformat(timespec="seconds"),
            "code_commit": os.environ.get("CODE_COMMIT", "unknown"), "source_type": chunks[0]["source_type"],
            "count": len(chunks), "profile": asdict(profile), "distance": "cosine",
            "versions": {"python": platform.python_version(), **{name: _version(name) for name in packages}},
            # x86 and ARM round differently, so vectors are only bit-identical on the same machine type.
            "machine": platform.machine(), "threads": args.threads, "seconds": seconds,
            "chunks": {"run_id": chunk_report.get("run_id"), "sha256": chunks_sha256, "chunker": chunks[0]["chunker"],
                       "chunk_set": chunk_report.get("chunk_set")},
            "embedded_text": {"variant": embedded, "header": HEADER_METHOD},
            "review_status": dict(Counter(str(chunk.get("review_status")) for chunk in chunks)),
            "vectors": {"shape": list(vectors.shape), "dtype": str(vectors.dtype)}})
    print(f"run_id={run_id} kind={chunks[0]['source_type']} chunks={len(chunks)} model={profile.name} "
          f"text_variant={embedded} dims={profile.dims} seconds={seconds} "
          f"output={final if args.write else 'dry-run (nothing written)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        return run(args)
    except EmbeddingError as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, ImportError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
