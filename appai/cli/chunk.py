"""Chunk extracted PDF pages, video captions and other resources for the embedding step.

What: reads the output of the extraction steps, sends each item to its own chunker and writes one JSON record per
chunk plus a run report.
Why: all extraction steps feed one search; this is where they meet, with one format for the embedding step.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.chunk --input data/ingest/<run>/pages.jsonl --input <folder>/dataset.jsonl \\
        --profile e5-small --tokenizer <model folder>/tokenizer.json             # dry run
    ... --kind resource --write        # one kind of a mixed dataset.jsonl (embed_chunks takes one kind per run)
Inputs: JSON-lines files (--input, repeatable) and the embedding model's tokenizer.json (local file).
Outputs: with --write, <out>/<run_id>/chunks.jsonl and report.json (default out: data/chunks, gitignored).
Side effects: local files only. No MongoDB, no Qdrant, no network, no downloads.
Exit codes: 0 done; 1 done but some rows or items were rejected, or there was nothing to chunk; 2 a setting is wrong.
"""

import os

# LangChain sends run data to LangSmith when these are on; textbook text must stay on this machine.
os.environ["LANGCHAIN_TRACING_V2"] = os.environ["LANGSMITH_TRACING"] = "false"

import argparse
import datetime
import hashlib
import json
import logging
import re
import sys
from collections import Counter
from importlib.metadata import version

from ..common.chunk_sources import KINDS, PDF, load_sources
from ..common.chunking import SCHEMA, ChunkConfig, ChunkError, TokenCounter, build_chunk_chain
from ..common.embedding_profiles import PROFILES as MODELS

logger = logging.getLogger(__name__)

# Token limit and passage prefix of each model.
PROFILES = {name: (model.max_tokens, model.passage_prefix) for name, model in MODELS.items()}
DEFAULT_OUT_DIR = os.path.join("data", "chunks")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Chunk extracted Looma content (dry run unless --write).")
    parser.add_argument("--input", action="append", required=True, help="pages.jsonl or dataset.jsonl (repeatable)")
    parser.add_argument("--kind", choices=KINDS, help="chunk only this kind; the embed step takes one kind per run")
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True, help="embedding model")
    parser.add_argument("--tokenizer", required=True, help="that model's tokenizer.json")
    parser.add_argument("--target", type=int, default=ChunkConfig.target, help="chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=ChunkConfig.overlap, help="overlap in tokens")
    parser.add_argument("--write", action="store_true", help="write chunks.jsonl and report.json")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="output root")
    parser.add_argument("--run-id", help="override the generated run id")
    return parser.parse_args(argv)


def _sha256_file(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def write_run(out_root: str, run_id: str, lines: list[str], report: dict) -> str:
    """Writes chunks.jsonl and report.json atomically; never overwrites a run (raises ValueError)."""
    final, partial = os.path.join(out_root, run_id), os.path.join(out_root, run_id + ".partial")
    if os.path.exists(final) or os.path.exists(partial):
        raise ValueError(f"{final} already exists; choose another --run-id or remove it yourself")
    os.makedirs(partial)
    with open(os.path.join(partial, "chunks.jsonl"), "w", encoding="utf-8") as handle:
        handle.writelines(line + "\n" for line in lines)
    with open(os.path.join(partial, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.write("\n")
    os.rename(partial, final)
    return final


def run(args: argparse.Namespace) -> int:
    """Runs the chunking step; returns the exit code. Raises ValueError or OSError for a wrong setting."""
    max_tokens, prefix = PROFILES[args.profile]
    try:
        counter = TokenCounter(args.tokenizer, max_tokens, prefix)
    except Exception as error:  # the tokenizers library raises plain Exception for a missing or bad file
        raise ValueError(f"tokenizer {args.tokenizer}: {error}") from error
    config = ChunkConfig(args.profile, args.target, args.overlap)
    chain = build_chunk_chain(config, counter)
    now = datetime.datetime.now(datetime.timezone.utc)
    run_id = args.run_id or f"chunks-{now:%Y%m%dT%H%M%SZ}-{args.profile}"
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(f"--run-id {run_id!r}: use letters, digits, dot, dash and underscore")

    items, rejected = load_sources(args.input)
    left_out = Counter(item.kind for item in items if args.kind not in (None, item.kind))
    items = [item for item in items if args.kind in (None, item.kind)]
    documents, item_reports = [], []
    for item in items:
        try:
            chunks = chain.invoke(item)
        except ChunkError as error:
            rejected.append({"file": None, "line": None, "reason": "chunking_failed",
                             "detail": f"{item.item_id}:{item.lang}: {error}"})
            continue
        documents += chunks
        item_reports.append({"item_id": item.item_id, "source_type": item.kind, "lang": item.lang,
                             "rows": len(item.rows), "chunks": len(chunks)})
    lines = [json.dumps({**document.metadata, "text": document.page_content}, ensure_ascii=False, sort_keys=True)
             for document in documents]
    tokens = sorted(document.metadata["n_tokens"] for document in documents)
    report = {
        "run_id": run_id, "schema": SCHEMA, "dry_run": not args.write, "created_at": now.isoformat(timespec="seconds"),
        "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
        "versions": {name: version(name) for name in ("langchain-core", "langchain-text-splitters", "tokenizers")},
        "config": {"profile": args.profile, "max_tokens": max_tokens, "prefix": prefix, "target": config.target,
                   "overlap": config.overlap},
        "kind": args.kind,  # None: every kind of the input
        "tokenizer_sha256": _sha256_file(args.tokenizer),
        "inputs": [{"path": path, "sha256": _sha256_file(path)} for path in args.input],
        "counts": {
            "items": len(item_reports), "chunks": len(documents), "left_out_items": dict(left_out),
            "chunks_by_source_type": dict(Counter(d.metadata["source_type"] for d in documents)),
            "review_status": dict(Counter(d.metadata["review_status"] for d in documents)),
            "grade_source": dict(Counter(str(d.metadata["grade_source"]) for d in documents)),
            "rejected": dict(Counter(entry["reason"] for entry in rejected))},
        "tokens": {"max": tokens[-1], "median": tokens[len(tokens) // 2], "min": tokens[0]} if tokens else None,
        "empty_pages": [{"item_id": item.item_id, "pdf_page": row["source"]["pdf_page"]} for item in items
                        if item.kind == PDF for row in item.rows if not row["text"].strip()],
        "items": item_reports, "rejected": rejected,
        "content_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()}
    written = write_run(args.out, run_id, lines, report) if args.write else "dry-run (nothing written)"
    print(f"run_id={run_id} items={len(item_reports)} chunks={report['counts']['chunks_by_source_type']} "
          f"tokens={report['tokens']} left_out={dict(left_out)} rejected={report['counts']['rejected']} "
          f"output={written}")
    return 1 if rejected or not documents else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
