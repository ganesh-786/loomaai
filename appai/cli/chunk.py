"""Chunk extracted PDF pages, video captions and other resources for the embedding step.

What: reads the output of the extraction steps, sends each item to its own chunker and writes one JSON record per
chunk plus a run report.
Why: all extraction steps feed one search; this is where they meet, with one format for the embedding step.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.chunk --input data/ingest/<run>/pages.jsonl --input <folder>/dataset.jsonl \\
        --profile e5-small --tokenizer <model folder>/tokenizer.json             # dry run
    ... --write                                                                   # writes the output
    ... --kind resource --write        # one kind of a mixed dataset.jsonl (embed_chunks takes one kind per run)
    ... --chunk-set corpus5-200 --also-fits <profile>=<tokenizer.json>            # one set shared by two models
    A shared set is cut with --profile's token counter; --also-fits checks that every chunk also fits another model
    with HEADER_ROOM tokens to spare, and stops the run otherwise, because that model would silently drop the rest.
Inputs: JSON-lines files (--input, repeatable) and the embedding model's tokenizer.json (local file).
Outputs: with --write, <out>/<run_id>/chunks.jsonl and report.json (default out: data/chunks, gitignored).
Side effects: local files only. No MongoDB, no Qdrant, no network, no downloads.
Exit codes: 0 done; 1 done but some rows or items were rejected, or there was nothing to chunk; 2 a setting is wrong
    or a chunk doesn't fit a model named in --also-fits.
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

from langchain_core.documents import Document

from ..common.chunk_sources import KINDS, PDF, load_sources
from ..common.chunking import SCHEMA, ChunkConfig, ChunkError, TokenCounter, build_chunk_chain
from ..common.embedding_profiles import PROFILES as MODELS

logger = logging.getLogger(__name__)

# Token limit and passage prefix of each model.
PROFILES = {name: (model.max_tokens, model.passage_prefix) for name, model in MODELS.items()}
DEFAULT_OUT_DIR = os.path.join("data", "chunks")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")
CHUNK_SET = re.compile(r"[a-z0-9][a-z0-9-]{0,40}")   # it becomes part of an index name, so no spaces, dots or capitals
HEADER_ROOM = 50    # tokens kept free for a title, subject and topics header (at most 33 on corpus v5, 2026-12-28)
HEADER_TOO_LONG = "too_long"   # table_header_source of a chunk whose table header doesn't fit a model
SHORT_TOKENS = 30   # chunks under this are listed for review: 11 of 4,270 on corpus v5 (2026-12-28)
NEEDED = ("main_subject", "grades", "title", "pdf_pages")   # every PDF chunk should have these; gaps are counted


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Chunk extracted Looma content (dry run unless --write).")
    parser.add_argument("--input", action="append", required=True, help="pages.jsonl or dataset.jsonl (repeatable)")
    parser.add_argument("--kind", choices=KINDS, help="chunk only this kind; the embed step takes one kind per run")
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True, help="embedding model")
    parser.add_argument("--tokenizer", required=True, help="that model's tokenizer.json")
    parser.add_argument("--target", type=int, default=ChunkConfig.target, help="chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=ChunkConfig.overlap, help="overlap in tokens")
    parser.add_argument("--chunk-set", help="name of this set of chunks, e.g. corpus5-200; recorded in the report")
    parser.add_argument("--also-fits", action="append", default=[], metavar="PROFILE=TOKENIZER",
                        help="another model that will embed these chunks; every chunk must fit it (repeatable)")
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


def _counter(profile: str, tokenizer: str) -> TokenCounter:
    """The token counter of a model; raises ValueError for a tokenizer file that can't be read."""
    try:
        return TokenCounter(tokenizer, *PROFILES[profile])
    except Exception as error:  # the tokenizers library raises plain Exception for a missing or bad file
        raise ValueError(f"tokenizer {tokenizer}: {error}") from error


def parse_also_fits(specs: list[str]) -> dict[str, str]:
    """Reads "<profile>=<tokenizer.json>" values into {profile: tokenizer}; raises ValueError for anything else."""
    found: dict[str, str] = {}
    for spec in specs:
        profile, _, tokenizer = spec.partition("=")
        if profile not in PROFILES or not tokenizer or profile in found:
            raise ValueError(f"--also-fits {spec!r}: use <profile>=<tokenizer.json>, once per profile")
        found[profile] = tokenizer
    return found


def check_fit(texts: list[str], profile: str, counter: TokenCounter) -> dict:
    """Measures the chunks with another model's counter.

    Returns:
        {"largest" (tokens of the largest chunk), "max_tokens", "header_room"}.

    Raises:
        ValueError: a chunk plus HEADER_ROOM is over that model's limit.
    """
    sizes = [counter.full(text) for text in texts]
    room = counter.max_tokens - HEADER_ROOM
    over = sum(size > room for size in sizes)
    if over:
        raise ValueError(f"{over} of {len(sizes)} chunks have over {room} tokens for {profile} (largest {max(sizes)}, "
                         f"limit {counter.max_tokens}, {HEADER_ROOM} kept for a header); use a smaller --target")
    return {"largest": max(sizes, default=0), "max_tokens": counter.max_tokens, "header_room": HEADER_ROOM}


def drop_long_table_headers(documents: list[Document], counters: list[TokenCounter]) -> None:
    """Removes a table header that doesn't fit next to its chunk, with HEADER_ROOM to spare, in every model.

    For all models at once, so that they embed the same text. The rows stay searchable without the header.
    """
    for document in documents:
        header = document.metadata.get("table_header")
        if header and any(counter.full(f"{header}\n{document.page_content}") > counter.max_tokens - HEADER_ROOM
                          for counter in counters):
            document.metadata.update(table_header=None, table_header_source=HEADER_TOO_LONG)


def run(args: argparse.Namespace) -> int:
    """Runs the chunking step; returns the exit code. Raises ValueError or OSError for a wrong setting."""
    max_tokens, prefix = PROFILES[args.profile]
    counter = _counter(args.profile, args.tokenizer)
    also_fits = parse_also_fits(args.also_fits)
    other_counters = {profile: _counter(profile, tokenizer) for profile, tokenizer in also_fits.items()}
    if args.chunk_set is not None and not CHUNK_SET.fullmatch(args.chunk_set):
        raise ValueError(f"--chunk-set {args.chunk_set!r}: use small letters, digits and dash")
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
    drop_long_table_headers(documents, [counter, *other_counters.values()])
    lines = [json.dumps({**document.metadata, "text": document.page_content}, ensure_ascii=False, sort_keys=True)
             for document in documents]
    fits = {profile: {**check_fit([d.page_content for d in documents], profile, other),
                      "tokenizer_sha256": _sha256_file(also_fits[profile])}
            for profile, other in other_counters.items()}
    pdf_chunks = [document.metadata for document in documents if document.metadata["source_type"] == PDF]
    tokens = sorted(document.metadata["n_tokens"] for document in documents)
    report = {
        "run_id": run_id, "schema": SCHEMA, "dry_run": not args.write, "created_at": now.isoformat(timespec="seconds"),
        "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
        "versions": {name: version(name) for name in ("langchain-core", "langchain-text-splitters", "tokenizers")},
        "config": {"profile": args.profile, "max_tokens": max_tokens, "prefix": prefix, "target": config.target,
                   "overlap": config.overlap},
        "kind": args.kind,  # None: every kind of the input
        "tokenizer_sha256": _sha256_file(args.tokenizer),
        "chunk_set": args.chunk_set, "also_fits": fits,
        "inputs": [{"path": path, "sha256": _sha256_file(path)} for path in args.input],
        "counts": {
            "items": len(item_reports), "chunks": len(documents), "left_out_items": dict(left_out),
            "chunks_by_source_type": dict(Counter(d.metadata["source_type"] for d in documents)),
            "review_status": dict(Counter(d.metadata["review_status"] for d in documents)),
            "grade_source": dict(Counter(str(d.metadata["grade_source"]) for d in documents)),
            "main_subject": dict(Counter(str(chunk["main_subject"]) for chunk in pdf_chunks)),
            "sample_passed": dict(Counter(str(chunk["sample_passed"]) for chunk in pdf_chunks)),
            "missing_metadata": dict(Counter(field for chunk in pdf_chunks for field in NEEDED if not chunk[field])),
            "table_header": dict(Counter(chunk["table_header_source"] for chunk in pdf_chunks
                                         if chunk["table_header_source"])),
            "rejected": dict(Counter(entry["reason"] for entry in rejected))},
        "tokens": {"max": tokens[-1], "median": tokens[len(tokens) // 2], "min": tokens[0]} if tokens else None,
        "short_chunks": [{"chunk_id": d.metadata["chunk_id"], "item_id": d.metadata["item_id"],
                          "n_tokens": d.metadata["n_tokens"]} for d in documents
                         if d.metadata["n_tokens"] < SHORT_TOKENS],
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
