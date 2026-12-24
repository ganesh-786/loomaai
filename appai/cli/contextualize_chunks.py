"""Add the CR-meta header (contextual retrieval) to every chunk of a chunk run, as a new chunk run.

What: reads a finished chunk run (chunks.jsonl + report.json), works out each textbook chunk's section and activity
from the ingested page text, builds its header (appai/common/chunk_context.py), cuts it to a token budget of the run's
model, and writes a new run whose chunks carry `context`, `context_method` and `context_tokens`. Every other field of
every chunk, its text included, stays exactly as it was, so the raw and contextualized runs differ only in context.
Why: CR-meta option of the 2026-12-10 experiment (docs/experiments/2026-12-10-retrieval-4-metrics.md §2.2). The embed
step puts the context in front of the chunk text (appai/common/chunk_embeddings.py embedding_text()).
How:
    python -m appai.cli.contextualize_chunks <chunk run> --pages <ingest run>/pages.jsonl --models-dir <models> \
        --out <new chunk run> [--parts full|basic] [--max-context-tokens 60] [--write]
  Without --write it only reports what it would do (dry run). --parts basic leaves out sections and activities: the
  control run that separates the effect of the section headings, which only some chapters have.
Inputs: the chunk run, the ingest pages (textbook text), the model's tokenizer, and Looma's `chapters` collection
  (read-only: titles of the chapters that videos and documents link to).
Outputs: with --write, a new chunk run folder; it refuses to overwrite one.
Side effects: reads MongoDB (one find on `chapters`); writes only the new folder. No network beyond MongoDB.
Exit codes: 0 done; 2 a setting or an input is refused.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone

from pymongo import MongoClient
from pymongo.errors import PyMongoError
from tokenizers import Tokenizer

from ..common import chunk_context as cc
from ..common.chunk_embeddings import CHUNKS_FILE
from ..common.embedding_profiles import PROFILES

logger = logging.getLogger(__name__)

METHOD = "cr-meta/1"
DEFAULT_MAX_CONTEXT_TOKENS = 60  # on top of the 200-token chunk; fixed before the run (experiment record §2.2)
DEFAULT_MONGO_URI = "mongodb://localhost:47017"  # local looma-db (data-safety.md); read-only here
MONGO_TIMEOUT_MS = 5000


def read_pages(path: str) -> dict[tuple[str, str], list[dict]]:
    """Ingested page text grouped by (item id, language), pages in PDF order: {key: [{"page", "text"}]}."""
    pages = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            key = (record["source"]["item_id"], record["looma"]["lang"])
            pages[key].append({"page": record["source"]["pdf_page"], "text": record["text"]})
    return {key: sorted(group, key=lambda page: page["page"]) for key, group in pages.items()}


def load_catalog(db, chunks: list[dict]) -> dict[str, tuple[str, str | None]]:
    """Titles {ch_id: (English, Nepali or None)} of every chapter the chunks link to, from Looma's `chapters`."""
    wanted = sorted({ch_id for chunk in chunks for ch_id in chunk.get("ch_id") or []})
    return {doc["_id"]: (doc.get("dn"), doc.get("ndn") or None)
            for doc in db.chapters.find({"_id": {"$in": wanted}}, {"dn": 1, "ndn": 1})}


def open_catalog(mongo_uri: str, chunks: list[dict]) -> dict[str, tuple[str, str | None]]:
    """load_catalog() on the Looma database at mongo_uri. Raises PyMongoError when it can't be read."""
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=MONGO_TIMEOUT_MS)
    try:
        return load_catalog(client["looma"], chunks)
    finally:
        client.close()


def token_counter(models_dir: str, profile_name: str) -> Callable[[str], int]:
    """Counts a header's tokens with the model's own tokenizer, without special tokens (the chunk already has them)."""
    tokenizer = Tokenizer.from_file(os.path.join(models_dir, profile_name, "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def contextualize(chunks: list[dict], pages: dict[tuple[str, str], list[dict]],
                  catalog: dict[str, tuple[str, str | None]], count_tokens: Callable[[str], int],
                  max_tokens: int, sections: bool) -> tuple[list[dict], dict[str, dict[str, int]]]:
    """Adds the CR-meta header to each chunk.

    Args:
        chunks: looma.chunk/1 records of one run, unchanged by this function.
        pages: read_pages() of the ingest run the chunks came from.
        catalog: load_catalog() titles for linked chapters.
        count_tokens: the model's header token count (token_counter()).
        max_tokens: the header's token budget.
        sections: include the section and activity of textbook chunks ("full"), or leave them out ("basic").

    Returns:
        (new chunk records with context fields, statistics per chunk language: chunks, located, with_section,
        with_activity, cut, max_tokens).
    """
    # Headings per (item, language), found once, when the first chunk tells the chapter number.
    found: dict[tuple[str, str], list[cc.Heading]] = {}
    stats: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(
        ("chunks", "located", "with_section", "with_activity", "cut", "max_tokens"), 0))
    out = []
    for chunk in chunks:
        lang_stats = stats[chunk["lang"]]
        lang_stats["chunks"] += 1
        section = activity = None
        if chunk.get("ft") == "chapter" and chunk.get("pdf_pages"):
            key = (chunk["item_id"], chunk["lang"])
            if key not in found:
                number = cc.chapter_number((chunk.get("ch_id") or [""])[0])
                found[key] = [heading for page in pages.get(key, [])
                              for heading in cc.find_headings(page["text"], number, page["page"])]
            first = chunk["pdf_pages"][0]
            page_text = next((page["text"] for page in pages.get(key, []) if page["page"] == first), "")
            offset = cc.locate(chunk["text"], page_text)
            lang_stats["located"] += offset is not None
            # A chunk whose start isn't found on its page takes the headings in force at the page's start.
            if sections:
                section, activity = cc.heading_at(found[key], first, offset if offset is not None else 0)
        lang_stats["with_section"] += section is not None
        lang_stats["with_activity"] += activity is not None
        header = cc.build_header(chunk, catalog, section, activity)
        fitted = cc.fit_header(header, count_tokens, max_tokens)
        lang_stats["cut"] += fitted != header
        tokens = count_tokens(fitted)
        lang_stats["max_tokens"] = max(lang_stats["max_tokens"], tokens)
        out.append(chunk | {"context": fitted, "context_method": f"{METHOD}:{'full' if sections else 'basic'}",
                            "context_tokens": tokens})
    return out, dict(stats)


def write_run(out_dir: str, source_dir: str, chunks: list[dict], stats: dict, settings: dict) -> None:
    """Writes the contextualized run: chunks.jsonl and report.json (the source report plus a `context` block).

    Raises:
        FileExistsError: out_dir already exists; a chunk run is never overwritten.
    """
    os.makedirs(out_dir)
    with open(os.path.join(source_dir, "report.json"), encoding="utf-8") as handle:
        source = json.load(handle)
    data = "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks).encode("utf-8")
    with open(os.path.join(out_dir, CHUNKS_FILE), "wb") as handle:
        handle.write(data)
    report = source | {
        # read_chunks() checks this hash, computed the same way as the chunk step does.
        "content_sha256": hashlib.sha256(data.rstrip(b"\n")).hexdigest(),
        "context": {"method": METHOD, "settings": settings, "stats": stats,
                    "source_run": source.get("run_id") or os.path.basename(os.path.normpath(source_dir)),
                    "source_content_sha256": source.get("content_sha256"),
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}}
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=True)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("chunk_run", help="folder of a finished chunk run (chunks.jsonl, report.json)")
    parser.add_argument("--pages", help="pages.jsonl of the ingest run the chunks came from (needed for textbooks)")
    parser.add_argument("--models-dir", required=True, help="models folder; the run's model tokenizer counts tokens")
    parser.add_argument("--mongo-uri", default=os.getenv("MONGO_URI") or DEFAULT_MONGO_URI,
                        help="Looma database for linked chapter titles, read-only (default: MONGO_URI or local)")
    parser.add_argument("--out", required=True, help="new chunk run folder; never overwritten")
    parser.add_argument("--parts", choices=("full", "basic"), default="full",
                        help="full: with sections and activities; basic: without (the control run)")
    parser.add_argument("--max-context-tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    parser.add_argument("--write", action="store_true", help="write the run; without it nothing is written")
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        with open(os.path.join(args.chunk_run, "report.json"), encoding="utf-8") as handle:
            report = json.load(handle)
        with open(os.path.join(args.chunk_run, CHUNKS_FILE), "rb") as handle:
            data = handle.read()
        if hashlib.sha256(data.rstrip(b"\n")).hexdigest() != report.get("content_sha256"):
            raise ValueError(f"{args.chunk_run}: chunks.jsonl does not match content_sha256 in report.json")
        chunks = [json.loads(line) for line in data.splitlines() if line.strip()]
        profile = (report.get("config") or {}).get("profile")
        if profile not in PROFILES:
            raise ValueError(f"{args.chunk_run}: report.json names no known model profile ({profile!r})")
        pages = read_pages(args.pages) if args.pages else {}
        if not pages and any(chunk.get("ft") == "chapter" for chunk in chunks):
            raise ValueError("textbook chunks need --pages (the ingest run's pages.jsonl)")
        catalog = open_catalog(args.mongo_uri, chunks)
        count_tokens = token_counter(args.models_dir, profile)
    except (OSError, ValueError, PyMongoError) as error:
        logger.error("refused: %s", error)
        return 2
    out, stats = contextualize(chunks, pages, catalog, count_tokens, args.max_context_tokens, args.parts == "full")
    settings = {"parts": args.parts, "max_context_tokens": args.max_context_tokens, "profile": profile}
    if args.write:
        try:
            write_run(args.out, args.chunk_run, out, stats, settings)
        except FileExistsError:
            logger.error("refused: %s exists; write a new folder", args.out)
            return 2
    logger.info("%s: %s chunks=%d profile=%s parts=%s stats=%s duration_s=%.1f",
                "written" if args.write else "dry run, nothing written", args.out, len(out), profile, args.parts,
                json.dumps(stats, sort_keys=True), time.monotonic() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
