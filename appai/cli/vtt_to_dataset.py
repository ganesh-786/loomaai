"""Turn Looma caption files (.vtt) into rows of the video dataset that the chunker reads.

What: for each given .vtt file in a local copy of Looma's content folder, finds its Looma video (activities, by exact
file name and folder), reads the cues, cleans the text and writes one dataset.jsonl row per caption file in the
shape of the existing video dataset (appai/common/video_captions_metadata.py LOOMA_FIELDS, plus video_id,
source_file, text and review_status), with the caption's own language: <name>_np.vtt is "np", <name>.vtt is "en".
Why: corpus v2 of the search evaluation adds Nepali captions of two heredity videos and English and Nepali captions
of three other TED videos (docs/experiments/2026-12-09-corpus-v2-retrieval.md). The existing caption tools start from
.txt files made outside the repository and take the language from the video record, so a Nepali caption would be
labelled English.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.vtt_to_dataset --content-dir data/content --file "TED/What_Is_Epigenetics_np.vtt" \\
        --file "TED/Why is Mount Everest so tall.vtt" --out data/ingest --run-id <run id> --write
    Without --write nothing is written; the summary is printed.
Inputs: MONGO_URI (default mongodb://localhost:47017), MONGO_DB (looma), CONTENT_DIR or --content-dir, the .vtt
    files (paths relative to the content folder), CODE_COMMIT (recorded in the report).
Outputs: with --write, <out>/<run_id>/dataset.jsonl and report.json. A caption with no single matching Looma video,
    an unreadable or non-WebVTT file or empty text is a failure in the report, never a row.
Side effects: reads Mongo (find and ping only) and local files. No network besides Mongo; no downloads.
Exit codes: 0 done; 1 done but some files failed; 2 configuration or infrastructure error.
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import sys
from collections import Counter

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from ..common.activity import PageSourceError, resolve_content_path
from ..common.video_captions_metadata import LOOMA_FIELDS
from ..common.vtt_captions import CaptionError, caption_lang, caption_text, parse_vtt, video_name

logger = logging.getLogger(__name__)

DEFAULT_MONGO_URI = "mongodb://localhost:47017"   # Makefile:12
DEFAULT_OUT_DIR = os.path.join("data", "ingest")
MONGO_TIMEOUT_MS = 5000
LOOMA_CONTENT_PREFIX = "../content/"
DEFAULT_VIDEO_FOLDER = "videos"                   # Looma-II includes/looma-utilities.php:443, a video with no fp
VIDEO_EXTENSIONS = (".mp4", ".MP4", ".m4v", ".mov")  # the video kinds Looma-II's player maps (looma-utilities.php:443)
BOM = "﻿"                                    # a few Looma docs have a BOM in their keys


class ConfigError(Exception):
    """A setting or argument is wrong; the message says how to fix it (exit code 2)."""


class CaptionFailure(Exception):
    """One caption file that can't become a row; reason is a short code for the report."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments; environment variables give the defaults."""
    parser = argparse.ArgumentParser(description="Caption files (.vtt) to video dataset rows (dry run unless --write).")
    parser.add_argument("--file", action="append", default=[], help=".vtt path relative to the content folder")
    parser.add_argument("--content-dir", default=os.environ.get("CONTENT_DIR"), help="Looma content folder")
    parser.add_argument("--write", action="store_true", help="write dataset.jsonl and report.json")
    parser.add_argument("--out", default=os.environ.get("INGEST_OUT_DIR", DEFAULT_OUT_DIR), help="output root")
    parser.add_argument("--run-id", help="run folder name (default: vtt-<UTC time>)")
    parser.add_argument("--mongo-uri", default=os.environ.get("MONGO_URI", DEFAULT_MONGO_URI))
    parser.add_argument("--mongo-db", default=os.environ.get("MONGO_DB", "looma"))
    return parser.parse_args(argv)


def _folder(fp: str | None) -> str:
    """A Looma fp ("../content/TED/") as a folder relative to the content folder ("TED")."""
    return (fp or DEFAULT_VIDEO_FOLDER).removeprefix(LOOMA_CONTENT_PREFIX).strip("/")


def find_video(db, relative_path: str) -> dict:
    """The one Looma video whose file is <video name>.<video extension> in the caption's own folder.

    Raises:
        CaptionFailure: "video_not_found" or "ambiguous_video".
    """
    name = video_name(relative_path)
    candidates = db.activities.find({"ft": "video", "fn": {"$in": [name + ext for ext in VIDEO_EXTENSIONS]}})
    folder = os.path.dirname(relative_path).strip("/")
    matches = [doc for doc in candidates if _folder(doc.get("fp")) == folder]
    if not matches:
        raise CaptionFailure("video_not_found", relative_path)
    if len(matches) > 1:
        raise CaptionFailure("ambiguous_video", f"{relative_path}: {', '.join(str(d['_id']) for d in matches)}")
    return matches[0]


def build_row(db, content_dir: str, relative_path: str) -> dict:
    """One dataset row for one caption file.

    Raises:
        CaptionFailure: "path_outside_content_dir", "missing_file", "unreadable_file", "bad_caption_file",
            "empty_text", "video_not_found" or "ambiguous_video".
    """
    try:
        path = resolve_content_path(content_dir, relative_path)
    except PageSourceError as error:
        raise CaptionFailure(error.reason, error.detail) from error
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        raw = data.decode("utf-8")
    except FileNotFoundError as error:
        raise CaptionFailure("missing_file", relative_path) from error
    except (OSError, UnicodeDecodeError) as error:
        raise CaptionFailure("unreadable_file", f"{relative_path}: {error}") from error
    try:
        cues = parse_vtt(raw)
    except CaptionError as error:
        raise CaptionFailure("bad_caption_file", f"{relative_path}: {error}") from error
    text = caption_text(cues)
    if not text:
        raise CaptionFailure("empty_text", relative_path)
    doc = {key.lstrip(BOM): value for key, value in find_video(db, relative_path).items()}

    row = {"video_id": str(doc["_id"])}
    row.update({out: doc.get(looma) for looma, out in LOOMA_FIELDS.items()})
    row.update({
        "lang": caption_lang(relative_path),  # the caption's language, not the video record's
        "source_file": relative_path, "caption_sha256": hashlib.sha256(data).hexdigest(), "cues": len(cues),
        "first_cue_s": cues[0].start_s, "last_cue_s": cues[-1].end_s, "word_count": len(text.split()),
        "text": text, "review_status": "unreviewed"})
    return row


def run(args: argparse.Namespace, db) -> int:
    """Builds the rows against an open database (read only); returns the exit code."""
    if not args.file:
        logger.error("give at least one --file")
        return 2
    if not args.content_dir or not os.path.isdir(args.content_dir):
        logger.error("set CONTENT_DIR or --content-dir to a copy of Looma's content folder")
        return 2
    run_id = args.run_id or "vtt-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    final = os.path.join(args.out, run_id)
    if args.write and (os.path.exists(final) or os.path.exists(final + ".partial")):
        logger.error("%s already exists; choose another --run-id or remove it yourself", final)
        return 2

    rows, failures = [], []
    for relative_path in args.file:
        try:
            rows.append(build_row(db, args.content_dir, relative_path))
        except CaptionFailure as failure:
            failures.append({"file": relative_path, "reason": failure.reason, "detail": failure.detail})
            logger.info("failed %s: %s (%s)", relative_path, failure.reason, failure.detail)
    report = {
        "run_id": run_id, "dry_run": not args.write,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
        "config": {"content_dir": args.content_dir, "files": args.file, "mongo_db": args.mongo_db},
        "counts": {"rows": len(rows), "failed": len(failures), "rows_by_lang": dict(Counter(r["lang"] for r in rows))},
        "failures": failures,
        "rows": [{k: r[k] for k in ("video_id", "lang", "source_file", "caption_sha256", "cues", "word_count")}
                 for r in rows],
    }
    written = "dry-run (nothing written)"
    if args.write:
        partial = final + ".partial"
        os.makedirs(partial)
        with open(os.path.join(partial, "dataset.jsonl"), "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        with open(os.path.join(partial, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=True)
            handle.write("\n")
        os.rename(partial, final)
        written = final
    print(f"run_id={run_id} rows={len(rows)} failed={len(failures)} output={written}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: opens Mongo (find/ping only) and builds the rows."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    client = MongoClient(args.mongo_uri, serverSelectionTimeoutMS=MONGO_TIMEOUT_MS)
    try:
        db = client[args.mongo_db]
        try:
            db.command("ping")
        except PyMongoError as error:
            logger.error("cannot reach Mongo at %s (set MONGO_URI or --mongo-uri): %s", args.mongo_uri, error)
            return 2
        return run(args, db)
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
