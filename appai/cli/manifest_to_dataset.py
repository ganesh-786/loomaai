"""Step 2 of the resource pipeline: turn downloaded resources into rows of clean text and metadata (dataset.jsonl).

What: reads manifest.jsonl (step 1, appai/cli/fetch_resources.py), hands every file to the clean and metadata
functions of its resource type (appai/common/resource_types) and writes one row per text and language. Types without a
module yet are counted and left out.
Why: the chosen resources are of many kinds, and the chunk step needs one format. Cleaning can be changed and run again
without downloading anything twice.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.manifest_to_dataset --manifest <sample folder>/manifest.jsonl            # dry run
    ... --out <folder> --run-id <run id> --write                                                 # writes the output
Inputs: the manifest and the files it names, relative to the manifest's folder. Used per resource: type, id, files,
    source (each file's path in Looma, in the order of files) and looma_record.
Outputs: with --write, <out>/<run_id>/dataset.jsonl and report.json (default out: data/ingest, gitignored). A file
    that can't be used is a failure in the report, never a row.
Side effects: local files only. No Mongo, no network, no downloads.
Exit codes: 0 done; 1 done but some files failed; 2 a setting or the manifest is wrong.
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import sys
from collections import Counter

from ..common.activity import LOOMA_CONTENT_PREFIX, PageSourceError, resolve_content_path
from ..common.resource_types import RESOURCE_TYPES
from ..common.resource_types.base import ResourceFailure, ResourceType, plain_record

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = os.path.join("data", "ingest")


class ConfigError(Exception):
    """A setting or the manifest is wrong; the message says how to fix it (exit code 2)."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Resource manifest to dataset rows (dry run unless --write).")
    parser.add_argument("--manifest", required=True, help="manifest.jsonl, in the folder that holds its files")
    parser.add_argument("--write", action="store_true", help="write dataset.jsonl and report.json")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="output root")
    parser.add_argument("--run-id", help="run folder name (default: manifest-<UTC time>)")
    return parser.parse_args(argv)


def read_manifest(path: str) -> tuple[list[dict], str]:
    """The manifest's entries and its checksum.

    Raises:
        ConfigError: the file can't be read, a line is not a JSON object, or it has no entries.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        entries = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    except (OSError, ValueError) as error:  # ValueError: bad JSON or bad UTF-8
        raise ConfigError(f"can't read the manifest {path}: {error}") from error
    if not entries or not all(isinstance(entry, dict) for entry in entries):
        raise ConfigError(f"{path} must hold one JSON object per line, at least one")
    return entries, hashlib.sha256(data).hexdigest()


def entry_files(entry: dict) -> list[tuple[str, str]]:
    """The entry's files as (file, Looma path) pairs.

    Raises:
        ResourceFailure: "bad_manifest_entry".
    """
    files, sources, record = entry.get("files"), entry.get("source"), entry.get("looma_record")
    if not (isinstance(files, list) and isinstance(sources, list) and files and len(files) == len(sources)):
        raise ResourceFailure("bad_manifest_entry", "files and source must be lists of the same length, not empty")
    if not all(isinstance(value, str) and value.strip() for value in files + sources):
        raise ResourceFailure("bad_manifest_entry", "every file and source must be a non-empty string")
    if not (isinstance(record, dict) and record.get("_id")):
        raise ResourceFailure("bad_manifest_entry", "looma_record with its _id is missing")
    return list(zip(files, sources))


def file_rows(kind: ResourceType, record: dict, folder: str, file: str, source: str) -> list[dict]:
    """The rows of one file: the type's metadata, its clean text and the columns every row has.

    Raises:
        ResourceFailure: "path_outside_content_dir", "missing_file", "unreadable_file", "empty_text" (no text in the
            file), "conflicting_details" (a detail has the name of another column) or a reason of the type's clean.
    """
    try:
        with open(resolve_content_path(folder, file), "rb") as handle:
            data = handle.read()
    except PageSourceError as error:
        raise ResourceFailure(error.reason, error.detail) from error
    except FileNotFoundError as error:
        raise ResourceFailure("missing_file", file) from error
    except OSError as error:
        raise ResourceFailure("unreadable_file", str(error)) from error
    metadata, texts = kind.metadata(record), kind.clean(data, source)
    if not texts or not all(clean.text.strip() for clean in texts):
        raise ResourceFailure("empty_text", source)
    rows = []
    for clean in texts:
        shared = {"lang": clean.lang, "text": clean.text, "word_count": len(clean.text.split()),
                  "source_file": source.removeprefix(LOOMA_CONTENT_PREFIX), "review_status": "unreviewed"}
        conflicts = clean.details.keys() & (metadata.keys() | shared.keys())
        if conflicts:
            raise ResourceFailure("conflicting_details", f"{source}: {sorted(conflicts)}")
        rows.append({**metadata, **clean.details, **shared})
    return rows


def build_rows(entries: list[dict], folder: str) -> tuple[list[dict], list[dict], Counter]:
    """Builds the rows of every resource whose type has a module.

    Returns:
        (rows in manifest order; failures with id, file, reason and detail; count of entries per type left out).
    """
    rows, failures, left_out, seen = [], [], Counter(), set()

    def fail(entry: dict, file: str | None, failure: ResourceFailure) -> None:
        failures.append({"id": entry.get("id"), "file": file, "reason": failure.reason, "detail": failure.detail})

    for entry in entries:
        kind = RESOURCE_TYPES.get(str(entry.get("type")))
        if kind is None:
            left_out[str(entry.get("type"))] += 1
            continue
        try:
            files = entry_files(entry)
        except ResourceFailure as failure:
            fail(entry, None, failure)
            continue
        record = plain_record(entry["looma_record"])
        for file, source in files:
            try:
                new = file_rows(kind, record, folder, file, source)
                keys = {(record["_id"], row["lang"]) for row in new}
                if keys & seen:  # the chunk step would reject both rows
                    raise ResourceFailure("duplicate_resource", f"already has a row: {sorted(keys & seen)}")
            except ResourceFailure as failure:
                fail(entry, file, failure)
                continue
            except Exception as error:  # a file the type's code didn't expect must not stop the other files
                logger.exception("unexpected error in %s %s", entry.get("id"), file)
                fail(entry, file, ResourceFailure("unexpected_error", f"{type(error).__name__}: {error}"))
                continue
            seen |= keys
            rows += new
    return rows, failures, left_out


def write_run(final: str, rows: list[dict], report: dict) -> None:
    """Writes dataset.jsonl and report.json; the run folder appears only when both are complete."""
    partial = final + ".partial"
    os.makedirs(partial)
    with open(os.path.join(partial, "dataset.jsonl"), "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n" for row in rows)
    with open(os.path.join(partial, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.write("\n")
    os.rename(partial, final)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    now = datetime.datetime.now(datetime.timezone.utc)
    run_id = args.run_id or now.strftime("manifest-%Y%m%dT%H%M%SZ")
    final = os.path.join(args.out, run_id)
    try:
        if args.write and (os.path.exists(final) or os.path.exists(final + ".partial")):
            raise ConfigError(f"{final} already exists; choose another --run-id or remove it yourself")
        entries, manifest_sha256 = read_manifest(args.manifest)
    except ConfigError as error:
        logger.error("%s", error)
        return 2

    rows, failures, left_out = build_rows(entries, os.path.dirname(os.path.abspath(args.manifest)))
    for failure in failures:
        logger.warning("failed %s %s: %s (%s)", failure["id"], failure["file"], failure["reason"], failure["detail"])
    if args.write:
        report = {
            "run_id": run_id, "created_at": now.isoformat(timespec="seconds"),
            "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
            "manifest": args.manifest, "manifest_sha256": manifest_sha256,
            "counts": {"rows": len(rows), "failed": len(failures), "left_out_types": dict(left_out),
                       "rows_by_lang": dict(Counter(row["lang"] for row in rows))},
            "failures": failures}
        try:
            write_run(final, rows, report)
        except OSError as error:
            logger.error("can't write the output (choose another folder with --out): %s", error)
            return 2
    print(f"run_id={run_id} rows={len(rows)} failed={len(failures)} left_out={dict(left_out)} "
          f"output={final if args.write else 'dry-run (nothing written)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
