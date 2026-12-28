"""Step 1 of the resource pipeline: download a chosen list of Looma resources and write their manifest.

What: reads a resource list (CSV with a type and a Looma id per row), looks each id up in Looma's activities, downloads
its files (which ones: the sources function of its type, appai/common/resource_types) and writes manifest.jsonl, one
line per resource with its Looma record and its files. A game is not a file but a document in Looma's database; its copy
is a .json file. Types without a module yet are counted and left out.
Why: everyone can rebuild the same sample from one small list; the content files themselves don't belong in git.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.fetch_resources --list eval/samples/phase2-resources.csv --out <new folder>      # dry run
    ... --write                                                                                          # downloads
Then step 2: python -m appai.cli.manifest_to_dataset --manifest <new folder>/manifest.jsonl
Inputs: the list (columns type and id; the others, such as title and relation, are copied to the manifest), MONGO_URI
    (required, from the environment or .env), MONGO_DB (looma), --content-url (where Looma's content folder is served).
Outputs: with --write, <out>/manifest.jsonl, fetch-report.json and the files in one folder per type. An existing folder
    is never touched, and <out> appears only when the run is complete.
Side effects: reads Mongo (find and ping only); with --write, downloads from the content URL.
Exit codes: 0 done; 1 done but some resources failed; 2 configuration or infrastructure error.
"""

import argparse
import csv
import datetime
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from bson import ObjectId
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from ..common.activity import LOOMA_CONTENT_PREFIX
from ..common.content_resolver import DEFAULT_CONTENT_URL, check_base_url
from ..common.resource_types import RESOURCE_TYPES
from ..common.resource_types.base import DOCUMENT_PREFIX, ResourceFailure, plain_record

logger = logging.getLogger(__name__)

MONGO_TIMEOUT_MS = 5000
DOWNLOAD_TIMEOUT_S = 30
ATTEMPTS = 3
WORKERS = 8  # downloads at the same time; the site is a small server
LOOMA_ID = re.compile(r"[0-9a-f]{24}")


class ConfigError(Exception):
    """A setting or the list is wrong; the message says how to fix it (exit code 2)."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments; environment variables give the defaults."""
    parser = argparse.ArgumentParser(description="Download a list of Looma resources (dry run unless --write).")
    parser.add_argument("--list", required=True, help="CSV with the columns type and id")
    parser.add_argument("--out", required=True, help="new folder for the manifest and the files")
    parser.add_argument("--write", action="store_true", help="download and write")
    parser.add_argument("--content-url", default=DEFAULT_CONTENT_URL, help="where Looma's content folder is served")
    parser.add_argument("--mongo-uri", default=os.environ.get("MONGO_URI"), help="default: MONGO_URI")
    parser.add_argument("--mongo-db", default=os.environ.get("MONGO_DB", "looma"))
    return parser.parse_args(argv)


def read_list(path: str) -> list[dict]:
    """The list's rows.

    Raises:
        ConfigError: the file can't be read, has no rows, a row has no type or no Looma id, or an id is there twice.
    """
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ConfigError(f"can't read the list {path}: {error}") from error
    if not rows:
        raise ConfigError(f"{path} has no rows")
    seen = set()
    for number, row in enumerate(rows, start=2):  # line 1 is the header
        if not row.get("type") or not LOOMA_ID.fullmatch(row.get("id") or ""):
            raise ConfigError(f"{path} line {number}: needs a type and a 24-character Looma id")
        if row["id"] in seen:
            raise ConfigError(f"{path} line {number}: {row['id']} is in the list twice")
        seen.add(row["id"])
    return rows


def download(url: str) -> bytes | None:
    """The file at url, or None when it doesn't exist (404).

    Raises:
        ResourceFailure: "download_failed", after ATTEMPTS tries.
    """
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urlopen(Request(url, headers={"User-Agent": "looma-ai"}), timeout=DOWNLOAD_TIMEOUT_S) as response:
                return response.read()
        except HTTPError as error:
            if error.code == 404:
                return None
            problem = error
        except (URLError, OSError) as error:
            problem = error
        if attempt < ATTEMPTS:
            time.sleep(attempt)
    raise ResourceFailure("download_failed", f"{url}: {problem}")


def content_url(base_url: str, path: str) -> str:
    """The URL of a file, from its Looma path ("../content/...").

    Raises:
        ResourceFailure: "path_outside_content_dir".
    """
    relative = path.removeprefix(LOOMA_CONTENT_PREFIX)
    if relative.startswith("/") or ".." in relative.split("/"):
        raise ResourceFailure("path_outside_content_dir", path)
    return f"{base_url}/{quote(relative)}"


def read_document(db, path: str) -> bytes | None:
    """The database document of a "mongo:<collection>/<id>" path as JSON, or None when it doesn't exist.

    Raises:
        ResourceFailure: "bad_document_id".
    """
    collection, _, document_id = path.removeprefix(DOCUMENT_PREFIX).partition("/")
    if not LOOMA_ID.fullmatch(document_id):
        raise ResourceFailure("bad_document_id", path)
    document = db[collection].find_one({"_id": ObjectId(document_id)})
    return document and json.dumps(plain_record(document), ensure_ascii=False, indent=1, default=str).encode()


def fetch_one(row: dict, record: dict | None, base_url: str, folder: str | None, db,
              get: Callable[[str], bytes | None]) -> dict:
    """Downloads one resource's files into folder and returns its manifest entry.

    With folder None (dry run) it only checks the resource: database documents are read, files are not downloaded.

    Raises:
        ResourceFailure: "not_in_looma", "wrong_type", "no_files", or see content_url, download and read_document.
    """
    kind = RESOURCE_TYPES[row["type"]]
    if record is None:
        raise ResourceFailure("not_in_looma", row["id"])
    if not kind.accepts(record):
        raise ResourceFailure("wrong_type", f"{row['id']} is {record.get('ft')!r} in Looma, not a {row['type']}")
    # A database document has no URL.
    wanted = [(source, None if source.path.startswith(DOCUMENT_PREFIX) else content_url(base_url, source.path))
              for source in kind.sources(record)]
    files, sources, found = [], [], False
    for source, url in wanted:
        if url and not folder:  # only a download could tell whether the file exists
            found = True
            continue
        data = get(url) if url else read_document(db, source.path)
        if data is None:
            continue
        found = True
        if not folder:
            continue
        file = f"{kind.folder}/{row['id']}.{source.label}{os.path.splitext(source.path)[1] if url else '.json'}"
        with open(os.path.join(folder, file), "wb") as handle:
            handle.write(data)
        files.append(file)
        sources.append(source.path)
    if not found:
        raise ResourceFailure("no_files", ", ".join(source.path for source, _ in wanted))
    return {**row, "files": files, "source": sources, "looma_record": record}


def run(args: argparse.Namespace, db, get: Callable[[str], bytes | None] = download) -> int:
    """Fetches the list against an open database (read only); returns the exit code."""
    try:
        base_url = check_base_url(args.content_url)
        rows = read_list(args.list)
        partial = args.out.rstrip("/") + ".partial"
        if os.path.exists(args.out) or os.path.exists(partial):
            raise ConfigError(f"{args.out} already exists; choose another --out or remove it yourself")
    except (ConfigError, ValueError) as error:
        logger.error("%s", error)
        return 2
    left_out = Counter(row["type"] for row in rows if row["type"] not in RESOURCE_TYPES)
    rows = [row for row in rows if row["type"] in RESOURCE_TYPES]
    found = db.activities.find({"_id": {"$in": [ObjectId(row["id"]) for row in rows]}})
    records = {record["_id"]: record for record in map(plain_record, found)}

    folder = partial if args.write else None

    def attempt(row: dict) -> dict | ResourceFailure:
        try:
            return fetch_one(row, records.get(row["id"]), base_url, folder, db, get)
        except ResourceFailure as failure:
            return failure

    try:
        if folder:
            for name in {row["type"] for row in rows}:
                os.makedirs(os.path.join(folder, RESOURCE_TYPES[name].folder), exist_ok=True)
            os.makedirs(folder, exist_ok=True)
        with ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(attempt, rows))
        entries = [result for result in results if isinstance(result, dict)]
        failures = [{"id": row["id"], "title": row.get("title"), "reason": result.reason, "detail": result.detail}
                    for row, result in zip(rows, results) if isinstance(result, ResourceFailure)]
        for failure in failures:
            logger.warning("failed %s %s: %s (%s)", failure["id"], failure["title"], failure["reason"],
                           failure["detail"])
        counts = {"resources": len(entries), "files": sum(len(entry["files"]) for entry in entries),
                  "failed": len(failures), "left_out_types": dict(left_out)}
        if folder:
            with open(os.path.join(folder, "manifest.jsonl"), "w", encoding="utf-8") as handle:
                handle.writelines(json.dumps(entry, ensure_ascii=False, default=str) + "\n" for entry in entries)
            with open(os.path.join(folder, "fetch-report.json"), "w", encoding="utf-8") as handle:
                now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
                json.dump({"created_at": now, "list": args.list, "content_url": base_url, "counts": counts,
                           "failures": failures}, handle, ensure_ascii=False, indent=1)
                handle.write("\n")
            os.rename(folder, args.out)
    except OSError as error:
        logger.error("can't write the output (choose another folder with --out): %s", error)
        return 2
    print(f"resources={counts['resources']} files={counts['files']} failed={counts['failed']} "
          f"left_out={counts['left_out_types']} output={args.out if folder else 'dry-run (nothing downloaded)'}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: opens Mongo (find and ping only) and fetches the list."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.mongo_uri:
        logger.error("MONGO_URI is not set; put it in .env and load it (set -a; . ./.env; set +a), or use --mongo-uri")
        return 2
    client = MongoClient(args.mongo_uri, serverSelectionTimeoutMS=MONGO_TIMEOUT_MS)
    try:
        client.admin.command("ping")
        return run(args, client[args.mongo_db])
    except PyMongoError as error:
        logger.error("Mongo problem at %s (set MONGO_URI or --mongo-uri): %s", args.mongo_uri, error)
        return 2
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
