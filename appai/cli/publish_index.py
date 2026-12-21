"""Copy one model's chunk collections from the local Qdrant to another Qdrant (the public demo's Qdrant Cloud).

What: for each kind (PDFs, videos) of one model, checks the source collection, then (only with --write) creates the
same collection in the target, adds the payload indexes search needs, copies every point (same id, vector and payload,
plus publish_run_id) and reads every point back. --undo RUN_ID removes what that run wrote.
Why: the public demos search Qdrant Cloud with the vectors built locally, so their results match the local search:
e5-small (feat/p5-17-public-search-demo, Qdrant Cloud embeds the questions) and EmbeddingGemma 2 int8
(feat/p5-20-demo-embeddinggemma, the app embeds them itself, so any ONNX model can be copied, never a torch one).
Each model has its own collections, so copying one model never touches another's. A snapshot can't carry them: the
local Qdrant is 1.12.6, the cloud 1.20.3, and a snapshot restores only on the same or the next minor version.
Qdrant Cloud runs in strict mode, which refuses a filter or group_by on a field without a payload index, so the
indexes are created before the points.
--items FILE copies only the items it lists (since 2026-12-08 the demo holds the Heredity resources only, so symbol-only
questions such as "2+1" stop matching garbled text from other chapters: docs/experiments/2026-12-08-demo-heredity-only.md).
The file gives each item's title next to its id, and a listed id missing from the source or a title that differs stops
the run before anything is written, because a typo'd id would otherwise drop a resource without a word.
How (from the repository root; the key is read from the environment, never from the command line):
    python -m appai.cli.publish_index --source-url http://127.0.0.1:46334               # dry run: reads the source
    python -m appai.cli.publish_index --source-url ... --items appai/web/heredity-items.json   # only those items
    ( source ~/.config/looma/secrets.env && python -m appai.cli.publish_index --source-url ... --write )
    ( source ~/.config/looma/secrets.env && python -m appai.cli.publish_index --undo <run id> )
See docs/deploy-public-demo.md.
Inputs: the source Qdrant (--source-url); optionally an items file (--items, JSON {"pdf": {id: title}, "video": {...}},
keys starting with "_" are notes); for --write and --undo, QDRANT_CLOUD_URL and the key in the variable named by
--key-env (default QDRANT_CLOUD_MANAGE_KEY: a key that can write; the web app gets a read-only one).
Outputs: a report on the terminal; with --write, the collections in the target.
Side effects: none in a dry run. --write creates collections and payload indexes and writes points in the target; it
never writes into a collection that already has points. --undo deletes that run's points, or the collection when they
are all of that run. The source is only read.
Exit codes: 0 done; 1 a check failed (bad source, target already has points, a point read back differs); 2 a setting
is wrong or a Qdrant can't be reached.
"""

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from ..common.chunk_index import collection_name
from ..common.chunk_sources import PDF, VIDEO
from ..common.embedding_profiles import ONNX, PROFILES, Profile

logger = logging.getLogger(__name__)

RUN_FIELD = "publish_run_id"  # added to every copied payload, so a run can be undone point by point
# Every field search filters, counts or groups on (retrieval.py: group_by item_id, stored_items counts chunk_no 1,
# build_filter matches lang and ch_id), plus the run id for --undo. Strict mode refuses these queries without an index.
INDEXES = {"item_id": models.PayloadSchemaType.KEYWORD, "chunk_no": models.PayloadSchemaType.INTEGER,
           "lang": models.PayloadSchemaType.KEYWORD, "ch_id": models.PayloadSchemaType.KEYWORD,
           RUN_FIELD: models.PayloadSchemaType.KEYWORD}
REQUIRED_FIELDS = ("item_id", "chunk_no", "text", "title", "source_type")  # what the search cards and counts read
BATCH = 256  # points per request: ~0.4 MB of 384-d vectors plus payload, far below Qdrant Cloud's request limits
NORM_TOLERANCE = 1e-3  # cosine vectors are stored unit length; anything else means a damaged vector
COPY_TOLERANCE = 1e-6  # a copied float32 vector must come back the same, as in chunk_index.verify
EXAMPLES = 3  # problems shown per kind of problem, so one bad field doesn't flood the report
TIMEOUT = 60  # seconds per request
DEFAULT_KEY_ENV = "QDRANT_CLOUD_MANAGE_KEY"


class PublishError(Exception):
    """A check failed; nothing more is written."""


def searchable_in_a_demo(profile: Profile) -> bool:
    """True when a public demo can embed questions for the model: Qdrant Cloud has it (cloud_model), or it is an ONNX
    model the demo app runs itself with onnxruntime. A sentence-transformers model needs torch, which no demo app
    installs (Streamlit Community Cloud gives about 1 GB: docs/experiments/2026-12-07-public-demo-hosting.md)."""
    return bool(profile.cloud_model) or profile.runtime == ONNX


@dataclass(frozen=True)
class SourceReport:
    """One source collection, as read and checked."""

    name: str
    kind: str
    points: int
    items: int  # points with chunk_no 1, as the page counts items
    vector_bytes: int
    payload_bytes: int  # the payloads as compact JSON, a rough size of what is stored
    payload_keys: tuple[str, ...]
    problems: tuple[str, ...]


Items = Mapping[str, str]  # item_id -> title, of one kind


def load_items(path: str) -> dict[str, dict[str, str]]:
    """Reads an items file: {"pdf": {item_id: title}, "video": {...}}; keys starting with "_" are notes.

    Args:
        path: the JSON file.

    Returns:
        {kind: {item_id: title}}, without the notes.

    Raises:
        PublishError: the file can't be read, isn't that shape, names another kind, or lists no item.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise PublishError(f"items file {path}: {error}") from error
    if not isinstance(data, dict):
        raise PublishError(f"items file {path}: need a JSON object of kinds")
    kinds = {key: value for key, value in data.items() if not key.startswith("_")}
    if not kinds:
        raise PublishError(f"items file {path}: lists no kind")
    for kind, listed in kinds.items():
        if kind not in (PDF, VIDEO):
            raise PublishError(f"items file {path}: {kind!r} is not {PDF} or {VIDEO}")
        if not isinstance(listed, dict) or not listed or not all(
                isinstance(item, str) and item and isinstance(title, str) for item, title in listed.items()):
            raise PublishError(f"items file {path}: {kind} needs a non-empty object of item id -> title")
    return kinds


def items_filter(items: Items | None) -> models.Filter | None:
    """The scroll filter for the listed items; None (every point) without a list."""
    if items is None:
        return None
    return models.Filter(must=[models.FieldCondition(key="item_id", match=models.MatchAny(any=sorted(items)))])


def scroll_all(client: QdrantClient, name: str, vectors: bool, batch: int = BATCH,
               items: Items | None = None) -> Iterator[list]:
    """Yields the collection's points in batches, with payloads and optionally vectors; only the listed items if given."""
    offset, only = None, items_filter(items)
    while True:
        points, offset = client.scroll(name, limit=batch, offset=offset, with_payload=True, with_vectors=vectors,
                                       scroll_filter=only)
        if points:
            yield points
        if offset is None:
            return


def check_source(client: QdrantClient, profile: Profile, kind: str, items: Items | None = None) -> SourceReport:
    """Reads one source collection and checks its settings and every point (only the listed items, if given).

    Args:
        client: the source Qdrant.
        profile: the model the collection was built with.
        kind: PDF or VIDEO.
        items: item_id -> title to keep; a listed item with no point, or with another title, is a problem.

    Returns:
        The report; its problems are empty when the collection can be copied.

    Raises:
        ApiException: the source can't be reached or refuses a request.
    """
    name = collection_name(kind, profile)
    if not client.collection_exists(name):
        return SourceReport(name, kind, 0, 0, 0, 0, (), (f"{name} is not in the source",))
    problems: dict[str, list[str]] = {}
    params = client.get_collection(name).config.params.vectors
    if not isinstance(params, models.VectorParams):
        problems.setdefault("vectors", []).append(f"{name} has named vectors; search uses one unnamed vector")
    else:
        if params.size != profile.dims:
            problems.setdefault("size", []).append(f"{name} has vectors of size {params.size}, {profile.name} "
                                                   f"makes {profile.dims}")
        if params.distance != models.Distance.COSINE:
            problems.setdefault("distance", []).append(f"{name} uses {params.distance.value}, search expects Cosine")
    points = item_count = payload_bytes = 0
    keys: set[str] = set()
    titles: dict[str, set] = {}
    for batch in scroll_all(client, name, vectors=True, items=items):
        for point in batch:
            points += 1
            data = point.payload or {}
            keys.update(data)
            payload_bytes += len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
            item_count += data.get("chunk_no") == 1
            titles.setdefault(data.get("item_id"), set()).add(data.get("title"))
            for problem_kind, problem in point_problems(point, data, kind, profile):
                problems.setdefault(problem_kind, []).append(f"{name} point {point.id}: {problem}")
    for item_id, title in (items or {}).items():
        if item_id not in titles:
            problems.setdefault("listed", []).append(f"{name}: listed item {item_id} ({title}) is not in the source")
        elif titles[item_id] != {title}:
            problems.setdefault("title", []).append(f"{name}: listed item {item_id} is titled {title!r} in the items "
                                                    f"file but {sorted(map(str, titles[item_id]))} in the source")
    shown = []
    for found in problems.values():
        shown += found[:EXAMPLES] + ([f"... and {len(found) - EXAMPLES} more like it"] if len(found) > EXAMPLES else [])
    return SourceReport(name, kind, points, item_count, points * profile.dims * 4, payload_bytes, tuple(sorted(keys)),
                        tuple(shown))


def point_problems(point, data: dict, kind: str, profile: Profile) -> Iterator[tuple[str, str]]:
    """Yields (kind of problem, problem) for one point."""
    vec = point.vector
    if not isinstance(vec, list) or len(vec) != profile.dims:
        yield "vector", f"vector is not {profile.dims} numbers"
    elif not all(math.isfinite(value) for value in vec):
        yield "vector", "vector has a NaN or infinite value"
    elif abs(math.sqrt(sum(value * value for value in vec)) - 1) > NORM_TOLERANCE:
        yield "vector", "vector is not unit length"
    for field in REQUIRED_FIELDS:
        if data.get(field) in (None, ""):
            yield f"missing {field}", f"no {field}"
    if data.get("source_type") not in (None, "", kind):
        yield "source_type", f"source_type is {data['source_type']!r}, not {kind!r}"
    if RUN_FIELD in data:
        yield RUN_FIELD, f"already has {RUN_FIELD} (it is a copy, not a source)"


def run_filter(run_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key=RUN_FIELD, match=models.MatchValue(value=run_id))])


def runs_in(client: QdrantClient, name: str) -> list[str]:
    """The publish runs whose points a target collection holds ("unknown" for points without a run id)."""
    found = set()
    for batch in scroll_all(client, name, vectors=False):
        found.update((point.payload or {}).get(RUN_FIELD, "unknown") for point in batch)
    return sorted(found)


def publish(source: QdrantClient, target: QdrantClient, profile: Profile, kinds: tuple[str, ...], run_id: str,
            batch: int = BATCH, items: Mapping[str, Items] | None = None) -> list[SourceReport]:
    """Checks every source collection, then copies each to the target and reads it back (only the listed items, if given).

    Every source is checked before the first write, so a bad one copies nothing. A collection that already has points
    in the target is never written into: undo its run first.

    Args:
        source: the Qdrant the collections are read from.
        target: the Qdrant they are copied to.
        profile: the model; see searchable_in_a_demo(), or the copy could never be searched.
        kinds: PDF and/or VIDEO.
        run_id: stored in every copied point as publish_run_id.
        batch: points per request.
        items: {kind: {item_id: title}} to copy (load_items); None copies every point. Every kind copied must be listed.

    Returns:
        The source reports, in kinds order.

    Raises:
        PublishError: a check failed. Points already written carry run_id, so --undo removes them.
        ApiException: a Qdrant can't be reached or refuses a request.
    """
    if not searchable_in_a_demo(profile):
        raise PublishError(f"{profile.name} has no cloud model and is not an ONNX model: no demo app could embed "
                           "questions for it")
    unlisted = [kind for kind in kinds if items is not None and kind not in items]
    if unlisted:
        raise PublishError(f"the items file lists no {', '.join(unlisted)}; list them or leave them out of --kinds")
    chosen = {kind: (items or {}).get(kind) for kind in kinds}
    reports = [check_source(source, profile, kind, chosen[kind]) for kind in kinds]
    problems = [problem for report in reports for problem in report.problems]
    if problems:
        raise PublishError("the source can't be copied:\n  " + "\n  ".join(problems))
    for report in reports:
        if target.collection_exists(report.name) and target.count(report.name, exact=True).count:
            raise PublishError(f"{report.name} already has points in the target, from run(s) "
                               f"{', '.join(runs_in(target, report.name))}; undo them first (--undo <run id>)")
    for report in reports:
        copy_collection(source, target, report, run_id, batch, chosen[report.kind])
        verify_copy(source, target, report.name, run_id, batch, chosen[report.kind])
        logger.info("copied %s: %d points, read back the same", report.name, report.points)
    return reports


def copy_collection(source: QdrantClient, target: QdrantClient, report: SourceReport, run_id: str,
                    batch: int, items: Items | None = None) -> None:
    """Creates the collection (if missing) and its payload indexes, then writes the points (only the listed items)."""
    if not target.collection_exists(report.name):
        hnsw = source.get_collection(report.name).config.hnsw_config
        target.create_collection(report.name, vectors_config=models.VectorParams(
            size=source.get_collection(report.name).config.params.vectors.size, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=hnsw.m, ef_construct=hnsw.ef_construct))
    for field, schema in INDEXES.items():  # before the points, so strict mode accepts the first query
        target.create_payload_index(collection_name=report.name, field_name=field, field_schema=schema, wait=True)
    for points in scroll_all(source, report.name, vectors=True, batch=batch, items=items):
        target.upsert(report.name, wait=True, points=[
            models.PointStruct(id=point.id, vector=point.vector, payload={**(point.payload or {}), RUN_FIELD: run_id})
            for point in points])


def verify_copy(source: QdrantClient, target: QdrantClient, name: str, run_id: str, batch: int,
                items: Items | None = None) -> None:
    """Reads every point copied back from the target and compares it with the source (only the listed items, if given).

    Raises:
        PublishError: a point is missing or its vector or payload differs, or the target has extra points.
    """
    copied = 0
    for points in scroll_all(source, name, vectors=True, batch=batch, items=items):
        found = {point.id: point for point in target.retrieve(name, ids=[point.id for point in points],
                                                               with_payload=True, with_vectors=True)}
        for point in points:
            stored = found.get(point.id)
            if stored is None:
                raise PublishError(f"{name} point {point.id} was not stored")
            if stored.payload != {**(point.payload or {}), RUN_FIELD: run_id}:
                raise PublishError(f"{name} point {point.id}: the stored payload differs")
            if any(abs(a - b) > COPY_TOLERANCE for a, b in zip(stored.vector, point.vector, strict=True)):
                raise PublishError(f"{name} point {point.id}: the stored vector differs")
        copied += len(points)
    stored_count = target.count(name, exact=True).count
    if stored_count != copied:
        raise PublishError(f"{name} has {stored_count} points in the target, the source {copied}")


def undo(target: QdrantClient, profile: Profile, kinds: tuple[str, ...], run_id: str) -> dict[str, int]:
    """Removes what one publish run wrote.

    A collection whose points are all of that run is deleted (with its payload indexes); otherwise only that run's
    points are.

    Returns:
        Points removed per collection (0: the collection had none of that run, or doesn't exist).

    Raises:
        ApiException: the target can't be reached or refuses a request.
    """
    removed = {}
    for kind in kinds:
        name = collection_name(kind, profile)
        if not target.collection_exists(name):
            removed[name] = 0
            continue
        mine = target.count(name, count_filter=run_filter(run_id), exact=True).count
        if mine and mine == target.count(name, exact=True).count:
            target.delete_collection(name)
        elif mine:
            target.delete(name, points_selector=models.FilterSelector(filter=run_filter(run_id)), wait=True)
        removed[name] = mine
    return removed


def parse_args(argv: list[str] | None, environ: Mapping[str, str]) -> argparse.Namespace:
    """Parses command-line arguments. There is deliberately no key option: a key in argv lands in the shell history."""
    parser = argparse.ArgumentParser(description="Copy one model's chunk collections to another Qdrant "
                                                 "(dry run unless --write).")
    parser.add_argument("--source-url", default=environ.get("SOURCE_QDRANT_URL"),
                        help="the Qdrant to copy from (default: SOURCE_QDRANT_URL)")
    parser.add_argument("--target-url", default=environ.get("QDRANT_CLOUD_URL"),
                        help="the Qdrant to copy to (default: QDRANT_CLOUD_URL)")
    parser.add_argument("--key-env", default=DEFAULT_KEY_ENV,
                        help=f"environment variable holding the target's key (default: {DEFAULT_KEY_ENV})")
    parser.add_argument("--profile", choices=sorted(name for name, profile in PROFILES.items()
                                                    if searchable_in_a_demo(profile)),
                        default="e5-small", help="the model whose collections are copied")
    parser.add_argument("--kinds", nargs="+", choices=(PDF, VIDEO), default=[PDF, VIDEO])
    parser.add_argument("--items", metavar="FILE", help="copy only the items listed in this JSON file "
                        '({"pdf": {item_id: title}, "video": {...}}); default: every point')
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("publish-%Y%m%dT%H%M%SZ"),
                        help="stored in every copied point (default: publish-<UTC time>)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="copy the points (default: dry run)")
    action.add_argument("--undo", metavar="RUN_ID", help="remove what that run wrote from the target")
    return parser.parse_args(argv)


def describe(report: SourceReport) -> str:
    """One report as terminal lines."""
    lines = [f"{report.name} ({report.kind}): {report.points} points, {report.items} items, "
             f"vectors {report.vector_bytes / 2**20:.1f} MiB, payloads {report.payload_bytes / 2**20:.1f} MiB "
             "(raw; Qdrant's graph and indexes come on top)",
             f"  payload fields: {', '.join(report.payload_keys) or '-'}"]
    lines += [f"  PROBLEM {problem}" for problem in report.problems]
    return "\n".join(lines)


def main(argv: list[str] | None = None, make_client: Callable[..., QdrantClient] = QdrantClient,
         environ: Mapping[str, str] | None = None) -> int:
    """Runs the command; returns the exit code. make_client and environ are replaced in tests."""
    environ = os.environ if environ is None else environ
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs every request with the cluster's address
    args = parse_args(argv, environ)
    profile, kinds = PROFILES[args.profile], tuple(args.kinds)
    needs_target = args.write or args.undo
    key = (environ.get(args.key_env) or "").strip()
    missing = ([] if args.undo or args.source_url else ["--source-url (or SOURCE_QDRANT_URL)"])
    if needs_target:
        missing += [] if args.target_url else ["--target-url (or QDRANT_CLOUD_URL)"]
        missing += [] if key else [args.key_env]
    if missing:
        logger.error("missing: %s", ", ".join(missing))
        return 2
    try:
        if args.undo:
            target = make_client(url=args.target_url, api_key=key, timeout=TIMEOUT)
            removed = undo(target, profile, kinds, args.undo)
            print("\n".join(f"{name}: removed {count} points of run {args.undo}" for name, count in removed.items()))
            return 0
        try:  # read before any client is made, so a bad file stops the run with nothing touched
            items = load_items(args.items) if args.items else None
        except PublishError as error:
            logger.error("%s", error)
            return 2
        if items is not None:
            print(f"items file {args.items}: " + ", ".join(f"{len(listed)} {kind}" for kind, listed in items.items()))
        source = make_client(url=args.source_url, timeout=TIMEOUT)
        target = make_client(url=args.target_url, api_key=key, timeout=TIMEOUT) if args.write else None
        if not args.write:
            unlisted = [kind for kind in kinds if items is not None and kind not in items]
            if unlisted:
                raise PublishError(f"the items file lists no {', '.join(unlisted)}; list them or leave them out of "
                                   "--kinds")
            reports = [check_source(source, profile, kind, (items or {}).get(kind)) for kind in kinds]
            print("\n".join(describe(report) for report in reports))
            bad = any(report.problems for report in reports)
            print(f"dry run: nothing written; {'the source has problems' if bad else 'ready to copy'}. "
                  "Add --write to copy.")
            return 1 if bad else 0
        print(f"run {args.run_id}: copying {', '.join(kinds)} of {profile.name}. "
              f"If it stops half-way: --undo {args.run_id}")
        reports = publish(source, target, profile, kinds, args.run_id, items=items)
        print("\n".join(describe(report) for report in reports))
        print(f"done: every point read back the same. To remove this copy: --undo {args.run_id}")
        return 0
    except PublishError as error:
        logger.error("%s", error)
        return 1
    except (ApiException, OSError) as error:  # the message can name the cluster but never holds the key
        logger.error("a Qdrant can't be reached or refused a request: %s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
