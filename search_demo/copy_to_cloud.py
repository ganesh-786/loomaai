"""Copies one model's chunk collections from a local Qdrant to Qdrant Cloud.

What: for the profile (default embeddinggemma-2), copies chunks-pdf-<model> and chunks-video-<model>: vector settings,
payload indexes and every point with its vector and payload, and adds the payload indexes search needs. Then checks that
the counts match.
Why: the hosted Search demo reads Qdrant Cloud. Copying points works whatever the two Qdrant versions are; a snapshot
from the local v1.12.6 may not restore on the newer Cloud version.
How (from the Looma-AI folder, local Qdrant running):
    QDRANT_CLOUD_API_KEY=<key> env/bin/python search_demo/copy_to_cloud.py --to-url https://<cluster>.cloud.qdrant.io
Options: --from-url (default http://localhost:46333), --profile, --replace (delete and copy again a collection the
cloud already has; without it the script stops instead).
Side effects: creates (with --replace: first deletes) the collections on the target. The source is only read.
"""

import argparse
import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "appai"))
from common.chunk_index import collection_name  # noqa: E402  (needs the path above)
from common.embedding_profiles import PROFILES  # noqa: E402

KINDS = ("pdf", "video")
BATCH = 256
# Fields search filters or groups by (common/retrieval.py). Qdrant Cloud's strict mode refuses a filter or group_by on a
# field with no index ("Index required but not found"); a local Qdrant does not ask for one.
SEARCH_INDEXES = {"item_id": models.PayloadSchemaType.KEYWORD, "chunk_no": models.PayloadSchemaType.INTEGER,
                  "lang": models.PayloadSchemaType.KEYWORD, "ch_id": models.PayloadSchemaType.KEYWORD}


def copy_collection(source: QdrantClient, target: QdrantClient, name: str, replace: bool) -> int:
    """Copies one collection and returns its point count.

    Raises:
        SystemExit: the target already has it and replace is off, or the counts differ after the copy.
    """
    info = source.get_collection(name)
    if target.collection_exists(name):
        if not replace:
            raise SystemExit(f"{name} already exists on the target; run again with --replace to copy it again")
        target.delete_collection(name)
    target.create_collection(name, vectors_config=info.config.params.vectors)
    indexes = {field: schema.data_type for field, schema in (info.payload_schema or {}).items()}
    for field, schema in {**SEARCH_INDEXES, **indexes}.items():
        target.create_payload_index(name, field_name=field, field_schema=schema, wait=True)

    offset = None
    while True:
        points, offset = source.scroll(name, limit=BATCH, offset=offset, with_payload=True, with_vectors=True)
        if points:
            target.upload_points(name, points=points, wait=True)
        if offset is None:
            break
    expected = source.count(name, exact=True).count
    copied = target.count(name, exact=True).count
    if copied != expected:
        raise SystemExit(f"{name}: copied {copied} points, the source has {expected}")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--to-url", required=True, help="Qdrant Cloud cluster URL")
    parser.add_argument("--from-url", default="http://localhost:46333", help="local Qdrant (default: %(default)s)")
    parser.add_argument("--profile", default="embeddinggemma-2", choices=sorted(PROFILES))
    parser.add_argument("--replace", action="store_true", help="copy again a collection the target already has")
    args = parser.parse_args()
    api_key = os.getenv("QDRANT_CLOUD_API_KEY")
    if not api_key:
        raise SystemExit("set QDRANT_CLOUD_API_KEY to the cluster's API key")

    source = QdrantClient(url=args.from_url, timeout=60)
    target = QdrantClient(url=args.to_url, api_key=api_key, timeout=120)
    for kind in KINDS:
        name = collection_name(kind, PROFILES[args.profile])
        if not source.collection_exists(name):
            print(f"skip {name}: not in the local Qdrant")
            continue
        print(f"{name}: {copy_collection(source, target, name, args.replace)} points copied")


if __name__ == "__main__":
    main()
