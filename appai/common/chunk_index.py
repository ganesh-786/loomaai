"""Store an embedding run in Qdrant: one point per chunk.

What: load_run() checks a finished embedding run, the other functions create its collection, compare it with what is
stored, write the points and read them back.
Why: a vector stored under the wrong chunk, model or size raises no error; it only makes search worse. So each is
checked before and after writing.
How: imported by appai/cli/index_chunks.py. Search must take the collection name from collection_name().
Inputs: an embedding run folder (appai/cli/embed_chunks.py) and a QdrantClient.
Outputs: points with id = chunk_id, vector = the chunk's row of vectors.npy, payload = the chunk, unchanged.
Side effects: ensure_collection, upsert and delete_points change Qdrant, in the run's own collection only. The
prototype's "activities" collection is never used.
"""

import json
import os
import re
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from .chunk_embeddings import MANIFEST_FILE, VECTORS_SCHEMA, EmbeddingError, check_vectors, read_vectors
from .embedding_inputs import CONTEXT, TEXT, VARIANTS
from .embedding_profiles import PROFILES, Profile

BATCH = int(os.getenv("QDRANT_BATCH", "100"))             # points per request
TOLERANCE = float(os.getenv("QDRANT_TOLERANCE", "1e-5"))  # Qdrant scales vectors to length 1 again when it stores them
CHUNK_SET = re.compile(r"[a-z0-9][a-z0-9-]{0,40}")          # as appai/cli/chunk.py allows; part of a collection name


class ChunkIndexError(Exception):
    """The run or the collection can't be trusted."""


@dataclass(frozen=True)
class IndexRun:
    """A checked embedding run: row i of vectors belongs to chunks[i]."""

    chunks: list[dict]
    vectors: np.ndarray
    profile: Profile
    collection: str

    def ids(self) -> list[str]:
        """The point id of each chunk."""
        return [chunk["chunk_id"] for chunk in self.chunks]


def collection_name(source_type: str, profile: Profile, chunk_set: str | None = None, variant: str = TEXT) -> str:
    """One collection per kind, exact model, chunk set and embedded text.

    Vectors of different models can't be compared, and the same passage cut or worded in two ways would be found twice.
    A run without a chunk set that embeds the text alone keeps the name used before 2026-12-28; search looks for it.
    """
    name = f"chunks-{source_type}-{profile.name}-{profile.revision[:8]}"
    if chunk_set:
        return f"{name}-{chunk_set}-{variant}"
    return name if variant == TEXT else f"{name}-{variant}"


def load_run(run_dir: str) -> IndexRun:
    """Reads an embedding run and checks it.

    Raises:
        ChunkIndexError: a file changed, or the run is not from a current model.
        OSError: a file is missing.
    """
    try:
        with open(os.path.join(run_dir, MANIFEST_FILE), encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest["schema"] != VECTORS_SCHEMA:
            raise ChunkIndexError(f"{MANIFEST_FILE}: schema {manifest['schema']!r}")
        profile = PROFILES.get(manifest["profile"]["name"])
        if profile is None or manifest["profile"]["revision"] != profile.revision:
            raise ChunkIndexError(f"{MANIFEST_FILE}: not a current model; embed the chunks again")
        chunks, vectors = read_vectors(run_dir)
        vectors = check_vectors(vectors, len(chunks), profile)
        kinds = {chunk["source_type"] for chunk in chunks}
        if kinds != {manifest["source_type"]}:
            raise ChunkIndexError(f"chunks hold {sorted(kinds)}, the manifest says {manifest['source_type']!r}")
        chunk_set = manifest["chunks"].get("chunk_set")
        variant = manifest.get("embedded_text", {"variant": TEXT})["variant"]  # runs before 2026-12-28 name none
        if chunk_set is not None and not CHUNK_SET.fullmatch(chunk_set):
            raise ChunkIndexError(f"{MANIFEST_FILE}: chunk set {chunk_set!r}")
        if variant not in (*VARIANTS, CONTEXT):
            raise ChunkIndexError(f"{MANIFEST_FILE}: text variant {variant!r}")
        run = IndexRun(chunks, vectors, profile, collection_name(manifest["source_type"], profile, chunk_set, variant))
        if len(set(run.ids())) != len(chunks):
            raise ChunkIndexError("a chunk_id occurs twice")
        return run
    except (EmbeddingError, ValueError, KeyError, TypeError) as error:
        raise ChunkIndexError(f"{run_dir}: {type(error).__name__}: {error}") from error


def check_collection(client: QdrantClient, run: IndexRun) -> bool:
    """Returns whether the collection exists. Raises ChunkIndexError when its vectors have another size or distance."""
    if not client.collection_exists(run.collection):
        return False
    found = client.get_collection(run.collection).config.params.vectors
    if (not isinstance(found, models.VectorParams) or found.size != run.profile.dims
            or found.distance != models.Distance.COSINE):
        raise ChunkIndexError(f"collection {run.collection} has other vector settings: {found}")
    return True


def ensure_collection(client: QdrantClient, run: IndexRun) -> None:
    """Creates the collection when it is missing. An existing one is never deleted."""
    if not check_collection(client, run):
        client.create_collection(run.collection, vectors_config=models.VectorParams(
            size=run.profile.dims, distance=models.Distance.COSINE))


def stored_ids(client: QdrantClient, run: IndexRun) -> tuple[set[str], set[str]]:
    """Compares the collection with the run.

    Returns:
        (ids of this run already stored, stale ids: points of the same item and language that the run no longer has).
    """
    ids = set(run.ids())
    items = {(chunk["item_id"], chunk["lang"]) for chunk in run.chunks}
    same_items = models.Filter(must=[models.FieldCondition(
        key="item_id", match=models.MatchAny(any=sorted({item for item, _ in items})))])
    stored, stale, offset = set(), set(), None
    while True:
        points, offset = client.scroll(run.collection, scroll_filter=same_items, limit=1000, offset=offset,
                                       with_payload=["item_id", "lang"], with_vectors=False)
        for point in points:
            if point.id in ids:
                stored.add(point.id)
            elif (point.payload["item_id"], point.payload["lang"]) in items:
                stale.add(point.id)
        if offset is None:
            return stored, stale


def upsert(client: QdrantClient, run: IndexRun) -> None:
    """Writes every chunk. The id is the chunk_id, so running it again replaces points instead of adding copies."""
    for start in range(0, len(run.chunks), BATCH):
        part = slice(start, start + BATCH)
        client.upsert(run.collection, wait=True, points=[
            models.PointStruct(id=chunk["chunk_id"], vector=vector.tolist(), payload=chunk)
            for chunk, vector in zip(run.chunks[part], run.vectors[part])])


def delete_points(client: QdrantClient, run: IndexRun, ids: set[str]) -> None:
    """Deletes the given points."""
    if ids:
        client.delete(run.collection, wait=True, points_selector=models.PointIdsList(points=sorted(ids)))


def verify(client: QdrantClient, run: IndexRun) -> None:
    """Reads every point back. Raises ChunkIndexError when one is missing or differs from the run."""
    for start in range(0, len(run.chunks), BATCH):
        part = slice(start, start + BATCH)
        found = {point.id: point for point in client.retrieve(
            run.collection, ids=run.ids()[part], with_payload=True, with_vectors=True)}
        for chunk, vector in zip(run.chunks[part], run.vectors[part]):
            point = found.get(chunk["chunk_id"])
            if point is None:
                raise ChunkIndexError(f"{chunk['chunk_id']} was not stored")
            if point.payload != chunk:
                raise ChunkIndexError(f"{chunk['chunk_id']}: the stored payload differs")
            if not np.allclose(np.array(point.vector), vector, rtol=0, atol=TOLERANCE):
                raise ChunkIndexError(f"{chunk['chunk_id']}: the stored vector differs")
