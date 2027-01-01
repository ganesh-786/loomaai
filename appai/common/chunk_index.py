"""Store an embedding run in a vector database: one point per chunk.

What: load_run() checks a finished embedding run, the other functions create its collection, compare it with what is
stored, write the points and read them back.
Why: a vector stored under the wrong chunk, model or size raises no error; it only makes search worse. So each is
checked before and after writing.
How: imported by appai/cli/index_chunks.py. Search must take the collection name from collection_name().
Inputs: an embedding run folder (appai/cli/embed_chunks.py) and a VectorStore (appai/common/stores).
Outputs: points with id = chunk_id, vector = the chunk's row of vectors.npy, payload = the chunk, unchanged.
Side effects: ensure_collection, upsert and delete_points change the database, in the run's own collection only. The
prototype's "activities" collection is never used.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

from .chunk_embeddings import MANIFEST_FILE, VECTORS_SCHEMA, EmbeddingError, check_vectors, read_vectors
from .embedding_profiles import PROFILES, Profile
from .stores import VectorStore

BATCH = int(os.getenv("QDRANT_BATCH", "100"))             # points per request
TOLERANCE = float(os.getenv("QDRANT_TOLERANCE", "1e-5"))  # a database may scale vectors to length 1 again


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


def collection_name(source_type: str, profile: Profile) -> str:
    """One collection per kind and exact model, because vectors of different models can't be compared."""
    return f"chunks-{source_type}-{profile.name}-{profile.revision[:8]}"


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
        run = IndexRun(chunks, vectors, profile, collection_name(manifest["source_type"], profile))
        if len(set(run.ids())) != len(chunks):
            raise ChunkIndexError("a chunk_id occurs twice")
        return run
    except (EmbeddingError, ValueError, KeyError, TypeError) as error:
        raise ChunkIndexError(f"{run_dir}: {type(error).__name__}: {error}") from error


def check_collection(store: VectorStore, run: IndexRun) -> bool:
    """Returns whether the collection exists. Raises ChunkIndexError when its vectors have another size or distance."""
    if not store.exists(run.collection):
        return False
    problem = store.settings_problem(run.collection, run.profile.dims)
    if problem:
        raise ChunkIndexError(f"collection {run.collection} has other vector settings: {problem}")
    return True


def ensure_collection(store: VectorStore, run: IndexRun) -> None:
    """Creates the collection when it is missing. An existing one is never deleted."""
    if not check_collection(store, run):
        store.create(run.collection, run.profile.dims)


def stored_ids(store: VectorStore, run: IndexRun) -> tuple[set[str], set[str]]:
    """Compares the collection with the run.

    Returns:
        (ids of this run already stored, stale ids: points of the same item and language that the run no longer has).
    """
    ids = set(run.ids())
    items = {(chunk["item_id"], chunk["lang"]) for chunk in run.chunks}
    stored, stale = set(), set()
    for chunk_id, item_id, lang in store.chunks_of_items(run.collection, sorted({item for item, _ in items})):
        if chunk_id in ids:
            stored.add(chunk_id)
        elif (item_id, lang) in items:
            stale.add(chunk_id)
    return stored, stale


def upsert(store: VectorStore, run: IndexRun) -> None:
    """Writes every chunk. The id is the chunk_id, so running it again replaces points instead of adding copies."""
    for start in range(0, len(run.chunks), BATCH):
        part = slice(start, start + BATCH)
        store.write(run.collection, run.chunks[part], run.vectors[part])


def delete_points(store: VectorStore, run: IndexRun, ids: set[str]) -> None:
    """Deletes the given points."""
    if ids:
        store.delete(run.collection, sorted(ids))


def verify(store: VectorStore, run: IndexRun) -> None:
    """Reads every point back. Raises ChunkIndexError when one is missing or differs from the run."""
    for start in range(0, len(run.chunks), BATCH):
        part = slice(start, start + BATCH)
        found = store.read(run.collection, run.ids()[part])
        for chunk, vector in zip(run.chunks[part], run.vectors[part]):
            stored = found.get(chunk["chunk_id"])
            if stored is None:
                raise ChunkIndexError(f"{chunk['chunk_id']} was not stored")
            if stored.chunk != chunk:
                raise ChunkIndexError(f"{chunk['chunk_id']}: the stored payload differs")
            if not np.allclose(stored.vector, vector, rtol=0, atol=TOLERANCE):
                raise ChunkIndexError(f"{chunk['chunk_id']}: the stored vector differs")
