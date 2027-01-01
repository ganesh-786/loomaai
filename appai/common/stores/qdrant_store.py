"""Qdrant as a VectorStore: one point per chunk, with id = chunk_id and payload = the chunk.

How: open it with open_store("qdrant", url) or wrap an existing client with as_store() (__init__.py).
Side effects: create, write and delete change the Qdrant server.
"""

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from .base import Hit, StoredChunk, VectorStore

DEFAULT_URL = "http://localhost:46333"  # the port docker-compose.yml publishes
SCROLL_LIMIT = 1000  # points per request when listing


def build_filter(filters: dict[str, Any] | None) -> models.Filter | None:
    """The Qdrant filter for {field: value}. Qdrant's match also finds a value inside a list."""
    must = [models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in (filters or {}).items()]
    return models.Filter(must=must) if must else None


class QdrantStore(VectorStore):
    """See VectorStore."""

    errors = (ApiException,)

    def __init__(self, client: QdrantClient):
        """Args: a client of the server to use."""
        self._client = client

    @classmethod
    def default_url(cls) -> str:
        """See VectorStore."""
        return os.getenv("QDRANT_URL") or DEFAULT_URL

    @classmethod
    def open(cls, url: str, timeout: int) -> "QdrantStore":
        """See VectorStore."""
        return cls(QdrantClient(url=url, timeout=timeout))

    def collections(self) -> set[str]:
        """See VectorStore."""
        return {collection.name for collection in self._client.get_collections().collections}

    def exists(self, collection: str) -> bool:
        """See VectorStore."""
        return self._client.collection_exists(collection)

    def settings_problem(self, collection: str, dims: int) -> str | None:
        """See VectorStore."""
        found = self._client.get_collection(collection).config.params.vectors
        if (isinstance(found, models.VectorParams) and found.size == dims
                and found.distance == models.Distance.COSINE):
            return None
        return str(found)

    def create(self, collection: str, dims: int) -> None:
        """See VectorStore."""
        self._client.create_collection(collection, vectors_config=models.VectorParams(
            size=dims, distance=models.Distance.COSINE))

    def write(self, collection: str, chunks: list[dict], vectors: np.ndarray) -> None:
        """See VectorStore."""
        self._client.upsert(collection, wait=True, points=[
            models.PointStruct(id=chunk["chunk_id"], vector=vector.tolist(), payload=chunk)
            for chunk, vector in zip(chunks, vectors, strict=True)])

    def read(self, collection: str, ids: list[str]) -> dict[str, StoredChunk]:
        """See VectorStore."""
        return {point.id: StoredChunk(point.payload, np.array(point.vector)) for point in self._client.retrieve(
            collection, ids=ids, with_payload=True, with_vectors=True)}

    def chunks_of_items(self, collection: str, item_ids: list[str]) -> Iterator[tuple[str, str, str]]:
        """See VectorStore."""
        same_items = models.Filter(must=[models.FieldCondition(key="item_id", match=models.MatchAny(any=item_ids))])
        offset = None
        while True:
            points, offset = self._client.scroll(collection, scroll_filter=same_items, limit=SCROLL_LIMIT,
                                                 offset=offset, with_payload=["item_id", "lang"], with_vectors=False)
            for point in points:
                yield point.id, point.payload["item_id"], point.payload["lang"]
            if offset is None:
                return

    def delete(self, collection: str, ids: list[str]) -> None:
        """See VectorStore."""
        self._client.delete(collection, wait=True, points_selector=models.PointIdsList(points=ids))

    def count(self, collection: str, filters: dict[str, Any] | None = None) -> int:
        """See VectorStore."""
        return self._client.count(collection, count_filter=build_filter(filters), exact=True).count

    def search(self, collection: str, query: list[float] | models.Document, *, filters: dict[str, Any],
               min_score: float, items: int, chunks_per_item: int) -> list[tuple[str, list[Hit]]]:
        """See VectorStore. A Document is embedded by Qdrant Cloud (cloud mode, appai/common/retrieval.py)."""
        groups = self._client.query_points_groups(
            collection, query=query, group_by="item_id", limit=items, group_size=chunks_per_item,
            score_threshold=min_score, query_filter=build_filter(filters), with_payload=True).groups
        return [(str(group.id), [Hit(point.score, point.payload) for point in group.hits]) for group in groups]
