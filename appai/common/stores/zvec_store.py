"""Zvec as a VectorStore: one Zvec collection (a folder) per collection.

How: open it with open_store("zvec", folder) (__init__.py).
Search compares the question with every stored vector (Zvec's flat index: exact). Zvec can group results itself, but
its groups sometimes miss a closer chunk (0.9.0: 2 of 1,080 test searches), so they are grouped in folder.py.
One process can write a collection, or several can read it, but not both at once. So a collection is opened for
reading until something is written to it.
Side effects: create, write and delete change the collection's folder.
"""

import json
import os
from collections.abc import Iterator
from typing import Any

import numpy as np

from .base import Hit, StoredChunk, VectorStore
from .folder import check_folder, chunk_labels, default_folder, filter_labels, group_by_item, load_package

VECTOR, ITEM, LANG, CHUNK, LABELS = "vector", "item_id", "lang", "chunk", "labels"  # field names


def quoted(values: list[str]) -> str:
    """The values as a Zvec list: 'a','b'. Zvec only reads \\' and \\" as escapes (tested with 0.9.0), so another
    backslash stays as it is."""
    return ",".join("'" + value.replace('"', '\\"').replace("'", "\\'") + "'" for value in values)


def build_filter(filters: dict[str, Any] | None) -> str | None:
    """The Zvec filter for {field: value}."""
    labels = filter_labels(filters)
    return f"{LABELS} contain_all ({quoted(labels)})" if labels else None


class ZvecStore(VectorStore):
    """See VectorStore."""

    errors = (RuntimeError,)  # Zvec has no error class of its own

    def __init__(self, folder: str):
        """Args: the folder with the collections. It is created with the first collection."""
        self._folder, self._zvec = check_folder(folder), load_package("zvec")
        self._open: dict[str, tuple[Any, bool]] = {}  # name: (collection, opened for writing)

    @classmethod
    def default_url(cls) -> str:
        """See VectorStore."""
        return default_folder("zvec")

    @classmethod
    def open(cls, url: str, timeout: int) -> "ZvecStore":
        """See VectorStore. url is the folder; timeout is not used, because there is no server to wait for."""
        return cls(url)

    def close(self) -> None:
        """Closes the collections, so another process can write them."""
        while self._open:
            self._open.popitem()[1][0].close()  # this also saves what was written

    def _path(self, collection: str) -> str:
        return os.path.join(self._folder, collection)

    def _collection(self, name: str, write: bool = False) -> Any:
        """The opened collection. One that is open for reading is opened again before the first write."""
        found, writable = self._open.get(name, (None, False))
        if found is not None and (writable or not write):
            return found
        if found is not None:
            self._open.pop(name)[0].close()
        try:
            found = self._zvec.open(self._path(name), self._zvec.CollectionOption(read_only=not write))
        except RuntimeError as error:
            if write or "WAL recovery" not in str(error):
                raise
            # A write was cut off, such as by a power cut. Opening it once for writing restores it from Zvec's log.
            self._zvec.open(self._path(name)).close()
            found = self._zvec.open(self._path(name), self._zvec.CollectionOption(read_only=True))
        self._open[name] = (found, write)
        return found

    def _check(self, statuses: Any) -> None:
        """Zvec returns a status per chunk instead of raising."""
        bad = [status for status in statuses if not status.ok()]
        if bad:
            raise RuntimeError(f"{len(bad)} chunks failed, the first with: {bad[0]}")

    def collections(self) -> set[str]:
        """See VectorStore."""
        if not os.path.isdir(self._folder):
            return set()
        return {name for name in os.listdir(self._folder) if os.path.isdir(self._path(name))}

    def exists(self, collection: str) -> bool:
        """See VectorStore."""
        return os.path.isdir(self._path(collection))

    def settings_problem(self, collection: str, dims: int) -> str | None:
        """See VectorStore."""
        found = self._collection(collection).schema.vector(VECTOR)
        if found.dimension == dims and found.index_param.metric_type == self._zvec.MetricType.COSINE:
            return None
        return f"size {found.dimension}, {found.index_param.metric_type}"

    def create(self, collection: str, dims: int) -> None:
        """See VectorStore."""
        zvec, text = self._zvec, self._zvec.DataType.STRING
        os.makedirs(self._folder, exist_ok=True)
        indexed = zvec.InvertIndexParam()
        self._open[collection] = (zvec.create_and_open(self._path(collection), zvec.CollectionSchema(
            name=collection,
            fields=[zvec.FieldSchema(ITEM, text, index_param=indexed), zvec.FieldSchema(LANG, text),
                    zvec.FieldSchema(CHUNK, text),
                    zvec.FieldSchema(LABELS, zvec.DataType.ARRAY_STRING, index_param=indexed)],
            vectors=[zvec.VectorSchema(VECTOR, zvec.DataType.VECTOR_FP32, dims, index_param=zvec.FlatIndexParam(
                metric_type=zvec.MetricType.COSINE))])), True)

    def write(self, collection: str, chunks: list[dict], vectors: np.ndarray) -> None:
        """See VectorStore."""
        target = self._collection(collection, write=True)
        self._check(target.upsert([self._zvec.Doc(
            id=chunk["chunk_id"], vectors={VECTOR: vector.tolist()},
            fields={ITEM: chunk[ITEM], LANG: chunk[LANG], CHUNK: json.dumps(chunk, ensure_ascii=False),
                    LABELS: chunk_labels(chunk)}) for chunk, vector in zip(chunks, vectors, strict=True)]))

    def read(self, collection: str, ids: list[str]) -> dict[str, StoredChunk]:
        """See VectorStore."""
        found = self._collection(collection).fetch(ids, output_fields=[CHUNK])
        return {chunk_id: StoredChunk(json.loads(doc.field(CHUNK)), np.array(doc.vector(VECTOR)))
                for chunk_id, doc in found.items()}

    def chunks_of_items(self, collection: str, item_ids: list[str]) -> Iterator[tuple[str, str, str]]:
        """See VectorStore."""
        for doc in self._matching(collection, f"{ITEM} in ({quoted(item_ids)})", [ITEM, LANG]):
            yield doc.id, doc.field(ITEM), doc.field(LANG)

    def _matching(self, collection: str, condition: str | None, fields: list[str]) -> list:
        """Every chunk that matches the condition. Without a limit, Zvec returns 10."""
        found = self._collection(collection)
        total = found.stats.doc_count
        return found.query(topk=total, filter=condition, output_fields=fields) if total else []

    def delete(self, collection: str, ids: list[str]) -> None:
        """See VectorStore."""
        self._check(self._collection(collection, write=True).delete(ids))

    def tidy(self, collection: str) -> None:
        """See VectorStore. Saving once here, not after each write, keeps the number of files small. Until then the
        writes are safe in Zvec's log."""
        target = self._collection(collection, write=True)
        target.flush()
        target.optimize()

    def count(self, collection: str, filters: dict[str, Any] | None = None) -> int:
        """See VectorStore."""
        condition = build_filter(filters)
        if condition is None:
            return self._collection(collection).stats.doc_count
        return len(self._matching(collection, condition, []))

    def search(self, collection: str, query: list[float], *, filters: dict[str, Any], min_score: float, items: int,
               chunks_per_item: int) -> list[tuple[str, list[Hit]]]:
        """See VectorStore."""
        target = self._collection(collection)

        def closest(limit: int, item_id: str | None) -> list[tuple[str, Hit]]:
            """See group_by_item. Zvec returns the cosine distance, which is 1 - similarity."""
            conditions = [build_filter(filters), item_id and f"{ITEM} = {quoted([item_id])}"]
            docs = target.query(self._zvec.Query(VECTOR, vector=list(query)), topk=limit,
                                filter=" and ".join(filter(None, conditions)) or None, output_fields=[ITEM, CHUNK])
            return [(doc.field(ITEM), Hit(1 - doc.score, json.loads(doc.field(CHUNK))))
                    for doc in docs if 1 - doc.score >= min_score]

        return group_by_item(closest, items, chunks_per_item)
