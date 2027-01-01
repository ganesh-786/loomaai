"""LanceDB as a VectorStore: one table per collection.

How: open it with open_store("lancedb", folder) (__init__.py).
Search compares the question with every stored vector (no vector index: exact).
Side effects: create, write and delete change the table's folder. LanceDB keeps the old version of a table after each
change, until tidy() removes it.
"""

import json
import os
from collections.abc import Iterator
from typing import Any

import numpy as np

from .base import Hit, StoredChunk, VectorStore
from .folder import check_folder, chunk_labels, default_folder, filter_labels, group_by_item, load_package


def quoted(values: list[str]) -> str:
    """The values as an SQL list: 'a','b'"""
    return ",".join("'" + value.replace("'", "''") + "'" for value in values)


def build_filter(filters: dict[str, Any] | None) -> str | None:
    """The LanceDB filter for {field: value}."""
    labels = filter_labels(filters)
    return f"array_has_all(labels, [{quoted(labels)}])" if labels else None


class LanceDbStore(VectorStore):
    """See VectorStore."""

    errors = (RuntimeError,)  # LanceDB has no error class of its own; it also raises OSError and ValueError

    def __init__(self, folder: str):
        """Args: the folder with the tables. It is created with the first collection."""
        self._folder, self._lancedb = check_folder(folder), load_package("lancedb")
        self._connection = None

    @classmethod
    def default_url(cls) -> str:
        """See VectorStore."""
        return default_folder("lancedb")

    @classmethod
    def open(cls, url: str, timeout: int) -> "LanceDbStore":
        """See VectorStore. url is the folder; timeout is not used, because there is no server to wait for."""
        return cls(url)

    def close(self) -> None:
        """Nothing stays open or locked between calls."""

    def _database(self) -> Any:
        if self._connection is None:  # connecting creates the folder, so not before it is needed
            self._connection = self._lancedb.connect(self._folder)
        return self._connection

    def _table(self, collection: str) -> Any:
        """The table as it is now, with what other processes wrote."""
        return self._database().open_table(collection)

    def collections(self) -> set[str]:
        """See VectorStore."""
        if not os.path.isdir(self._folder):
            return set()
        return {name.removesuffix(".lance") for name in os.listdir(self._folder) if name.endswith(".lance")}

    def exists(self, collection: str) -> bool:
        """See VectorStore."""
        return os.path.isdir(os.path.join(self._folder, collection + ".lance"))

    def settings_problem(self, collection: str, dims: int) -> str | None:
        """See VectorStore. The distance is chosen by the search, so only the size can be wrong."""
        found = self._table(collection).schema.field("vector").type.list_size
        return None if found == dims else f"size {found}"

    def create(self, collection: str, dims: int) -> None:
        """See VectorStore."""
        arrow = load_package("pyarrow")
        text = arrow.string()
        self._database().create_table(collection, schema=arrow.schema([
            ("chunk_id", text), ("item_id", text), ("lang", text), ("chunk", text), ("labels", arrow.list_(text)),
            ("vector", arrow.list_(arrow.float32(), dims))]))

    def write(self, collection: str, chunks: list[dict], vectors: np.ndarray) -> None:
        """See VectorStore."""
        rows = [{"chunk_id": chunk["chunk_id"], "item_id": chunk["item_id"], "lang": chunk["lang"],
                 "chunk": json.dumps(chunk, ensure_ascii=False), "labels": chunk_labels(chunk), "vector": vector}
                for chunk, vector in zip(chunks, np.asarray(vectors, dtype="<f4"), strict=True)]
        (self._table(collection).merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all()
         .execute(rows))

    def read(self, collection: str, ids: list[str]) -> dict[str, StoredChunk]:
        """See VectorStore."""
        rows = self._matching(collection, f"chunk_id IN ({quoted(ids)})", ["chunk_id", "chunk", "vector"])
        return {row["chunk_id"]: StoredChunk(json.loads(row["chunk"]), np.array(row["vector"])) for row in rows}

    def chunks_of_items(self, collection: str, item_ids: list[str]) -> Iterator[tuple[str, str, str]]:
        """See VectorStore."""
        for row in self._matching(collection, f"item_id IN ({quoted(item_ids)})", ["chunk_id", "item_id", "lang"]):
            yield row["chunk_id"], row["item_id"], row["lang"]

    def _matching(self, collection: str, condition: str, columns: list[str]) -> list[dict]:
        """Every row that matches the condition."""
        return self._table(collection).search().where(condition).select(columns).limit(None).to_list()

    def delete(self, collection: str, ids: list[str]) -> None:
        """See VectorStore."""
        self._table(collection).delete(f"chunk_id IN ({quoted(ids)})")

    def tidy(self, collection: str) -> None:
        """See VectorStore. This also removes the versions of the table that are older than 7 days."""
        self._table(collection).optimize()

    def count(self, collection: str, filters: dict[str, Any] | None = None) -> int:
        """See VectorStore."""
        return self._table(collection).count_rows(build_filter(filters))

    def search(self, collection: str, query: list[float], *, filters: dict[str, Any], min_score: float, items: int,
               chunks_per_item: int) -> list[tuple[str, list[Hit]]]:
        """See VectorStore."""
        table, vector = self._table(collection), np.asarray(query, dtype="<f4")

        def closest(limit: int, item_id: str | None) -> list[tuple[str, Hit]]:
            """See group_by_item. LanceDB returns the cosine distance, which is 1 - similarity."""
            conditions = [build_filter(filters), item_id and f"item_id = {quoted([item_id])}"]
            search = table.search(vector, vector_column_name="vector").distance_type("cosine")
            if any(conditions):
                search = search.where(" AND ".join(filter(None, conditions)), prefilter=True)
            rows = search.select(["item_id", "chunk", "_distance"]).limit(limit).to_list()
            return [(row["item_id"], Hit(1 - row["_distance"], json.loads(row["chunk"])))
                    for row in rows if 1 - row["_distance"] >= min_score]

        return group_by_item(closest, items, chunks_per_item)
