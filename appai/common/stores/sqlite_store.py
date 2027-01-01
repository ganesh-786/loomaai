"""SQLite with the sqlite-vec extension as a VectorStore: one database file per collection.

How: open it with open_store("sqlite-vec", folder) (__init__.py).
Search compares the question with every stored vector (exact, no index), which is fast enough for the tens of
thousands of chunks Looma has.
Side effects: create, write and delete change the collection's file in the folder.
"""

import json
import os
import sqlite3
from collections.abc import Iterator
from typing import Any

import numpy as np

from .base import Hit, StoredChunk, VectorStore
from .folder import check_folder, chunk_labels, default_folder, filter_labels, load_package

SUFFIX = ".sqlite"
SCHEMA = """
CREATE TABLE settings (dims INTEGER NOT NULL);
CREATE TABLE chunks (id INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, item_id TEXT NOT NULL,
                     lang TEXT NOT NULL, chunk TEXT NOT NULL);
CREATE INDEX chunks_item ON chunks (item_id);
CREATE TABLE vectors (id INTEGER PRIMARY KEY, item_id TEXT NOT NULL, vector BLOB NOT NULL);
CREATE TABLE labels (label TEXT NOT NULL, id INTEGER NOT NULL, PRIMARY KEY (label, id)) WITHOUT ROWID;
CREATE INDEX labels_id ON labels (id);
"""


def marks(values: list) -> str:
    """The placeholders of an SQL list: ?,?,?"""
    return ",".join("?" * len(values))


def having(labels: list[str]) -> str:
    """The SQL condition for rows that have all labels; its parameters are the labels."""
    return " AND ".join(["id IN (SELECT id FROM labels WHERE label = ?)"] * len(labels)) or "1"


class SqliteVecStore(VectorStore):
    """See VectorStore."""

    errors = (sqlite3.Error,)

    def __init__(self, folder: str):
        """Args: the folder with the database files. It is created with the first collection."""
        self._folder, self._extension = check_folder(folder), load_package("sqlite_vec")
        self._open: dict[str, sqlite3.Connection] = {}

    @classmethod
    def default_url(cls) -> str:
        """See VectorStore."""
        return default_folder("sqlite-vec")

    @classmethod
    def open(cls, url: str, timeout: int) -> "SqliteVecStore":
        """See VectorStore. url is the folder; timeout is not used, because there is no server to wait for."""
        return cls(url)

    def close(self) -> None:
        """Closes the files."""
        while self._open:
            self._open.popitem()[1].close()

    def _path(self, collection: str) -> str:
        return os.path.join(self._folder, collection + SUFFIX)

    def _connect(self, collection: str) -> sqlite3.Connection:
        """The collection's connection, opened once."""
        if collection not in self._open:
            if not self.exists(collection):  # SQLite would create an empty file
                raise sqlite3.OperationalError(f"collection {collection} doesn't exist in {self._folder}")
            self._open[collection] = self._load(collection)
        return self._open[collection]

    def _load(self, collection: str) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path(collection))
        connection.enable_load_extension(True)
        self._extension.load(connection)
        connection.enable_load_extension(False)
        return connection

    def collections(self) -> set[str]:
        """See VectorStore."""
        if not os.path.isdir(self._folder):
            return set()
        return {name.removesuffix(SUFFIX) for name in os.listdir(self._folder) if name.endswith(SUFFIX)}

    def exists(self, collection: str) -> bool:
        """See VectorStore."""
        return os.path.isfile(self._path(collection))

    def settings_problem(self, collection: str, dims: int) -> str | None:
        """See VectorStore. The distance is chosen by the search, so only the size can be wrong."""
        found = self._connect(collection).execute("SELECT dims FROM settings").fetchone()[0]
        return None if found == dims else f"size {found}"

    def create(self, collection: str, dims: int) -> None:
        """See VectorStore."""
        if self.exists(collection):
            raise sqlite3.OperationalError(f"collection {collection} already exists")
        os.makedirs(self._folder, exist_ok=True)
        connection = self._open[collection] = self._load(collection)
        connection.executescript("BEGIN;" + SCHEMA + f"INSERT INTO settings VALUES ({int(dims)}); COMMIT;")

    def write(self, collection: str, chunks: list[dict], vectors: np.ndarray) -> None:
        """See VectorStore."""
        connection = self._connect(collection)
        with connection:  # one transaction: all chunks or none
            self._remove(connection, [chunk["chunk_id"] for chunk in chunks])
            for chunk, vector in zip(chunks, np.asarray(vectors, dtype="<f4"), strict=True):
                row = connection.execute(
                    "INSERT INTO chunks (chunk_id, item_id, lang, chunk) VALUES (?, ?, ?, ?)",
                    (chunk["chunk_id"], chunk["item_id"], chunk["lang"], json.dumps(chunk, ensure_ascii=False))
                ).lastrowid
                connection.execute("INSERT INTO vectors VALUES (?, ?, ?)", (row, chunk["item_id"], vector.tobytes()))
                connection.executemany("INSERT INTO labels VALUES (?, ?)",
                                       [(name, row) for name in chunk_labels(chunk)])

    @staticmethod
    def _remove(connection: sqlite3.Connection, ids: list[str]) -> None:
        rows = [row for row, in connection.execute(f"SELECT id FROM chunks WHERE chunk_id IN ({marks(ids)})", ids)]
        for table in ("labels", "vectors", "chunks"):
            connection.execute(f"DELETE FROM {table} WHERE id IN ({marks(rows)})", rows)

    def read(self, collection: str, ids: list[str]) -> dict[str, StoredChunk]:
        """See VectorStore."""
        rows = self._connect(collection).execute(
            f"SELECT chunk_id, chunk, vector FROM chunks JOIN vectors USING (id) WHERE chunk_id IN ({marks(ids)})", ids)
        return {chunk_id: StoredChunk(json.loads(chunk), np.frombuffer(vector, dtype="<f4"))
                for chunk_id, chunk, vector in rows}

    def chunks_of_items(self, collection: str, item_ids: list[str]) -> Iterator[tuple[str, str, str]]:
        """See VectorStore."""
        yield from self._connect(collection).execute(
            f"SELECT chunk_id, item_id, lang FROM chunks WHERE item_id IN ({marks(item_ids)})", item_ids).fetchall()

    def delete(self, collection: str, ids: list[str]) -> None:
        """See VectorStore."""
        connection = self._connect(collection)
        with connection:
            self._remove(connection, ids)

    def count(self, collection: str, filters: dict[str, Any] | None = None) -> int:
        """See VectorStore."""
        labels = filter_labels(filters)
        return self._connect(collection).execute(f"SELECT count(*) FROM chunks WHERE {having(labels)}",
                                                 labels).fetchone()[0]

    def search(self, collection: str, query: list[float], *, filters: dict[str, Any], min_score: float, items: int,
               chunks_per_item: int) -> list[tuple[str, list[Hit]]]:
        """See VectorStore."""
        labels = filter_labels(filters)
        rows = self._connect(collection).execute(f"""
            WITH scored AS MATERIALIZED (
                SELECT id, item_id, 1 - vec_distance_cosine(vector, ?) AS score FROM vectors
                WHERE {having(labels)}),
            ranked AS (
                SELECT id, item_id, score, row_number() OVER (PARTITION BY item_id ORDER BY score DESC, id) AS place,
                       max(score) OVER (PARTITION BY item_id) AS best
                FROM scored WHERE score >= ?),
            kept AS (
                SELECT *, dense_rank() OVER (ORDER BY best DESC, item_id) AS item_place FROM ranked)
            SELECT kept.item_id, score, chunk FROM kept JOIN chunks USING (id)
            WHERE item_place <= ? AND place <= ? ORDER BY item_place, place""",
            [np.asarray(query, dtype="<f4").tobytes(), *labels, min_score, items, chunks_per_item])
        groups: dict[str, list[Hit]] = {}
        for item_id, score, chunk in rows:
            groups.setdefault(item_id, []).append(Hit(score, json.loads(chunk)))
        return list(groups.items())
