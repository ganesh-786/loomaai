"""The switch between Looma's code and a vector database: what every database must be able to do.

What: VectorStore lists the operations that indexing and search need. Each database has one class that does them.
Why: the rest of the code calls these operations only, so another database can be tested on the same chunks, vectors
and questions without changing it.
How: subclass VectorStore in a new file of this folder and add the class to STORES (__init__.py). Python refuses to
create a store that misses an operation.
Side effects: none here; create, write and delete change the database of the class that implements them.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Hit:
    """One chunk found by a search. score is the cosine similarity: from -1 to 1, higher is closer."""

    score: float
    chunk: dict


@dataclass(frozen=True)
class StoredChunk:
    """One chunk as the database holds it."""

    chunk: dict
    vector: np.ndarray


class VectorStore(ABC):
    """One vector database. It keeps each chunk with its vector, in named collections.

    A chunk is the dict of a chunk file: its id is chunk["chunk_id"], and it must come back unchanged.
    Filters are {field: value}: a chunk matches when the field equals the value or is a list that holds it. All must
    match.
    """

    # The exceptions this database raises when it can't be reached or refuses a request. They are not translated, so a
    # caller catches them with `except store.errors`.
    errors: tuple[type[Exception], ...] = ()

    @classmethod
    @abstractmethod
    def default_url(cls) -> str:
        """The address to use when a command gets no --url."""

    @classmethod
    @abstractmethod
    def open(cls, url: str, timeout: int) -> "VectorStore":
        """Connects to the database at url; timeout is in seconds."""

    @abstractmethod
    def collections(self) -> set[str]:
        """The names of the stored collections."""

    @abstractmethod
    def exists(self, collection: str) -> bool:
        """Whether the collection is stored."""

    @abstractmethod
    def settings_problem(self, collection: str, dims: int) -> str | None:
        """Why an existing collection can't hold vectors of this size compared by cosine; None when it can."""

    @abstractmethod
    def create(self, collection: str, dims: int) -> None:
        """Creates a collection for vectors of this size, compared by cosine."""

    @abstractmethod
    def write(self, collection: str, chunks: list[dict], vectors: np.ndarray) -> None:
        """Stores the chunks; row i of vectors belongs to chunks[i]. A stored chunk with the same id is replaced
        completely. Returns when the chunks can be read.

        Raises:
            ValueError: chunks and vectors differ in length.
        """

    @abstractmethod
    def read(self, collection: str, ids: list[str]) -> dict[str, StoredChunk]:
        """The stored chunks with these ids, by id. An id that is not stored is left out."""

    @abstractmethod
    def chunks_of_items(self, collection: str, item_ids: list[str]) -> Iterator[tuple[str, str, str]]:
        """(chunk id, item_id, lang) of every stored chunk of these items."""

    @abstractmethod
    def delete(self, collection: str, ids: list[str]) -> None:
        """Deletes the chunks with these ids. Returns when they are gone."""

    def tidy(self, collection: str) -> None:
        """Called once after a run is written, for a database that must merge the small pieces it wrote. Search gives
        the same results before and after. Most databases do this on their own, so the default does nothing."""

    @abstractmethod
    def count(self, collection: str, filters: dict[str, Any] | None = None) -> int:
        """The exact number of stored chunks that match the filters (all chunks without filters)."""

    @abstractmethod
    def search(self, collection: str, query: Any, *, filters: dict[str, Any], min_score: float, items: int,
               chunks_per_item: int) -> list[tuple[str, list[Hit]]]:
        """The chunks closest to the query, grouped by item_id.

        Args:
            query: the question's vector, or another query that only this database understands.
            filters: see the class.
            min_score: the lowest cosine similarity to return. A database that measures distance (lower is closer)
                must convert it, and the scores it returns.
            items: most groups.
            chunks_per_item: most chunks in a group.

        Returns:
            (item_id, its chunks best first) per item; an item without a matching chunk is left out.
        """
