"""The vector databases Looma's code can use, and how to pick one.

What: STORES names each database; open_store() connects to one by name; as_store() accepts a Qdrant client too.
Why: a command switches database with --store, and the code behind it stays the same.
How: to add a database, write its VectorStore class (base.py) in a new file here and add one line to STORES.
"""

from qdrant_client import QdrantClient

from .base import Hit, StoredChunk, VectorStore
from .qdrant_store import QdrantStore

STORES: dict[str, type[VectorStore]] = {"qdrant": QdrantStore}
DEFAULT_STORE = "qdrant"

__all__ = ["DEFAULT_STORE", "Hit", "STORES", "StoredChunk", "VectorStore", "as_store", "open_store"]


def open_store(name: str, url: str, timeout: int) -> VectorStore:
    """Connects to the database called name in STORES, at url; timeout is in seconds."""
    return STORES[name].open(url, timeout)


def as_store(source: VectorStore | QdrantClient) -> VectorStore:
    """Returns a store unchanged and wraps a Qdrant client, so callers that hold a client (the Search page) work as
    they are."""
    return source if isinstance(source, VectorStore) else QdrantStore(source)
