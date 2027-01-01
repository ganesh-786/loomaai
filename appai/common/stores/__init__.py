"""The vector databases Looma's code can use, and how to pick one.

What: STORES names each database; store_class() imports one by name; open_store() connects to it; as_store() accepts a
Qdrant client too.
Why: a command switches database with --store, and the code behind it stays the same. A database's package is imported
only when that database is picked, so the Search page and the demos don't need the packages of the others.
How: to add a database, write its VectorStore class (base.py) in a new file here and add one line to STORES.
"""

from importlib import import_module

from qdrant_client import QdrantClient

from .base import Hit, StoredChunk, VectorStore
from .qdrant_store import QdrantStore

STORES = {"qdrant": (".qdrant_store", "QdrantStore")}  # name: (module in this folder, class)
DEFAULT_STORE = "qdrant"

__all__ = ["DEFAULT_STORE", "Hit", "STORES", "StoredChunk", "VectorStore", "as_store", "open_store", "store_class"]


def store_class(name: str) -> type[VectorStore]:
    """The class of the database called name in STORES.

    Raises:
        ImportError: the database's package is not installed.
    """
    module, class_name = STORES[name]
    return getattr(import_module(module, __name__), class_name)


def open_store(name: str, url: str, timeout: int) -> VectorStore:
    """Connects to the database called name in STORES, at url; timeout is in seconds."""
    return store_class(name).open(url, timeout)


def as_store(source: VectorStore | QdrantClient) -> VectorStore:
    """Returns a store unchanged and wraps a Qdrant client, so callers that hold a client (the Search page) work as
    they are."""
    return source if isinstance(source, VectorStore) else QdrantStore(source)
