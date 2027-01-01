"""The vector databases Looma's code can use, and how to pick one.

What: STORES names each database; store_class() imports one by name; open_store() connects to it; as_store() accepts a
Qdrant client too.
Why: a command switches database with --store, and the code behind it stays the same. A database's package is imported
only when that database is picked, so the Search page and the demos don't need the packages of the others.
How: to add a database, write its VectorStore class (base.py) in a new file here and add one line to STORES.
Zvec, LanceDB and SQLite are here to be compared with Qdrant (docs/vector-stores.md). Their packages are only needed
when one of them is opened.
"""

from importlib import import_module

from qdrant_client import QdrantClient

from .base import Hit, StoredChunk, VectorStore
from .qdrant_store import QdrantStore

STORES = {  # name: (module in this folder, class)
    "qdrant": (".qdrant_store", "QdrantStore"),
    "zvec": (".zvec_store", "ZvecStore"),
    "lancedb": (".lancedb_store", "LanceDbStore"),
    "sqlite-vec": (".sqlite_store", "SqliteVecStore"),
}
DEFAULT_STORE = "qdrant"

__all__ = ["DEFAULT_STORE", "Hit", "STORES", "StoredChunk", "VectorStore", "as_store", "open_store", "store_class"]


def store_class(name: str) -> type[VectorStore]:
    """The class of the database called name in STORES.

    Raises:
        ImportError: the database's package is not installed. The databases under test raise it later, as a ValueError
            of open_store().
    """
    module, class_name = STORES[name]
    return getattr(import_module(module, __name__), class_name)


def open_store(name: str, url: str, timeout: int) -> VectorStore:
    """Opens the database called name in STORES, at url (an address or a folder); timeout is in seconds.

    Raises:
        ValueError: its package is not installed, or url is not what it needs.
    """
    return store_class(name).open(url, timeout)


def as_store(source: VectorStore | QdrantClient) -> VectorStore:
    """Returns a store unchanged and wraps a Qdrant client, so callers that hold a client (the Search page) work as
    they are."""
    return source if isinstance(source, VectorStore) else QdrantStore(source)
