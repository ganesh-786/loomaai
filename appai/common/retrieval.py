"""Find the stored chunks closest in meaning to a question.

What: a Retriever turns a question into the best chunks, grouped by item (one video or PDF). DenseRetriever does it in
one Qdrant query: dense search, then a minimum score, grouped by item.
Why: callers (command line, app, RAG) depend on Retriever and ItemResult only, so another method can replace the dense
one without changing them.
How: imported by appai/cli/search_chunks.py and the Search page. build_retriever() makes the default one;
ready_profiles() lists the models a search can use; stored_items() counts the videos or PDFs a collection holds.
Inputs: a QdrantClient with a collection of appai/cli/index_chunks.py, and the local folder of the same model.
Outputs: ItemResult objects, best first; an empty list when nothing reaches the minimum score.
Side effects: reads local files and Qdrant. Writes nothing.
"""

import os
from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from .chunk_embeddings import load_embeddings
from .chunk_index import collection_name
from .chunking import TokenCounter
from .embedding_profiles import PROFILES, Profile


class RetrievalError(Exception):
    """The question can't be searched."""


class NotIndexedError(RetrievalError):
    """Nothing of this kind has been stored yet."""


@dataclass(frozen=True)
class RetrievalConfig:
    """What to keep. min_score is a cosine score, not a percentage."""

    min_score: float
    items: int = 5             # most videos or PDFs
    chunks_per_item: int = 2   # most chunks of each

    def __post_init__(self):
        if not -1 <= self.min_score <= 1 or self.items < 1 or self.chunks_per_item < 1:
            raise ValueError("need min_score from -1 to 1, and items and chunks_per_item of at least 1")


@dataclass(frozen=True)
class SearchFilters:
    """Labels a chunk must have. None means any."""

    lang: str | None = None
    ch_id: str | None = None


@dataclass(frozen=True)
class ChunkResult:
    """One chunk. metadata is the whole stored chunk."""

    score: float
    text: str
    metadata: dict


@dataclass(frozen=True)
class ItemResult:
    """One video or PDF with its best chunks, best first."""

    item_id: str
    title: str | None
    score: float   # of its best chunk
    chunks: list[ChunkResult]


class Retriever(Protocol):
    """What callers may rely on."""

    def search(self, question: str, filters: SearchFilters = SearchFilters(),
               min_score: float | None = None, items: int | None = None) -> list[ItemResult]:
        """Returns the best items, best first. min_score and items override the config for this search only; None
        keeps it. Raises RetrievalError when the question can't be searched."""


def build_filter(filters: SearchFilters) -> models.Filter | None:
    """The Qdrant filter. Every filter is made here, so a new one (such as grade) is added in one place."""
    wanted = {"lang": filters.lang, "ch_id": filters.ch_id}
    must = [models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in wanted.items() if value is not None]
    return models.Filter(must=must) if must else None


class DenseRetriever:
    """Dense search with a minimum score, grouped by item."""

    def __init__(self, client: QdrantClient, collection: str, embeddings: Embeddings, counter: TokenCounter,
                 config: RetrievalConfig):
        """Args: the client, a collection, the model that made its vectors, that model's token counter, the config."""
        self._client, self._collection, self._embeddings = client, collection, embeddings
        self._counter, self._config = counter, config

    def search(self, question: str, filters: SearchFilters = SearchFilters(),
               min_score: float | None = None, items: int | None = None) -> list[ItemResult]:
        """See Retriever."""
        if min_score is None:
            min_score = self._config.min_score
        elif not -1 <= min_score <= 1:
            raise RetrievalError(f"min_score {min_score} is not from -1 to 1")
        if items is None:
            items = self._config.items
        elif items < 1:
            raise RetrievalError(f"items {items} is less than 1")
        question = question.strip()
        if not question:
            raise RetrievalError("the question is empty")
        tokens = self._counter.full(question)
        if tokens > self._counter.max_tokens:  # mpnet would drop the rest silently
            raise RetrievalError(f"the question has {tokens} tokens, over the limit {self._counter.max_tokens}")
        if not self._client.collection_exists(self._collection):
            raise NotIndexedError(f"collection {self._collection} doesn't exist; run appai.cli.index_chunks first")
        groups = self._client.query_points_groups(
            self._collection, query=self._embeddings.embed_query(question), group_by="item_id",
            limit=items, group_size=self._config.chunks_per_item,
            score_threshold=min_score, query_filter=build_filter(filters), with_payload=True).groups
        results = []
        for group in groups:
            chunks = [ChunkResult(hit.score, hit.payload["text"], hit.payload) for hit in group.hits]
            results.append(ItemResult(str(group.id), chunks[0].metadata.get("title"), chunks[0].score, chunks))
        return sorted(results, key=lambda item: item.score, reverse=True)


def build_retrievers(client: QdrantClient, source_types: tuple[str, ...], profile: Profile, model_dir: str,
                     min_score: float | None = None, **limits: int) -> dict[str, Retriever]:
    """Builds one retriever per kind of content. They share the model, so it is loaded once.

    Args:
        client: Qdrant.
        source_types: "video", "pdf" or both.
        profile: the model that made the stored vectors.
        model_dir: folder with that model's pinned files.
        min_score: cutoff; None uses the model's own.
        limits: items, chunks_per_item.

    Raises:
        ValueError: a model file is not the pinned one, a limit is wrong, or the model has no cutoff and none is given.
        OSError: a model file is missing.
    """
    if min_score is None:
        min_score = profile.min_score
        if min_score is None:
            raise ValueError(f"no minimum score was measured for {profile.name}; give one")
    config = RetrievalConfig(min_score, **limits)
    embeddings = load_embeddings(profile, model_dir)
    counter = TokenCounter(os.path.join(model_dir, "tokenizer.json"), profile.max_tokens, profile.query_prefix)
    return {kind: DenseRetriever(client, collection_name(kind, profile), embeddings, counter, config)
            for kind in source_types}


def build_retriever(client: QdrantClient, source_type: str, profile: Profile, model_dir: str,
                    min_score: float | None = None, **limits: int) -> Retriever:
    """Builds the retriever for one kind of content. See build_retrievers."""
    return build_retrievers(client, (source_type,), profile, model_dir, min_score, **limits)[source_type]


def ready_profiles(client: QdrantClient, models_dir: str, source_types: tuple[str, ...],
                   include_candidates: bool = False) -> list[Profile]:
    """The models a search can use, in PROFILES order.

    A model is ready when it has a cutoff, all its pinned files are in <models_dir>/<name>, and at least one of the
    kinds has its collection in Qdrant. The files are only checked to exist here; build_retrievers() checks their
    hashes when the model is loaded, so listing stays fast.

    Args:
        client: Qdrant.
        models_dir: folder with one folder per model.
        source_types: "video", "pdf" or both; one stored kind is enough.
        include_candidates: also list models under test, which have no measured cutoff (min_score None). Their caller
            must then give build_retrievers() a cutoff. Off by default, so only measured models are offered.

    Returns:
        The ready models, in PROFILES order.
    """
    stored = {collection.name for collection in client.get_collections().collections}
    return [profile for profile in PROFILES.values()
            if (profile.min_score is not None or include_candidates)
            and all(os.path.isfile(os.path.join(models_dir, profile.name, name)) for name in profile.files)
            and any(collection_name(kind, profile) in stored for kind in source_types)]


def stored_items(client: QdrantClient, source_type: str, profile: Profile) -> int | None:
    """Counts the videos or PDFs in the model's collection of this kind (an item in two languages counts twice).

    Every item's chunks are numbered from 1 with no gap (checked when they are embedded, chunk_embeddings.py), so
    counting the chunks numbered 1 counts the items, in one exact count query, without reading the payloads.

    Args:
        client: Qdrant.
        source_type: "video" or "pdf".
        profile: the model whose collection is counted.

    Returns:
        The number of items; None when the collection doesn't exist.

    Raises:
        qdrant_client.http.exceptions.ApiException: Qdrant can't be reached or refuses the query.
    """
    name = collection_name(source_type, profile)
    if not client.collection_exists(name):
        return None
    first_chunks = models.Filter(must=[models.FieldCondition(key="chunk_no", match=models.MatchValue(value=1))])
    return client.count(name, count_filter=first_chunks, exact=True).count
