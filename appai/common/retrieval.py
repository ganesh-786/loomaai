"""Find the stored chunks closest in meaning to a question.

What: a Retriever turns a question into the best chunks, grouped by item (one video or PDF). DenseRetriever does it in
one Qdrant query: dense search, then a minimum score, grouped by item.
Why: callers (command line, app, RAG) depend on Retriever and ItemResult only, so another method can replace the dense
one without changing them.
How: imported by appai/cli/search_chunks.py. build_retriever() makes the default one.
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
from .embedding_profiles import Profile

# Cosine scores of different models can't be compared, so a cutoff belongs to one model. The e5-small value is
# provisional and a weak filter: its off-topic scores overlap its on-topic ones. See docs/retrieval.md.
MIN_SCORES = {"mpnet": 0.40, "e5-small": 0.80}


class RetrievalError(Exception):
    """The question can't be searched."""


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

    def search(self, question: str, filters: SearchFilters = SearchFilters()) -> list[ItemResult]:
        """Returns the best items, best first. Raises RetrievalError when the question can't be searched."""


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

    def search(self, question: str, filters: SearchFilters = SearchFilters()) -> list[ItemResult]:
        """See Retriever."""
        question = question.strip()
        if not question:
            raise RetrievalError("the question is empty")
        tokens = self._counter.full(question)
        if tokens > self._counter.max_tokens:  # mpnet would drop the rest silently
            raise RetrievalError(f"the question has {tokens} tokens, over the limit {self._counter.max_tokens}")
        if not self._client.collection_exists(self._collection):
            raise RetrievalError(f"collection {self._collection} doesn't exist; run appai.cli.index_chunks first")
        groups = self._client.query_points_groups(
            self._collection, query=self._embeddings.embed_query(question), group_by="item_id",
            limit=self._config.items, group_size=self._config.chunks_per_item,
            score_threshold=self._config.min_score, query_filter=build_filter(filters), with_payload=True).groups
        results = []
        for group in groups:
            chunks = [ChunkResult(hit.score, hit.payload["text"], hit.payload) for hit in group.hits]
            results.append(ItemResult(str(group.id), chunks[0].metadata.get("title"), chunks[0].score, chunks))
        return sorted(results, key=lambda item: item.score, reverse=True)


def build_retriever(client: QdrantClient, source_type: str, profile: Profile, model_dir: str,
                    min_score: float | None = None, **limits: int) -> Retriever:
    """Builds the default retriever for one kind of content.

    Args:
        client: Qdrant.
        source_type: "video" or "pdf".
        profile: the model that made the stored vectors.
        model_dir: folder with that model's pinned files.
        min_score: cutoff; None uses the model's own.
        limits: items, chunks_per_item.

    Raises:
        ValueError: a model file is not the pinned one, a limit is wrong, or the model has no cutoff and none is given.
        OSError: a model file is missing.
    """
    if min_score is None:
        min_score = MIN_SCORES.get(profile.name)
        if min_score is None:
            raise ValueError(f"no minimum score was measured for {profile.name}; give one")
    config = RetrievalConfig(min_score, **limits)
    embeddings = load_embeddings(profile, model_dir)
    counter = TokenCounter(os.path.join(model_dir, "tokenizer.json"), profile.max_tokens, profile.query_prefix)
    return DenseRetriever(client, collection_name(source_type, profile), embeddings, counter, config)
