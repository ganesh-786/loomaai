"""Find the stored chunks closest in meaning to a question.

What: a Retriever turns a question into the best chunks, grouped by item (one video or PDF). DenseRetriever does it in
one Qdrant query: dense search, then a minimum score, grouped by item.
Why: callers (command line, app, RAG) depend on Retriever and ItemResult only, so another method can replace the dense
one without changing them.
How: imported by appai/cli/search_chunks.py and the Search page. build_retriever() makes the default one;
ready_profiles() lists the models a search can use; stored_items() counts the videos or PDFs a collection holds.
Where the question becomes a vector (SEARCH_INFERENCE, read by the caller with inference_mode()):
- local (default; laptop, Looma Box): the model's pinned files on this machine embed it. No network beyond Qdrant.
  The EmbeddingGemma 2 demo (feat/p5-20, appai/web_gemma/streamlit_app.py) also runs in local mode, against Qdrant
  Cloud, because Qdrant Cloud has no inference model for it.
- cloud (public demo, docs/deploy-public-demo.md): Qdrant Cloud Inference embeds it on the server, so this process
  needs no model files. The passages keep the vectors built locally; only the question is embedded in the cloud.
A deploy can limit the models offered to an allowlist (ready_profiles(allowed=...)), so a demo that shares a cluster
with another stays inside its own model's collections.
Inputs: a QdrantClient with a collection of appai/cli/index_chunks.py (copied as-is by appai/cli/publish_index.py
for the cloud), and, in local mode, the local folder of the same model.
Outputs: ItemResult objects, best first; an empty list when nothing reaches the minimum score.
Side effects: reads local files (local mode) and Qdrant. Writes nothing.
"""

import os
from collections.abc import Collection
from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from .chunk_embeddings import load_embeddings
from .chunk_index import collection_name
from .chunking import TokenCounter
from .embedding_profiles import PROFILES, Profile

LOCAL, CLOUD = "local", "cloud"  # SEARCH_INFERENCE values: where the question is embedded
# Cloud mode has no local tokenizer to count tokens, so it limits characters instead. Measured 2026-12-07 with the
# pinned e5-small tokenizer.json, "query: " and special tokens included: 500 characters of English gave 104 tokens,
# Devanagari 130, random ASCII symbols 434, random CJK 300, and 500 emoji 505 (the worst case found), all inside the
# model's 512-token window. The limit also bounds what one visitor can send to the cloud per search.
MAX_CLOUD_QUESTION_CHARS = 500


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


def inference_mode(value: str | None) -> str:
    """Reads a SEARCH_INFERENCE value: unset or empty means LOCAL.

    Raises:
        ValueError: any other value than local or cloud, so a typo fails at start instead of searching another way.
    """
    mode = (value or LOCAL).strip().lower()
    if mode not in (LOCAL, CLOUD):
        raise ValueError(f"SEARCH_INFERENCE must be {LOCAL} or {CLOUD}, not {value!r}")
    return mode


class QueryEncoder(Protocol):
    """Turns a question into what Qdrant's query takes: a vector (local) or a Document to embed (cloud)."""

    def check(self, question: str) -> None:
        """Raises RetrievalError when the question can't be embedded. Cheap: no model run, no request."""

    def encode(self, question: str) -> list[float] | models.Document:
        """Checks, then returns the query. Raises RetrievalError like check()."""


class LocalQueryEncoder:
    """The model's pinned files on this machine embed the question (laptop, Looma Box)."""

    def __init__(self, embeddings: Embeddings, counter: TokenCounter):
        """Args: the model that made the stored vectors, and that model's token counter."""
        self._embeddings, self._counter = embeddings, counter

    def check(self, question: str) -> None:
        """See QueryEncoder."""
        tokens = self._counter.full(question)
        if tokens > self._counter.max_tokens:  # mpnet would drop the rest silently
            raise RetrievalError(f"the question has {tokens} tokens, over the limit {self._counter.max_tokens}")

    def encode(self, question: str) -> list[float]:
        """See QueryEncoder."""
        self.check(question)
        return self._embeddings.embed_query(question)


class CloudQueryEncoder:
    """Qdrant Cloud Inference embeds the question on the server, with the model the profile names (public demo).

    The text sent is the one the local model embeds (OnnxEmbeddings in chunk_embeddings.py): the query prefix, then
    the question with newlines as spaces. Qdrant's documentation doesn't say that it adds e5's "query: " prefix, so
    it is added here; tests/integration/test_cloud_search.py (Q1) checks the result against the local model.
    """

    def __init__(self, profile: Profile):
        """Args: the model that made the stored vectors.

        Raises:
            ValueError: the profile has no cloud_model.
        """
        if not profile.cloud_model:
            raise ValueError(f"{profile.name} has no cloud model; search it with SEARCH_INFERENCE={LOCAL}")
        self._profile = profile

    def check(self, question: str) -> None:
        """See QueryEncoder."""
        if len(question) > MAX_CLOUD_QUESTION_CHARS:
            raise RetrievalError(f"the question has {len(question)} characters, over the limit "
                                 f"{MAX_CLOUD_QUESTION_CHARS}")

    def encode(self, question: str) -> models.Document:
        """See QueryEncoder."""
        self.check(question)
        return models.Document(text=self._profile.query_prefix + question.replace("\n", " "),
                               model=self._profile.cloud_model)


class DenseRetriever:
    """Dense search with a minimum score, grouped by item."""

    def __init__(self, client: QdrantClient, collection: str, encoder: QueryEncoder, config: RetrievalConfig):
        """Args: the client, a collection, the encoder of the model that made its vectors, the config."""
        self._client, self._collection, self._encoder, self._config = client, collection, encoder, config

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
        self._encoder.check(question)  # before any request, as before the encoders existed
        if not self._client.collection_exists(self._collection):
            raise NotIndexedError(f"collection {self._collection} doesn't exist; run appai.cli.index_chunks first")
        groups = self._client.query_points_groups(
            self._collection, query=self._encoder.encode(question), group_by="item_id",
            limit=items, group_size=self._config.chunks_per_item,
            score_threshold=min_score, query_filter=build_filter(filters), with_payload=True).groups
        results = []
        for group in groups:
            chunks = [ChunkResult(hit.score, hit.payload["text"], hit.payload) for hit in group.hits]
            results.append(ItemResult(str(group.id), chunks[0].metadata.get("title"), chunks[0].score, chunks))
        return sorted(results, key=lambda item: item.score, reverse=True)


def build_retrievers(client: QdrantClient, source_types: tuple[str, ...], profile: Profile, model_dir: str | None,
                     min_score: float | None = None, *, inference: str = LOCAL,
                     **limits: int) -> dict[str, Retriever]:
    """Builds one retriever per kind of content. They share the model, so it is loaded once.

    Args:
        client: Qdrant. In cloud mode it must be made with cloud_inference=True (qdrant-client 1.15 or later).
        source_types: "video", "pdf" or both.
        profile: the model that made the stored vectors.
        model_dir: folder with that model's pinned files. Not read in cloud mode (may be None).
        min_score: cutoff; None uses the model's own.
        inference: LOCAL (default) or CLOUD, see the module docstring.
        limits: items, chunks_per_item.

    Raises:
        ValueError: a model file is not the pinned one, a limit is wrong, the model has no cutoff and none is given,
            the inference value is unknown, or cloud mode is asked for a model without a cloud_model.
        OSError: a model file is missing (local mode).
    """
    mode = inference_mode(inference)
    if min_score is None:
        min_score = profile.min_score
        if min_score is None:
            raise ValueError(f"no minimum score was measured for {profile.name}; give one")
    config = RetrievalConfig(min_score, **limits)
    if mode == CLOUD:
        encoder: QueryEncoder = CloudQueryEncoder(profile)
    else:
        counter = TokenCounter(os.path.join(model_dir, "tokenizer.json"), profile.max_tokens, profile.query_prefix)
        encoder = LocalQueryEncoder(load_embeddings(profile, model_dir), counter)
    return {kind: DenseRetriever(client, collection_name(kind, profile), encoder, config) for kind in source_types}


def build_retriever(client: QdrantClient, source_type: str, profile: Profile, model_dir: str,
                    min_score: float | None = None, **limits: int) -> Retriever:
    """Builds the retriever for one kind of content. See build_retrievers."""
    return build_retrievers(client, (source_type,), profile, model_dir, min_score, **limits)[source_type]


def ready_profiles(client: QdrantClient, models_dir: str | None, source_types: tuple[str, ...],
                   include_candidates: bool = False, inference: str = LOCAL,
                   allowed: Collection[str] | None = None) -> list[Profile]:
    """The models a search can use, in PROFILES order.

    A model is ready when it has a cutoff, all its pinned files are in <models_dir>/<name>, and at least one of the
    kinds has its collection in Qdrant. The files are only checked to exist here; build_retrievers() checks their
    hashes when the model is loaded, so listing stays fast. In cloud mode no file is needed, but the model must have
    a cloud_model and a measured cutoff: candidates are never offered there. With an allowlist, a model outside it is
    never offered, whatever else is ready: the search then only ever names that model's collections.

    Args:
        client: Qdrant.
        models_dir: folder with one folder per model. Not read in cloud mode (may be None).
        source_types: "video", "pdf" or both; one stored kind is enough.
        include_candidates: also list models under test, which have no measured cutoff (min_score None). Their caller
            must then give build_retrievers() a cutoff. Off by default, so only measured models are offered.
        inference: LOCAL (default) or CLOUD.
        allowed: names of the only models that may be offered; None (default) allows every model.

    Returns:
        The ready models, in PROFILES order.

    Raises:
        ValueError: the inference value is unknown, or the allowlist is empty or names a model PROFILES doesn't know
            (checked before Qdrant is asked, so a typo is reported as a typo, not as "no model is ready").
    """
    mode = inference_mode(inference)
    if allowed is not None:
        unknown = sorted(set(allowed) - set(PROFILES))
        if not allowed or unknown:
            raise ValueError(f"the allowed models must be known model names; unknown: {', '.join(unknown) or '-'}"
                             f"{'' if allowed else ' (the list is empty)'}")
    stored = {collection.name for collection in client.get_collections().collections}

    def usable(profile: Profile) -> bool:
        if allowed is not None and profile.name not in allowed:
            return False
        if mode == CLOUD:
            return bool(profile.cloud_model) and profile.min_score is not None
        return (profile.min_score is not None or include_candidates) and all(
            os.path.isfile(os.path.join(models_dir, profile.name, name)) for name in profile.files)

    return [profile for profile in PROFILES.values()
            if usable(profile) and any(collection_name(kind, profile) in stored for kind in source_types)]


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
