"""Check chunks, embed them through LangChain's Embeddings interface, and check the vectors.

What: read_chunks() validates a chunking run, load_embeddings() returns the pinned model as a LangChain Embeddings,
check_vectors() validates its output, read_vectors() reads a finished run back.
Why: a wrong model, a wrong prefix, blank text or text over the token limit still gives a valid-looking vector, so each
is checked here and stops the run.
How: imported by appai/cli/embed_chunks.py. Search must use the same load_embeddings() for its queries.
Inputs: a chunking run folder (chunks.jsonl, report.json), a local model folder.
Outputs: chunks in file order and a float32 array with one unit-length row per chunk.
Side effects: reads local files. No network, no database.
"""

import hashlib
import json
import logging
import os
import uuid
from collections import defaultdict

import numpy as np
from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer

from .chunk_sources import PDF, VIDEO
from .chunking import PDF_CHUNKER, VIDEO_CHUNKER
from .chunking import SCHEMA as CHUNK_SCHEMA
from .chunking import TokenCounter
from .embedding_profiles import CLS, LAST, ONNX, OUTPUT, Profile, sha256_file, verify_model

logger = logging.getLogger(__name__)

VECTORS_SCHEMA = "looma.vectors/1"
CHUNKS_FILE, VECTORS_FILE, MANIFEST_FILE = "chunks.jsonl", "vectors.npy", "manifest.json"
UNIT_TOLERANCE = 1e-4  # float32 rounding is about 1e-7; mpnet and e5 both return unit vectors
LOG_EVERY = 500        # texts
# Chunks of an older chunker must not be mixed into an index of current ones.
CURRENT_CHUNKER = {PDF: PDF_CHUNKER, VIDEO: VIDEO_CHUNKER}


class EmbeddingError(Exception):
    """Chunks or vectors that must not reach the index."""


def _require(condition: bool, where: str, problem: str) -> None:
    if not condition:
        raise EmbeddingError(f"{where}: {problem}")


def parse_chunks(data: bytes) -> list[dict]:
    """Parses chunks.jsonl. Raises EmbeddingError naming the first bad line."""
    chunks = []
    for number, raw in enumerate(data.splitlines(), start=1):
        try:
            chunk = json.loads(raw.decode("utf-8"))
        except ValueError as error:
            raise EmbeddingError(f"line {number}: {error}") from error
        _require(isinstance(chunk, dict), f"line {number}", "not an object")
        chunks.append(chunk)
    _require(bool(chunks), CHUNKS_FILE, "no chunks")
    return chunks


def _check_chunk(chunk: dict, where: str, profile: Profile, counter: TokenCounter) -> None:
    _require(chunk.get("schema") == CHUNK_SCHEMA, where, f"schema {chunk.get('schema')!r}")
    _require(chunk.get("source_type") in (PDF, VIDEO), where, f"source_type {chunk.get('source_type')!r}")
    for key in ("text", "text_sha256", "chunk_id", "chunker", "item_id", "lang"):
        _require(isinstance(chunk.get(key), str), where, f"{key} is missing or not text")
    for key in ("chunk_no", "chunk_count", "n_tokens"):
        _require(type(chunk.get(key)) is int, where, f"{key} is missing or not a whole number")
    current = [CURRENT_CHUNKER[chunk["source_type"]], profile.name]
    _require(chunk["chunker"].split(":")[:2] == current, where,
             f"chunker {chunk['chunker']!r} is not the current {':'.join(current)}; chunk the input again")
    try:
        uuid.UUID(chunk["chunk_id"])  # the index needs UUIDs
    except ValueError:
        raise EmbeddingError(f"{where}: chunk_id {chunk['chunk_id']!r} is not a UUID") from None
    text = chunk["text"]
    _require(bool(text.strip()), where, "blank text")
    _require(hashlib.sha256(text.encode("utf-8")).hexdigest() == chunk["text_sha256"], where,
             "text does not match text_sha256")
    tokens = counter.full(text)
    _require(tokens == chunk["n_tokens"], where, f"n_tokens is {chunk['n_tokens']}, the tokenizer counts {tokens}")
    embedded = counter.with_prefix(profile.passage_prefix_for(chunk.get("title")), text)  # as embed_passages sends it
    _require(embedded <= profile.max_tokens, where, f"{embedded} tokens, over the limit {profile.max_tokens}")


def read_chunks(run_dir: str, profile: Profile, tokenizer_file: str) -> list[dict]:
    """Reads and checks a chunking run: complete, unchanged, one kind, made for this model.

    Args:
        run_dir: folder with chunks.jsonl and report.json.
        profile: the model that will embed the chunks.
        tokenizer_file: that model's tokenizer.json.

    Returns:
        The chunks, in file order, unchanged.

    Raises:
        EmbeddingError: a chunk can't be trusted.
        OSError: a file is missing.
    """
    with open(os.path.join(run_dir, "report.json"), encoding="utf-8") as handle:
        try:
            report = json.load(handle)
        except ValueError as error:
            raise EmbeddingError(f"report.json: {error}") from error
    _require(isinstance(report, dict), "report.json", "not an object")
    with open(os.path.join(run_dir, CHUNKS_FILE), "rb") as handle:
        data = handle.read()
    chunks = parse_chunks(data)
    _require(hashlib.sha256(data.rstrip(b"\n")).hexdigest() == report.get("content_sha256"), CHUNKS_FILE,
             "does not match content_sha256 in report.json")

    counter = TokenCounter(tokenizer_file, profile.max_tokens, profile.passage_prefix_for(None))  # as chunk.py counts
    items = defaultdict(list)
    for number, chunk in enumerate(chunks, start=1):
        _check_chunk(chunk, f"line {number}", profile, counter)
        items[chunk["item_id"], chunk["lang"]].append(chunk)
    kinds = sorted({chunk["source_type"] for chunk in chunks})
    _require(len(kinds) == 1, CHUNKS_FILE, f"holds {' and '.join(kinds)}; embed one kind per run")
    chunkers = sorted({chunk["chunker"] for chunk in chunks})
    _require(len(chunkers) == 1, CHUNKS_FILE, f"holds more than one chunker: {chunkers}")
    _require(len({chunk["chunk_id"] for chunk in chunks}) == len(chunks), CHUNKS_FILE, "a chunk_id occurs twice")
    for (item_id, lang), group in items.items():
        numbers = [chunk["chunk_no"] for chunk in group]
        complete = list(range(1, len(group) + 1))
        _require(numbers == complete and {chunk["chunk_count"] for chunk in group} == {len(group)},
                 f"{item_id}:{lang}", "chunk_no and chunk_count show a missing or repeated chunk")
    return chunks


def _empty_input(entry) -> np.ndarray:
    """An empty value for an input the text needs nothing from: a decoder's key/value cache (batch_size 1, no past
    tokens) or another modality's features (no image, video or audio tokens). Every named size is 0 but the batch."""
    shape = [dim if isinstance(dim, int) else 1 if dim == "batch_size" else 0 for dim in entry.shape]
    dtype = np.float16 if entry.type == "tensor(float16)" else np.float32
    return np.zeros(shape, dtype=dtype)


class OnnxEmbeddings(Embeddings):
    """A LangChain Embeddings over an ONNX model: the profile's pooling (the mean of the token vectors, the first
    token for CLS models such as bge-m3, the last token for decoders such as Qwen3, or the model's own
    `sentence_embedding` output), scaled to length 1.

    Each text is run on its own, so a vector never depends on its neighbors and needs no padding. On this model that
    was also faster than batches of 16 (2.9 s against 5.1 s for 109 chunks, dev machine).
    """

    def __init__(self, session, tokenizer: Tokenizer, profile: Profile):
        """Args: an onnxruntime InferenceSession, the model's tokenizer, and its profile."""
        tokenizer.no_truncation()  # text over the limit must be refused, not cut
        tokenizer.no_padding()
        self._session, self._tokenizer, self._profile = session, tokenizer, profile
        self._inputs = {entry.name for entry in session.get_inputs()}
        self._empty = {entry.name: _empty_input(entry) for entry in session.get_inputs()
                       if entry.name.startswith("past_key_values.") or entry.name.endswith("_features")}
        outputs = [entry.name for entry in session.get_outputs()]
        if profile.pooling == OUTPUT:
            _require("sentence_embedding" in outputs, profile.name, "the model has no sentence_embedding output")
            self._output = "sentence_embedding"
        else:
            # One vector per token: the first output for every encoder pinned so far (checked 2026-12-02), and
            # last_hidden_state for a decoder (it has a key/value cache input), whose other outputs are that cache.
            decoder = any(name.startswith("past_key_values.") for name in self._inputs)
            self._output = "last_hidden_state" if decoder else outputs[0]

    def _embed(self, prefix: str, text: str) -> list[float]:
        _require(bool(text.strip()), "embedding", "blank text")
        ids = np.array([self._tokenizer.encode(prefix + text.replace("\n", " ")).ids], dtype=np.int64)
        tokens = ids.shape[1]
        _require(tokens <= self._profile.max_tokens, "embedding",
                 f"{tokens} tokens, over the limit {self._profile.max_tokens}")
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids),
                "position_ids": np.arange(tokens, dtype=np.int64)[None, :], **self._empty}
        output = self._session.run([self._output],
                                   {name: value for name, value in feed.items() if name in self._inputs})[0]
        pooling = self._profile.pooling
        pooled = (output[0] if pooling == OUTPUT else output[0][0] if pooling == CLS
                  else output[0][-1] if pooling == LAST else output[0].mean(axis=0))
        length = np.linalg.norm(pooled)
        _require(bool(np.isfinite(length)) and length > 0, "embedding", "the model returned a zero or non-finite vector")
        return (pooled / length).astype(np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeds passages that have no title. Raises EmbeddingError for blank text or text over the limit."""
        return self.embed_titled([(None, text) for text in texts])

    def embed_titled(self, passages: list[tuple[str | None, str]]) -> list[list[float]]:
        """Embeds (title, text) passages; the title fills the profile's TITLE slot. Raises EmbeddingError like above."""
        vectors = []
        for number, (title, text) in enumerate(passages, start=1):
            vectors.append(self._embed(self._profile.passage_prefix_for(title), text))
            if number % LOG_EVERY == 0:
                logger.info("embedded %d of %d", number, len(passages))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embeds a search query. Raises EmbeddingError for blank text or text over the limit."""
        return self._embed(self._profile.query_prefix, text)


def open_session(path: str, threads: int):
    """Opens an ONNX model on the CPU. Imported here so that other models work without onnxruntime."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def embed_passages(model: Embeddings, chunks: list[dict]) -> list[list[float]]:
    """Embeds chunks in order. An ONNX model gets each chunk's title too (used when its profile's prefix has TITLE)."""
    if isinstance(model, OnnxEmbeddings):
        return model.embed_titled([(chunk.get("title"), chunk["text"]) for chunk in chunks])
    return model.embed_documents([chunk["text"] for chunk in chunks])


def load_embeddings(profile: Profile, model_dir: str, threads: int = 4) -> Embeddings:
    """Checks the model files and returns the model.

    Raises:
        ValueError: a file is not the pinned one.
        OSError: a file is missing.
        ImportError: the runtime is not installed.
    """
    verify_model(profile, model_dir)
    if profile.runtime == ONNX:
        tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        return OnnxEmbeddings(open_session(os.path.join(model_dir, profile.model_file), threads), tokenizer, profile)
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    torch.set_num_threads(threads)
    return HuggingFaceEmbeddings(
        model_name=model_dir, model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 1, "prompt": profile.passage_prefix},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": profile.query_prefix})


def check_vectors(vectors: list[list[float]], count: int, profile: Profile) -> np.ndarray:
    """Returns the vectors as a float32 array, after checking shape, finite values and length 1.

    Raises:
        EmbeddingError: a check failed.
    """
    try:
        array = np.array(vectors, dtype="<f4")
    except ValueError as error:
        raise EmbeddingError(f"vectors differ in size: {error}") from error
    _require(array.shape == (count, profile.dims), "vectors", f"shape {array.shape}, expected {(count, profile.dims)}")
    _require(bool(np.isfinite(array).all()), "vectors", "a value is not finite")
    worst = float(np.abs(np.linalg.norm(array, axis=1) - 1).max())
    _require(worst <= UNIT_TOLERANCE, "vectors", f"a length differs from 1 by {worst:.2g}")
    return array


def read_vectors(run_dir: str) -> tuple[list[dict], np.ndarray]:
    """Reads a finished embedding run: row i of the array belongs to chunk i.

    Raises:
        EmbeddingError: a file differs from what the manifest recorded.
        OSError: a file is missing.
    """
    with open(os.path.join(run_dir, MANIFEST_FILE), encoding="utf-8") as handle:
        manifest = json.load(handle)
    for name, expected in ((CHUNKS_FILE, manifest["chunks"]["sha256"]), (VECTORS_FILE, manifest["vectors"]["sha256"])):
        _require(sha256_file(os.path.join(run_dir, name)) == expected, name, "does not match the manifest")
    with open(os.path.join(run_dir, CHUNKS_FILE), "rb") as handle:
        chunks = parse_chunks(handle.read())
    vectors = np.load(os.path.join(run_dir, VECTORS_FILE), allow_pickle=False)
    _require(len(chunks) == len(vectors) == manifest["count"], run_dir, "counts differ")
    return chunks, vectors
