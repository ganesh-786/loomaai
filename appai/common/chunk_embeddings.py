"""Check chunks, embed them through LangChain's Embeddings interface, and check the vectors.

What: read_chunks() validates a chunking run, load_embeddings() returns the pinned model as a LangChain Embeddings (an
ONNX model, a static model2vec model, or a sentence-transformers model), embed_chunks() embeds the chosen text of each
chunk (embedding_inputs.py), check_vectors() validates the output, read_vectors() reads a finished run back.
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

from .chunk_sources import PDF, RESOURCE, VIDEO
from .chunking import PDF_CHUNKER, RESOURCE_CHUNKER, VIDEO_CHUNKER
from .chunking import SCHEMA as CHUNK_SCHEMA
from .chunking import TokenCounter
from .embedding_inputs import TEXT, embedding_text, passage
from .embedding_profiles import CLS, ONNX, SENTENCE, STATIC, Profile, sha256_file, verify_model

logger = logging.getLogger(__name__)

VECTORS_SCHEMA = "looma.vectors/1"
CHUNKS_FILE, VECTORS_FILE, MANIFEST_FILE = "chunks.jsonl", "vectors.npy", "manifest.json"
UNIT_TOLERANCE = 1e-4  # float32 rounding is about 1e-7; mpnet and e5 both return unit vectors
LOG_EVERY = 500        # texts
# Chunks of an older chunker must not be mixed into an index of current ones.
CURRENT_CHUNKER = {PDF: PDF_CHUNKER, VIDEO: VIDEO_CHUNKER, RESOURCE: RESOURCE_CHUNKER}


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


def _check_chunk(chunk: dict, where: str, profile: Profile, counter: TokenCounter, cut_for: str, variant: str) -> int:
    """Checks one chunk; returns its tokens for this model. `counter` adds no prefix; `cut_for` is the model whose
    counter cut the chunks."""
    _require(chunk.get("schema") == CHUNK_SCHEMA, where, f"schema {chunk.get('schema')!r}")
    _require(chunk.get("source_type") in CURRENT_CHUNKER, where, f"source_type {chunk.get('source_type')!r}")
    for key in ("text", "text_sha256", "chunk_id", "chunker", "item_id", "lang"):
        _require(isinstance(chunk.get(key), str), where, f"{key} is missing or not text")
    for key in ("chunk_no", "chunk_count", "n_tokens"):
        _require(type(chunk.get(key)) is int, where, f"{key} is missing or not a whole number")
    current = [CURRENT_CHUNKER[chunk["source_type"]], cut_for]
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
    tokens = counter.full(profile.passage_prefix + text)
    # In a set shared with another model, n_tokens is that model's count.
    _require(cut_for != profile.name or tokens == chunk["n_tokens"], where,
             f"n_tokens is {chunk['n_tokens']}, the tokenizer counts {tokens}")
    _require(tokens <= profile.max_tokens, where, f"{tokens} tokens, over the limit {profile.max_tokens}")
    if "context" in chunk:
        context = chunk["context"]
        _require(isinstance(context, str) and bool(context.strip()), where, "blank context")
        _require(variant == TEXT, where, f"it already has a context header; the {variant!r} text would add a second one")
        with_context = counter.full(profile.passage_prefix + embedding_text(chunk))
        _require(with_context <= profile.max_tokens, where,
                 f"{with_context} tokens with its context, over the limit {profile.max_tokens}")
    elif variant != TEXT:
        with_header = counter.full("".join(passage(chunk, variant, profile)))
        _require(with_header <= profile.max_tokens, where,
                 f"{with_header} tokens with its header, over the limit {profile.max_tokens}")
    return tokens


def _shared_fit(report: dict, profile: Profile, tokenizer_file: str) -> dict | None:
    """The report's measurement of a shared set for this model (chunk.py --also-fits), or None if it has none.

    Raises:
        EmbeddingError: it was measured with another tokenizer or limit, so it says nothing about this model.
    """
    fit = (report.get("also_fits") or {}).get(profile.name)
    if fit is None:
        return None
    _require(fit.get("tokenizer_sha256") == sha256_file(tokenizer_file), "report.json",
             f"also_fits was measured with another tokenizer than {profile.name}'s; chunk the input again")
    _require(fit.get("max_tokens") == profile.max_tokens, "report.json",
             f"also_fits was measured for a limit of {fit.get('max_tokens')}, not {profile.max_tokens}")
    return fit


def read_chunks(run_dir: str, profile: Profile, tokenizer_file: str, variant: str = TEXT) -> list[dict]:
    """Reads and checks a chunking run: complete, unchanged, one kind, and cut or measured for this model.

    Args:
        run_dir: folder with chunks.jsonl and report.json.
        profile: the model that will embed the chunks.
        tokenizer_file: that model's tokenizer.json.
        variant: the text that will be embedded (embedding_inputs.py); it must fit the model too.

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

    fit = _shared_fit(report, profile, tokenizer_file)
    cut_for = profile.name if fit is None else (report.get("config") or {}).get("profile")
    counter = TokenCounter(tokenizer_file, profile.max_tokens)
    items, largest = defaultdict(list), 0
    for number, chunk in enumerate(chunks, start=1):
        largest = max(largest, _check_chunk(chunk, f"line {number}", profile, counter, cut_for, variant))
        items[chunk["item_id"], chunk["lang"]].append(chunk)
    _require(fit is None or largest == fit.get("largest"), "report.json",
             f"the largest chunk has {largest} tokens for {profile.name}, also_fits says {(fit or {}).get('largest')}")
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


class OnnxEmbeddings(Embeddings):
    """A LangChain Embeddings over an ONNX model: the profile's pooling of the token vectors (their mean, the first
    token for CLS models such as bge-m3, or the model's own "sentence_embedding" output), scaled to length 1.

    Each text is run on its own, so a vector never depends on its neighbors and needs no padding. On this model that
    was also faster than batches of 16 (2.9 s against 5.1 s for 109 chunks, dev machine).
    """

    def __init__(self, session, tokenizer: Tokenizer, profile: Profile):
        """Args: an onnxruntime InferenceSession, the model's tokenizer, and its profile."""
        tokenizer.no_truncation()  # text over the limit must be refused, not cut
        tokenizer.no_padding()
        self._session, self._tokenizer, self._profile = session, tokenizer, profile
        self._inputs = {entry.name for entry in session.get_inputs()}
        # Text-only calls to a multimodal graph (EmbeddingGemma 2: image, video and audio features) feed zero rows.
        self._empty_media = {entry.name: np.zeros((0, entry.shape[-1]), dtype=np.float32)
                             for entry in session.get_inputs() if entry.name.endswith("_features")}

    def _embed(self, prefix: str, text: str) -> list[float]:
        _require(bool(text.strip()), "embedding", "blank text")
        ids = np.array([self._tokenizer.encode(prefix + text.replace("\n", " ")).ids], dtype=np.int64)
        tokens = ids.shape[1]
        _require(tokens <= self._profile.max_tokens, "embedding",
                 f"{tokens} tokens, over the limit {self._profile.max_tokens}")
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        feed = {name: value for name, value in feed.items() if name in self._inputs} | self._empty_media
        if self._profile.pooling == SENTENCE:
            pooled = self._session.run([SENTENCE], feed)[0][0]
        else:
            # The first output holds one vector per token for the mean and CLS models (checked 2026-12-02).
            hidden = self._session.run(None, feed)[0]
            pooled = hidden[0][0] if self._profile.pooling == CLS else hidden[0].mean(axis=0)
        length = np.linalg.norm(pooled)
        _require(bool(np.isfinite(length)) and length > 0, "embedding", "the model returned a zero or non-finite vector")
        return (pooled / length).astype(np.float32).tolist()

    def embed_passages(self, passages: list[tuple[str, str]]) -> list[list[float]]:
        """Embeds (prefix, text) pairs, for a model whose prefix holds each passage's title. Raises EmbeddingError for
        blank text or text over the limit."""
        vectors = []
        for number, (prefix, text) in enumerate(passages, start=1):
            vectors.append(self._embed(prefix, text))
            if number % LOG_EVERY == 0:
                logger.info("embedded %d of %d", number, len(passages))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeds passages. Raises EmbeddingError for blank text or text over the limit."""
        return self.embed_passages([(self._profile.passage_prefix, text) for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embeds a search query. Raises EmbeddingError for blank text or text over the limit."""
        return self._embed(self._profile.query_prefix, text)


def unknown_token_id(tokenizer: Tokenizer) -> int | None:
    """The id of the tokenizer's unknown token, or None if it has none.

    Unigram tokenizers (potion's) name it by id ("unk_id"); WordLevel, WordPiece and BPE name it by text ("unk_token").
    """
    model = json.loads(tokenizer.to_str())["model"]
    if model.get("unk_id") is not None:
        return model["unk_id"]
    return tokenizer.token_to_id(model["unk_token"]) if model.get("unk_token") else None


def read_static_matrix(path: str, profile: Profile, vocab_size: int) -> np.ndarray:
    """Maps a model2vec model.safetensors (one int8 tensor "embeddings") without loading it into memory.

    The file is read through np.memmap, so only the rows a text uses are paged in: on the Box the 128 MB matrix then
    costs memory per token used, not up front. The safetensors layout is an 8-byte header length, a JSON header and the
    raw data; reading it directly avoids a dependency.

    Args:
        path: the model.safetensors file.
        profile: the model's profile; its dims must match the matrix.
        vocab_size: the tokenizer's vocabulary size; the matrix must have one row per token id.

    Returns:
        A read-only int8 array of shape (vocab_size, profile.dims).

    Raises:
        ValueError: the file is not one int8 matrix of that shape.
    """
    with open(path, "rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_size))
    tensor = header.get("embeddings") or {}
    if tensor.get("dtype") != "I8":
        raise ValueError(f"{path}: tensor 'embeddings' is {tensor.get('dtype')}, expected I8")
    rows, dims = tensor["shape"]
    if dims != profile.dims:
        raise ValueError(f"{path}: {dims} dims, the profile {profile.name} has {profile.dims}")
    if rows != vocab_size:
        raise ValueError(f"{path}: {rows} rows, the tokenizer has {vocab_size} token ids")
    start, end = tensor["data_offsets"]
    if end - start != rows * dims:
        raise ValueError(f"{path}: {end - start} bytes of data, expected {rows * dims}")
    return np.memmap(path, dtype=np.int8, mode="r", offset=8 + header_size + start, shape=(rows, dims))


class StaticEmbeddings(Embeddings):
    """A LangChain Embeddings over a static model2vec model (potion): the mean of the text's token rows, scaled to
    length 1, as model2vec's StaticModel.encode computes it.

    Like model2vec: no special tokens, unknown tokens dropped. Unlike it: text over the limit is refused, not cut, so
    a chunk is never embedded only in part (the ONNX models do the same). Newlines become spaces, as for ONNX models.
    """

    def __init__(self, matrix: np.ndarray, tokenizer: Tokenizer, profile: Profile):
        """Args: the int8 matrix (one row per token id), the model's tokenizer, and its profile."""
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self._matrix, self._tokenizer, self._profile = matrix, tokenizer, profile
        self._unknown = unknown_token_id(tokenizer)

    def _embed(self, prefix: str, text: str) -> list[float]:
        _require(bool(text.strip()), "embedding", "blank text")
        ids = self._tokenizer.encode(prefix + text.replace("\n", " "), add_special_tokens=False).ids
        _require(len(ids) <= self._profile.max_tokens, "embedding",
                 f"{len(ids)} tokens, over the limit {self._profile.max_tokens}")
        known = [token for token in ids if token != self._unknown]
        _require(bool(known), "embedding", "no known token in the text")
        pooled = self._matrix[known].astype(np.float32).mean(axis=0)
        length = np.linalg.norm(pooled)
        _require(bool(np.isfinite(length)) and length > 0, "embedding", "the model returned a zero or non-finite vector")
        return (pooled / length).astype(np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeds passages. Raises EmbeddingError for blank text, text over the limit or text of no known token."""
        return [self._embed(self._profile.passage_prefix, text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embeds a search query. Raises EmbeddingError as embed_documents does."""
        return self._embed(self._profile.query_prefix, text)


def open_session(path: str, threads: int):
    """Opens an ONNX model on the CPU. Imported here so that other models work without onnxruntime."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def load_embeddings(profile: Profile, model_dir: str, threads: int = 4) -> Embeddings:
    """Checks the model files and returns the model.

    Raises:
        ValueError: a file is not the pinned one.
        OSError: a file is missing.
        ImportError: the runtime is not installed.
    """
    verify_model(profile, model_dir)
    if profile.runtime in (ONNX, STATIC):
        tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        model_path = os.path.join(model_dir, profile.model_file)
        if profile.runtime == STATIC:  # threads unused: one row lookup and a mean per text
            matrix = read_static_matrix(model_path, profile, tokenizer.get_vocab_size(with_added_tokens=True))
            return StaticEmbeddings(matrix, tokenizer, profile)
        return OnnxEmbeddings(open_session(model_path, threads), tokenizer, profile)
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    torch.set_num_threads(threads)
    return HuggingFaceEmbeddings(
        model_name=model_dir, model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 1, "prompt": profile.passage_prefix},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": profile.query_prefix})


def embed_chunks(model: Embeddings, chunks: list[dict], profile: Profile, variant: str = TEXT) -> list[list[float]]:
    """Embeds the chosen text of each chunk (embedding_inputs.py), in order.

    Raises:
        EmbeddingError: a text is blank or over the limit.
        ValueError: the variant is unknown, or a chunk already has a context header.
    """
    passages = [passage(chunk, variant, profile) for chunk in chunks]
    if profile.title_prefix:  # ONNX only (Profile checks it): each passage has its own prefix
        return model.embed_passages(passages)
    return model.embed_documents([text for _, text in passages])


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
