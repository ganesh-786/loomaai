"""Split extracted text into chunks that fit the embedding model, by rules that depend on the kind of content.

What: a LangChain chain that routes each item to the PDF, video or resource chunker and returns LangChain
Documents with Looma metadata, page provenance and a stable id.
Why: the prototype embeds a whole document as one vector, and the model silently drops everything past its token
limit. Pages also end mid-sentence (19 of 44 pilot pages), so pages can't be chunked one by one.
How: imported by appai/cli/chunk.py. LangChain's RecursiveCharacterTextSplitter does the splitting and the overlap;
    this module joins the pages of a sentence that crosses a page end, and works out each chunk's pages. LangChain's
    add_start_index is not used for that: it subtracts an overlap in tokens from a position in characters, so with
    langchain-text-splitters 0.3.8 it returned -1 for 25-39% of 200/50 chunks (docs/chunk-index-pipeline.md).
Inputs: SourceItem objects (chunk_sources.py) and the embedding model's tokenizer.json (local file).
Outputs: Documents, schema looma.chunk/1 in metadata. PDF chunks also carry grades, subjects, duplicate_group and
    validation_flags from the page records (Phase 2 Req 1, 2026-12-24), and the page's tidied metadata: titles,
    main_subject, topics, book, chapter number and content source (2026-12-28). Video chunks don't have them yet.
    A PDF chunk with table rows but not their column names has the names in table_header, never in its text.
Side effects: reads the tokenizer file. No network, no database.
"""

import hashlib
import re
import uuid
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tokenizers import Tokenizer

from .chunk_sources import PDF, RESOURCE, VIDEO, SourceItem
from .page_metadata import item_grade, normalize_ch_ids
from .table_headers import POSITION_UNKNOWN, missing_header

SCHEMA = "looma.chunk/1"
# Change a name when its splitting changes: it is part of every id.
PDF_CHUNKER, VIDEO_CHUNKER, RESOURCE_CHUNKER = "pdf-v2", "video-v2", "resource-v1"
ID_NAMESPACE = uuid.UUID("6f1c2f0a-2f6b-5c0e-9a51-0d6b7a1f5c11")

TERMINAL = re.compile(r"""[.!?।:]["'”’)\]]*$""")
# Where LangChain may cut PDF text. Lookbehinds must have a fixed width, hence one per abbreviation and length.
_PARAGRAPH = r"\n\s*\n\s*"
_LIST_ITEM = r"\n(?=\s*(?:[ivxIVX]+[.)]|\d+[.)]|[a-zA-Z][.)]|[•\-–])\s)"
_NOT_ABBREVIATION = "".join(rf"(?<!\b{word}\.)" for word in (
    "Dr", "Mr", "Mrs", "Ms", "St", "Fig", "No", "vs", "etc", r"e\.g", r"i\.e", "[A-Z]"))
_NOT_ENUMERATOR = "".join(rf"(?<!(?m:^){mark}\.)" for mark in (
    r"\d", r"\d\d", "[a-zA-Z]", "[ivxIVX]{2}", "[ivxIVX]{3}", "[ivxIVX]{4}"))
_SENTENCE = (r"""(?:(?<=[.!?।])|(?<=[.!?।]["'”’)\]]))""" + _NOT_ABBREVIATION + _NOT_ENUMERATOR + r"\s+(?![a-z\s])")
# One pattern, not three separators: LangChain would otherwise pack each paragraph on its own and leave short chunks.
PDF_BREAK = f"{_PARAGRAPH}|{_LIST_ITEM}|{_SENTENCE}"
# Tried in order. Only a piece over the target reaches the next one: line, then word, then character.
PDF_SEPARATORS = [PDF_BREAK, r"\n", " ", ""]
VIDEO_SEPARATORS = [r"\n", " ", ""]   # the caption step writes a sentence or cue per line
# Running text is cut like a PDF page. A quiz or game has a question with its answer on each line, so it is cut only
# at line ends: a sentence cut would put "... unit of force is?" and "Newton" in different chunks.
RESOURCE_SEPARATORS = {"wiki": PDF_SEPARATORS, "lesson": PDF_SEPARATORS, "worksheet": PDF_SEPARATORS,
                       "quiz": VIDEO_SEPARATORS, "game": VIDEO_SEPARATORS}


class ChunkError(Exception):
    """An item can't be chunked safely."""


class TokenCounter:
    """Counts tokens exactly as the embedding model will see them."""

    def __init__(self, tokenizer_file: str, max_tokens: int, prefix: str = ""):
        """Args: the model's tokenizer.json, its token limit, and the text put before each passage (e5)."""
        self._tokenizer = Tokenizer.from_file(tokenizer_file)
        # mpnet's tokenizer.json truncates and pads to 128; left on, every long text would count as 128.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self.max_tokens, self.prefix = max_tokens, prefix

    def _count(self, text: str, special: bool) -> int:
        # HuggingFaceEmbeddings replaces newlines with spaces before embedding; count the same text.
        return len(self._tokenizer.encode(text.replace("\n", " "), add_special_tokens=special).ids)

    def full(self, text: str) -> int:
        """Tokens of the passage as embedded: prefix, text and special tokens."""
        return self._count(self.prefix + text, True)

    def bare(self, text: str) -> int:
        """Tokens of the text alone."""
        return self._count(text, False)


@dataclass(frozen=True)
class ChunkConfig:
    """Chunk sizes in tokens, counted with prefix and special tokens. `model` names the tokenizer used."""

    model: str
    target: int = 200
    overlap: int = 50

    def check(self, counter: TokenCounter) -> None:
        """Raises ValueError when the sizes can't hold for this model."""
        room = self.target - counter.full("")
        if room < 1 or not 0 <= self.overlap < room:
            raise ValueError(f"need 0 <= overlap < target - {counter.full('')} (prefix and special tokens)")
        if self.target > counter.max_tokens:
            raise ValueError(f"target {self.target} is over the model limit {counter.max_tokens}")


@dataclass(frozen=True)
class Segment:
    """Text of consecutive pages that a sentence runs across. page_spans: (PDF page, start, end)."""

    text: str
    page_spans: list[tuple[int, int, int]]


def pdf_segments(rows: list[dict]) -> list[Segment]:
    """Joins a page to the one before only when the sentence goes on.

    A clean page end or a missing page number starts a new segment, so no chunk crosses either. An empty page is
    skipped, not listed.
    """
    segments: list[Segment] = []
    text, spans, previous = "", [], None
    for row in rows:
        number, page = row["source"]["pdf_page"], row["text"].strip()
        gap = previous is not None and number != previous + 1
        previous = number
        # A lowercase or Devanagari start after an unfinished line means the sentence goes on.
        goes_on = page and not TERMINAL.search(text) and (page[0].islower() or "ऀ" <= page[0] <= "ॿ")
        if text and (gap or page and not goes_on):
            segments.append(Segment(text, spans))
            text, spans = "", []
        if not page:
            continue
        if text:
            text += "\n"
        spans.append((number, len(text), len(text) + len(page)))
        text += page
    if text:
        segments.append(Segment(text, spans))
    return segments


def _split(text: str, separators: list[str], config: ChunkConfig, counter: TokenCounter) -> list[str]:
    """Splits text with LangChain. Whitespace is kept, so every chunk is an exact slice of the text.

    LangChain adds up the token counts of stripped pieces. That sum is exact for e5's tokenizer but too low for
    tokenizers that make tokens of the whitespace between pieces (harrier, EmbeddingGemma 2: chunks of up to 349
    tokens for a 200 target on 2026-12-08). So every chunk is counted as the model will see it, and when one is over
    the target the whole text is split again with a smaller size, until all fit. Splitting it all again, not only
    the chunk over, keeps the chunks in order with their overlaps, which locate() relies on. When every chunk fits
    on the first pass, as for e5, the chunks are those of that pass, unchanged.
    """
    if counter.full(text) <= config.target:
        return [text]   # LangChain cuts a text with no separator in it by character, even when it fits
    first_size = size = config.target - counter.full("")
    while True:
        splitter = RecursiveCharacterTextSplitter(
            separators=separators, is_separator_regex=True, keep_separator="end", strip_whitespace=False,
            # The overlap shrinks with the size, so it keeps its share of each chunk.
            chunk_size=size, chunk_overlap=config.overlap * size // first_size,
            # LangChain adds up the sizes of the pieces. e5 counts the space after a piece as a token, but only alone.
            length_function=lambda piece: counter.bare(piece.strip()))
        chunks = splitter.split_text(text)
        largest = max(counter.full(chunk.strip()) for chunk in chunks)
        if largest <= config.target:
            return chunks
        # Shrink by the share the largest chunk is over; at least by one token, so the loop always ends.
        size = min(size - 1, size * config.target // largest)
        if size < 1:
            raise ChunkError(f"no chunk size fits the target {config.target}: a chunk still has {largest} tokens")


def locate(text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """Finds where each chunk, in order, sits in text.

    A chunk starts after the chunk before it starts, no later than where that one ends, and reaches further.

    Returns:
        (start, end) of each chunk.

    Raises:
        ChunkError: a chunk fits nowhere or in two places, or the chunks don't cover the text. A page is never guessed.
    """
    spans: list[tuple[int, int]] = []
    start, end = -1, 0
    for number, chunk in enumerate(chunks, start=1):
        found, position = [], text.find(chunk, start + 1)
        while 0 <= position <= end:
            if position + len(chunk) > end:
                found.append(position)
            position = text.find(chunk, position + 1)
        if len(found) != 1:
            raise ChunkError(f"split piece {number} fits {len(found)} places in the text, so its pages are unknown")
        start, end = found[0], found[0] + len(chunk)
        spans.append((start, end))
    if text[end:].strip():
        raise ChunkError("splitting lost the end of the text")
    return spans


def _chunk_pages(segment: Segment, chunks: list[str]) -> list[list[int]]:
    """The PDF pages each chunk of the segment came from."""
    if len(segment.page_spans) == 1:
        return [[segment.page_spans[0][0]] for _ in chunks]
    pages = []
    for chunk, (start, end) in zip(chunks, locate(segment.text, chunks)):
        start += len(chunk) - len(chunk.lstrip())   # whitespace at either end belongs to no page
        end -= len(chunk) - len(chunk.rstrip())
        pages.append([page for page, page_start, page_end in segment.page_spans
                      if start < page_end and end > page_start])
    return pages


def _table_headers(segment: Segment, chunks: list[str], rows: dict[int, dict]) -> list[tuple[str | None, str | None]]:
    """For each chunk of the segment, the table header it lacks and where that came from (table_headers.py)."""
    tables = [{**table, "start": table["start"] + page_start, "end": table["end"] + page_start}
              for page, page_start, _ in segment.page_spans for table in rows[page].get("tables") or []
              if table["start"] is not None]
    if not tables:
        return [(None, None)] * len(chunks)
    try:
        spans = locate(segment.text, chunks)
    except ChunkError:   # rows repeat, so a chunk fits in two places: say so instead of guessing or losing the item
        return [(None, POSITION_UNKNOWN)] * len(chunks)
    return [missing_header(segment.text, start + len(chunk) - len(chunk.lstrip()),
                           end - len(chunk) + len(chunk.rstrip()), tables)
            for chunk, (start, end) in zip(chunks, spans)]


def _document(item: SourceItem, chunker: str, text: str, number: int, count: int, counter: TokenCounter,
              metadata: dict) -> Document:
    tokens = counter.full(text)
    if tokens > counter.max_tokens:
        raise ChunkError(f"chunk {number} has {tokens} tokens, over the limit {counter.max_tokens}")
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk_id = str(uuid.uuid5(ID_NAMESPACE, "|".join((item.kind, item.item_id, item.lang, chunker, str(number),
                                                      text_sha256))))
    return Document(id=chunk_id, page_content=text, metadata={
        "schema": SCHEMA, "chunk_id": chunk_id, "source_type": item.kind, "collection": "activities",
        "item_id": item.item_id, "lang": item.lang, "chunker": chunker, "chunk_no": number, "chunk_count": count,
        "n_tokens": tokens, "text_sha256": text_sha256, **metadata})


def _grade(grade: dict) -> dict:
    return {"grade_lo": grade.get("lo"), "grade_hi": grade.get("hi"), "grade_source": grade.get("source")}


def _grade_set(looma: dict) -> list[int]:
    """The page's grade set (Phase 2 Req 1, problem 1); rows written before it existed use their grade range."""
    if isinstance(looma.get("grades"), list):
        return looma["grades"]
    low, high = looma["grade"].get("lo"), looma["grade"].get("hi")
    return list(range(low, high + 1)) if isinstance(low, int) and isinstance(high, int) else []


def _page_metadata(row: dict) -> dict:
    """The tidied metadata of a page's "derived" block (page_metadata.derived_fields), for filters and display.

    A row written before the block existed (2026-12-28) keeps its stored titles; the rest is None or empty.
    """
    looma, derived = row["looma"], row.get("derived") or {}
    return {"title": derived.get("title_en") or looma.get("dn"),
            "title_np": derived.get("title_np") or looma.get("ndn"),
            "main_subject": derived.get("main_subject"), "main_subject_source": derived.get("main_subject_source"),
            "topics": derived.get("topics") or [], "book_title": derived.get("book_title_en"),
            "book_title_np": derived.get("book_title_np"), "chapter_no": derived.get("chapter_no"),
            "lesson_no": derived.get("lesson_no"), "content_source": derived.get("content_source")}


def _chunker_name(version: str, config: ChunkConfig) -> str:
    return f"{version}:{config.model}:{config.target}/{config.overlap}"


def chunk_pdf(item: SourceItem, config: ChunkConfig, counter: TokenCounter) -> list[Document]:
    """Chunks a PDF item by paragraph, list item and sentence, with the pages each chunk came from."""
    rows = {row["source"]["pdf_page"]: row for row in item.rows}
    first = item.rows[0]
    source, looma = first["source"], first["looma"]
    pieces = []
    for segment in pdf_segments(item.rows):
        chunks = _split(segment.text, PDF_SEPARATORS, config, counter)
        # A piece of only whitespace is dropped after the page lookup, which needs every piece.
        pieces += [(chunk.strip(), pages, header)
                   for chunk, pages, header in zip(chunks, _chunk_pages(segment, chunks),
                                                   _table_headers(segment, chunks, rows)) if chunk.strip()]
    documents = []
    for number, (text, pages, (table_header, header_source)) in enumerate(pieces, start=1):
        used = [rows[page] for page in pages]
        checked = all(row.get("checked") is True for row in used)
        statuses = sorted({str(row.get("review_status")) for row in used if row.get("checked") is not True})
        documents.append(_document(item, _chunker_name(PDF_CHUNKER, config), text, number, len(pieces), counter, {
            "ft": source.get("ft"), **_page_metadata(first),
            "ch_id": looma.get("ch_id") or [], "subject": looma.get("subject") or {}, **_grade(looma["grade"]),
            "file": source.get("file"), "file_sha256": source.get("file_sha256"), "pdf_pages": pages,
            "printed_pages": [row["source"].get("printed_page") for row in used],
            "text_methods": sorted({str(row.get("text_method")) for row in used}),
            "source_run_ids": sorted({str(row.get("run_id")) for row in used}),
            "checked": checked, "review_status": "approved" if checked else "+".join(statuses),
            # A person's sample check of the transcript run, not of this chunk: "checked" stays the stronger claim.
            "sample_passed": all((row.get("sample_check") or {}).get("passed") is True for row in used),
            # Phase 2 Req 1: grade set, subject from the textbook, language provenance, duplicate group (collapse
            # at query time) and the machine-check flags of every page the chunk uses.
            "grades": _grade_set(looma), "subjects": looma.get("subjects") or [],
            "subject_source": looma.get("subject_source"), "lang_source": looma.get("lang_source"),
            "duplicate_group": first.get("duplicate_group"),
            "table_header": table_header, "table_header_source": header_source,
            "validation_flags": sorted({flag for row in used
                                        for flag in (row.get("validation") or {}).get("flags", [])})}))
    return documents


def _dataset_metadata(row: dict) -> dict:
    """The metadata every row of dataset.jsonl gives its chunks."""
    as_activity = {"cl_lo": row.get("class_lo"), "cl_hi": row.get("class_hi"), "ch_id": row.get("ch_id")}
    return {
        "title": row.get("title"), "title_np": row.get("title_np"),
        "ch_id": normalize_ch_ids(as_activity), **_grade(item_grade(as_activity)),
        "subject": {"key1": row.get("subject"), "key2": row.get("category"), "key3": row.get("topic"),
                    "key4": row.get("subtopic")},
        "file": row.get("source_file"), "fn": row.get("fn"), "fp": row.get("fp"), "src": row.get("src"),
        "checked": row.get("review_status") == "approved",
        "review_status": row.get("review_status") or "unreviewed"}


def chunk_video(item: SourceItem, config: ChunkConfig, counter: TokenCounter) -> list[Document]:
    """Chunks one video's captions by caption line. Start and end times stay empty until the input has them."""
    row = item.rows[0]
    chunks = [chunk.strip() for chunk in _split(row["text"], VIDEO_SEPARATORS, config, counter) if chunk.strip()]
    metadata = {"ft": "video", "start_s": None, "end_s": None, **_dataset_metadata(row)}
    return [_document(item, _chunker_name(VIDEO_CHUNKER, config), chunk, number, len(chunks), counter, metadata)
            for number, chunk in enumerate(chunks, start=1)]


def chunk_resource(item: SourceItem, config: ChunkConfig, counter: TokenCounter) -> list[Document]:
    """Chunks a Wikipedia article, lesson, worksheet, quiz or game by the rule of its type (RESOURCE_SEPARATORS).

    Raises:
        ChunkError: the type has no rule.
    """
    row = item.rows[0]
    separators = RESOURCE_SEPARATORS.get(row["resource_type"])
    if separators is None:
        raise ChunkError(f"no splitting rule for resource type {row['resource_type']!r}")
    chunks = [chunk.strip() for chunk in _split(row["text"], separators, config, counter) if chunk.strip()]
    metadata = {"resource_type": row["resource_type"], **_dataset_metadata(row)}
    return [_document(item, _chunker_name(RESOURCE_CHUNKER, config), chunk, number, len(chunks), counter, metadata)
            for number, chunk in enumerate(chunks, start=1)]


def _unknown(item: SourceItem) -> list[Document]:
    raise ChunkError(f"no chunker for kind {item.kind!r}")


def build_chunk_chain(config: ChunkConfig, counter: TokenCounter) -> Runnable[SourceItem, list[Document]]:
    """Builds the LangChain step that sends each item to the chunker for its kind.

    Raises:
        ValueError: the sizes don't fit the model's token limit.
    """
    config.check(counter)
    return RunnableBranch(
        (lambda item: item.kind == PDF, RunnableLambda(lambda item: chunk_pdf(item, config, counter))),
        (lambda item: item.kind == VIDEO, RunnableLambda(lambda item: chunk_video(item, config, counter))),
        (lambda item: item.kind == RESOURCE, RunnableLambda(lambda item: chunk_resource(item, config, counter))),
        RunnableLambda(_unknown))
