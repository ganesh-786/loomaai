"""Build the exact text an embedding model gets for a chunk: the chunk alone, or with a metadata header.

What: header() words the header from a chunk's tidied metadata, passage() puts it where the model expects it.
Why: about half of the textbook chunks never name their chapter (803 of 1,556 English, 1,258 of 2,433 Nepali,
2026-12-28), so the model can't know it. Whether a header helps differs per model (it helped Horizon and hurt MiniLM on
Nepali, 2026-12-10), so each text is embedded as its own run and compared
(docs/experiments/2026-12-28-embedding-metadata.md).
How: imported by appai/common/chunk_embeddings.py; chosen with `appai.cli.embed_chunks --text-variant`.
Inputs: a chunk of appai/cli/chunk.py and an embedding profile.
Outputs: (prefix, text) for one chunk. The chunk's own text, id and hash never change, so search shows the same passage.
Side effects: none.
"""

from .embedding_profiles import Profile

TEXT, TITLE, FULL = "text", "title", "full"
VARIANTS = (TEXT, TITLE, FULL)
CONTEXT = "context"  # recorded, not chosen: chunks that carry the header of contextualize_chunks.py
# Recorded with every run. Change it whenever the wording below changes: vectors of two wordings must not be mixed.
HEADER_METHOD = "metadata-v1"
# The source of a value that is known only from a PDF's chapter links. Those links have been used as relevance labels,
# so embedding such a value would let a model find its own answer key. (78 chunks' grade, 13 chunks' subject.)
LINKED = "linked_chapters"


def _one_line(value: str | None) -> str:
    return " ".join((value or "").split())


def _grade(chunk: dict) -> str:
    low, high = chunk.get("grade_lo"), chunk.get("grade_hi")
    if low is None or chunk.get("grade_source") == LINKED:
        return ""
    return f"Grade {low}" if high in (None, low) else f"Grade {low}-{high}"


def header(chunk: dict, variant: str) -> tuple[str, list[str]]:
    """The words a variant adds to a chunk. A missing value is left out, never guessed.

    Args:
        chunk: a chunk with its metadata.
        variant: TEXT adds nothing; TITLE adds the title and a split table's column names; FULL also adds the main
            subject, the grade and the topics.

    Returns:
        The title in English and Nepali ("" if none), so a question in one language can match a chapter in the other;
        and the lines that go between the title and the chunk text. Column names are the last line, next to the rows.

    Raises:
        ValueError: the variant is unknown.
    """
    if variant not in VARIANTS:
        raise ValueError(f"text variant {variant!r}: use {', '.join(VARIANTS)}")
    if variant == TEXT:
        return "", []
    titles = [_one_line(chunk.get("title")), _one_line(chunk.get("title_np"))]
    lines = []
    if variant == FULL:
        subject = "" if chunk.get("main_subject_source") == LINKED else _one_line(chunk.get("main_subject"))
        lines.append(" · ".join(filter(None, [subject, _grade(chunk), *map(_one_line, chunk.get("topics") or [])])))
    lines.append(_one_line(chunk.get("table_header")))
    return " / ".join(dict.fromkeys(filter(None, titles))), [line for line in lines if line]


def embedding_text(chunk: dict) -> str:
    """The text of the TEXT variant: the chunk's contextual-retrieval header, if any, then the chunk text.

    That header comes from appai/cli/contextualize_chunks.py (experiment 2026-12-10, CR-meta).
    """
    context = chunk.get("context")
    return f"{context}\n{chunk['text']}" if context else chunk["text"]


def passage(chunk: dict, variant: str, profile: Profile) -> tuple[str, str]:
    """What the model embeds for a chunk.

    A model with a title slot (EmbeddingGemma: "title: ... | text: ...") gets the title there, as its model card asks.
    Any other model gets it as the first line. The words and their order are the same.

    Returns:
        (prefix, text). The prefix is the profile's passage_prefix unless the title went into the title slot.

    Raises:
        ValueError: the variant is unknown, or the chunk already has a contextual-retrieval header.
    """
    title, lines = header(chunk, variant)
    if variant == TEXT:
        return profile.passage_prefix, embedding_text(chunk)
    if chunk.get("context"):
        raise ValueError(f"the chunk already has a context header; embed it with the {TEXT!r} variant")
    prefix = profile.passage_prefix
    if title and profile.title_prefix:
        prefix = profile.title_prefix.format(title=title)
    elif title:
        lines = [title, *lines]
    return prefix, "\n".join([*lines, chunk["text"]])
