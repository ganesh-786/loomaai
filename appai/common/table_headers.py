"""Find the tables of a page and the row that names their columns, so a split table keeps its column names.

What: item_tables() records where each table of a transcript page sits in the cleaned text and which row is its header;
missing_header() says which header a chunk needs because it holds rows of a table without it.
Why: cleaning turns a table into plain lines, and chunking splits it. On 2026-12-28, 54 of 228 tables had a 200/50 chunk
such as "10; Neon; Ne; 2; 8" without column names, and 12 tables went on from the page before. Tools such as Docling
repeat the header; here it goes into its own chunk field, so the chunk text stays an exact quote of the page.
How: imported by appai/cli/ingest_pdfs.py (item_tables) and appai/common/chunking.py (missing_header).
Inputs/outputs: page texts in, plain dicts out. Side effects: none.

Header rules, in order:
    1. The table continues the last table of the page before (nothing between them but pictures, same number of
       columns): that table's header, or none if it has none. A header printed again counts as the table's own.
    2. NOT_A_HEADER, a gap between filled cells (periodic table) or only numbers: no header.
    3. Otherwise the first row. An empty first cell (row labels) and missing last cells are normal in a header.
"""

import re
from collections.abc import Iterable, Sequence

from .text_cleaning import transcript_tables

FIRST_ROW, PREVIOUS_PAGE = "first_row", "previous_page"             # where a header came from
NO_HEADER, POSITION_UNKNOWN = "no_header", "position_unknown"       # why there is none
# Tables whose first row a person found to be data, which no rule can tell: (PDF sha256, PDF page, table on the page).
NOT_A_HEADER = frozenset({
    # Science 10 Nepali p276: two rows, "convex lens" and "concave lens", without column names (2026-12-28).
    ("5360635df6858ed2b8df58720fc1783fb46c129466de92e70cf18005d2ff6490", 276, 1),
})
NUMBERS = re.compile(r"[\d\s.,:%/+-]+")   # \d also matches Devanagari digits


def _is_header(cells: Sequence[str]) -> bool:
    """Rule 2 for a first row: no gap between filled cells, and not only numbers."""
    return all(cells[1:]) and not all(NUMBERS.fullmatch(cell) for cell in cells)


def item_tables(pages: Iterable[tuple[int, str, str | None]], file_sha256: str) -> dict[int, list[dict] | None]:
    """Records the tables of one item's pages.

    Args:
        pages: (PDF page, cleaned text, raw transcript text or None for a text layer), in page order.
        file_sha256: the PDF's hash, for NOT_A_HEADER.

    Returns:
        {PDF page: tables in page order}. A table is {"start", "end" (characters of the cleaned text), "rows",
        "columns", "header", "header_source"}. None instead of a list: a text layer doesn't mark its tables, so they are
        unknown.
    """
    found: dict[int, list[dict] | None] = {}
    open_table = None   # (page, columns, header) of a table that ends its page and may go on
    for page, text, raw in pages:
        if raw is None:
            found[page], open_table = None, None
            continue
        found[page], before, open_table, position = [], open_table, None, 0
        for number, table in enumerate(transcript_tables(raw), start=1):
            rows = table["text"].split("\n")
            entry = {"start": None, "end": None, "rows": len(rows), "columns": table["columns"], "header": None,
                     "header_source": POSITION_UNKNOWN}
            found[page].append(entry)
            start = text.find(table["text"], position)
            if start < 0:
                continue   # counted in the run report; a place is never guessed
            position = start + len(table["text"])
            entry.update(start=start, end=position)
            if start == 0 and before and before[:2] == (page - 1, table["columns"]) and before[2] != rows[0]:
                header, source = before[2], PREVIOUS_PAGE
            elif (file_sha256, page, number) not in NOT_A_HEADER and _is_header(table["first_cells"]):
                header, source = rows[0], FIRST_ROW
            else:
                header, source = None, NO_HEADER
            entry.update(header=header, header_source=source if header else NO_HEADER)
            if table["ends_page"]:
                open_table = (page, table["columns"], header)
    return found


def missing_header(text: str, start: int, end: int, tables: Iterable[dict]) -> tuple[str | None, str | None]:
    """The header that the chunk text[start:end] needs.

    A chunk is one piece of text, so only the table it starts in can lack its header: one header is enough.

    Args:
        text: the text the chunk was cut from.
        start, end: the chunk's place in it, without whitespace at either end.
        tables: item_tables() entries with their places in text.

    Returns:
        (header, where it came from); (None, reason) for rows of a table without a header; (None, None) when the chunk
        holds no table rows or already has their header.
    """
    lines = text[start:end].split("\n")
    reason = None
    for table in tables:
        if table["start"] is None:
            continue
        own_header = len(table["header"]) + 1 if table["header_source"] == FIRST_ROW else 0
        if start >= table["end"] or end <= table["start"] + own_header:
            continue
        if table["header"] is None:
            reason = reason or table["header_source"]
        elif table["header"] not in lines:
            return table["header"], table["header_source"]
    return None, reason
