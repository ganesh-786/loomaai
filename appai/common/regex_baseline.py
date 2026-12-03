"""Baseline 0: Looma's search as it works today, run on the same golden-set questions.

What: build_filter() and search() reproduce the activity search of Looma-II (`cmd=search`,
looma-database-utilities.php:1022-1121 with mongoFind and CEHRDfilter, mongo-connect.php:83-107) for the default
search form: the whole typed text as one case-insensitive regex on the title (dn) or Nepali title (ndn), chapters
excluded, CEHRD files excluded, sorted by title, quizzes dropped.
Why: every semantic-search gain is measured against what students get now (test plan A3). The port keeps PHP's quirks
(an empty or "0" term matches every activity) so the baseline is not flattered.
How: imported by appai/cli/eval_golden.py (--regex-baseline). No command of its own.
Inputs: a pymongo collection (activities of the local looma-db), a search term.
Outputs: RegexHit objects in Looma's order (alphabetical by title, as the page shows them).
Side effects: one read-only find() per search. Writes nothing.

Not ported: the optional type[], src[], class/subject/chapter and key1-key4 filters (the default search sends none),
the 'loomalocal' database (absent on this machine), and the semantic branch (lines 1103-1113).
"""

import re
from dataclasses import dataclass
from typing import Any

from bson.regex import Regex

# PHP preg_quote() escapes these characters (PHP 7.3+, '#' included). No delimiter is passed, so '/' is not escaped.
PREG_SPECIAL = set(".\\+*?[^]$(){}=!<>|:-#\0")
PHP_TRIM = " \t\n\r\0\x0b"  # trim()'s default set, narrower than Python's str.strip()
# htmlspecialchars_decode(ENT_QUOTES): &amp; &quot; &#039; &lt; &gt; in one pass. &#39; is decoded too
# (unverified against PHP for this exact form; golden-set questions contain no entities).
ENTITIES = {"&amp;": "&", "&quot;": '"', "&#039;": "'", "&#39;": "'", "&lt;": "<", "&gt;": ">"}
ENTITY_PATTERN = re.compile("|".join(map(re.escape, ENTITIES)))
CEHRD_PATH = r"^\.\.\/content\/CEHRD"  # the pattern mongoRegex() gets in CEHRDfilter


@dataclass(frozen=True)
class RegexHit:
    """One activity returned by the regex search. item_id is the Mongo _id as a string, the id Qdrant also uses."""

    item_id: str
    title: str
    ft: str
    ch_id: tuple[str, ...]


def preg_quote(text: str) -> str:
    """PHP preg_quote() with no delimiter."""
    return "".join("\\" + char if char in PREG_SPECIAL else char for char in text)


def build_filter(term: str) -> dict[str, Any]:
    """The Mongo filter Looma builds for a search term with the default form (no type, source or class chosen).

    PHP: trim(preg_quote(htmlspecialchars_decode(term))). The title regex is added only when the raw term is truthy in
    PHP, so "" and "0" search every activity, as Looma does.
    """
    query: dict[str, Any] = {"ft": {"$nin": ["chapter"]}, "fp": {"$not": Regex(CEHRD_PATH)}}
    if term not in ("", "0"):
        decoded = ENTITY_PATTERN.sub(lambda match: ENTITIES[match.group(0)], term)
        name = Regex(preg_quote(decoded).strip(PHP_TRIM), "i")
        query["$or"] = [{"dn": name}, {"ndn": name}]
    return query


def search(collection: Any, term: str, limit: int | None = None) -> list[RegexHit]:
    """Runs the search like Looma: sorted by title ascending, quizzes dropped after the query.

    Args:
        collection: a pymongo Collection (activities), or anything with the same find().sort().
        term: the text as typed.
        limit: keep the first `limit` results (Looma shows them all); None keeps all.

    Raises:
        ValueError: limit is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit is {limit}; it must be at least 1")
    cursor = collection.find(build_filter(term), {"dn": 1, "ft": 1, "ch_id": 1}).sort("dn", 1)
    hits = []
    for doc in cursor:
        if doc.get("ft") == "quiz":
            continue
        ch_id = doc.get("ch_id")  # a list on most activities; missing, empty or a single string on some
        chapters = tuple(ch_id) if isinstance(ch_id, list) else (str(ch_id),) if ch_id else ()
        hits.append(RegexHit(str(doc["_id"]), doc.get("dn") or "", doc.get("ft") or "", chapters))
        if limit is not None and len(hits) == limit:
            break
    return hits
