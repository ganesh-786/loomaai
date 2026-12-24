"""The wiki type: an article of the Wikipedia selection for schools that is part of Looma's content.

What: gives the article's text (headings, paragraphs, lists, tables, picture captions, formulas) and its metadata.
Left out: the notice of the site's makers, menus of related articles, links to Wiktionary and fact boxes ("infobox").
A fact box is a long list of short values; it would fill chunks with numbers.
How: used through RESOURCE_TYPES (appai/common/resource_types/__init__.py).
"""

import posixpath

from ..html_text import html_lines, parse_html
from .base import CleanText, ResourceFailure, ResourceType, Source, item_metadata

ARTICLE = "#mw-content-text"
NOISE = "#sitebackground, .infobox, .navbox, .vertical-navbox, .NavFrame, .metadata, .magnify, .reflink"


def accepts(record: dict) -> bool:
    return record.get("ft") == "html" and record.get("src") == "wikipedia" and bool(record.get("fn"))


def sources(record: dict) -> list[Source]:
    return [Source(posixpath.join(record.get("fp") or "", record["fn"]), "en")]


def clean(data: bytes, path: str) -> list[CleanText]:
    """The article, always English: Looma has no Nepali Wikipedia pages.

    Raises:
        ResourceFailure: "unreadable_file", "bad_wikipedia_page" or "empty_text".
    """
    try:
        article = parse_html(data.decode("utf-8")).select_one(ARTICLE)
    except UnicodeDecodeError as error:
        raise ResourceFailure("unreadable_file", f"{path}: {error}") from error
    if article is None:
        raise ResourceFailure("bad_wikipedia_page", f"{path}: no {ARTICLE}")
    for tag in article.select(NOISE):
        if not tag.decomposed:  # a menu inside a menu is already gone
            tag.decompose()
    for formula in article.select("img.tex"):  # a picture; its alt text is the formula in LaTeX
        formula.replace_with(f" {formula.get('alt', '')} ")
    text = html_lines(article)
    if not text:
        raise ResourceFailure("empty_text", path)
    return [CleanText(text, "en")]


def metadata(record: dict) -> dict:
    return item_metadata(record, "wiki")


WIKIPEDIA = ResourceType("wikipedia", accepts, sources, clean, metadata)
