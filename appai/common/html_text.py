"""Turns a piece of HTML into plain text lines, for resource types whose content is HTML.

What: html_lines(root) gives its text: one line per paragraph, heading, list item or table row. Hidden text is kept: in
Looma's Wikipedia pages it is the "/" of a stacked fraction (W/kg) or the "Y" behind a tick mark.
Why: get_text() alone either glues words of different blocks together or splits "H<sub>2</sub>O" into "H 2 O", and it
turns 10<sup>3</sup> into 103.
How: imported by appai/common/resource_types/<type>.py. The type removes its own noise (menus, notices) first.
Side effects: none, except that root itself is changed.
"""

import re

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString, PreformattedString

from .text_cleaning import normalize_unicode, tidy_whitespace

LINE_TAGS = ("address", "article", "blockquote", "caption", "center", "dd", "div", "dl", "dt", "figcaption", "h1", "h2",
             "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "section", "table", "tr", "ul")
CELL_TAGS = ("td", "th")
CELL_MARK = " | "
SIGN = r"[+\-−–]"
NUMBER = r"\d+(?:\.\d+)?"
POWER = re.compile(rf"{SIGN}?(?:{NUMBER}(?:/{NUMBER})?|\d+\^{SIGN}?\d+){SIGN}?")  # 3, −2, 2+, 2.5, 1/3, 10^-3
SPACE_IN_POWER = re.compile(rf"(?<={SIGN}|/)\s+|\s+(?={SIGN}|/)")  # "− 2/3"


def parse_html(data: bytes | str) -> BeautifulSoup:
    return BeautifulSoup(data, "html.parser")


def html_lines(root: Tag) -> str:
    """The text of root, one line per block and one per table row, its cells separated by " | "."""
    for tag in root.find_all(["script", "style"]):
        tag.decompose()
    for node in root.find_all(string=True):
        if isinstance(node, PreformattedString):  # comments and the like; not text
            node.extract()
        elif not node.find_parent("pre"):
            node.replace_with(NavigableString(re.sub(r"\s+", " ", node)))
    for tag in root.find_all("br"):
        cell = tag.find_parent(CELL_TAGS)  # a cell stays on its row's line, unless it holds a table of its own
        tag.replace_with(" " if cell and not cell.find(CELL_TAGS) else "\n")
    for tag in reversed(root.find_all("sup")):  # 10³ must not become 103; a power inside a power comes first
        power = SPACE_IN_POWER.sub("", tag.get_text().strip())
        if POWER.fullmatch(power):  # letters stay as they are: "n" may be a power, but "th" or "a" (a note) is not
            tag.string = f"^({power})" if "/" in power or "^" in power else f"^{power}"
    for cell in root.find_all(CELL_TAGS):
        for block in cell.find_all((*LINE_TAGS, "br")):  # a cell stays on its row's line
            if not block.find(CELL_TAGS) and block.name != "table":
                block.insert_before(" ")
                block.insert_after(" ")
                block.unwrap()
        cell.insert_after(CELL_MARK)
    for tag in root.find_all(LINE_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    lines = tidy_whitespace(normalize_unicode(root.get_text())).split("\n")
    lines = [re.sub(r"(?:\s*\|)+$|^(?:\|\s*)+", "", line).strip() for line in lines]
    return "\n".join(line for line in lines if line)
