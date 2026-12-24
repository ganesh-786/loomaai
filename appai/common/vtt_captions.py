"""Read caption files (.vtt and .srt) into cues and plain caption text for the video chunker.

What: parse_captions() reads a caption file into timed cues with the reader for its extension, parse_vtt() or
parse_srt(), which refuse anything that is not that format; caption_text() joins
the cues and cleans them with the existing caption cleaner; caption_lang() and video_name() read the language and
the video name from Looma's caption file names.
Why: corpus v2 of the search evaluation (docs/experiments/2026-12-09-corpus-v2-retrieval.md) adds TED videos whose
English and Nepali captions are on looma.website as <name>.vtt and <name>_np.vtt (Looma-II looma-play-video.php:42-46
builds these two names). The repository's caption tools start from .txt files made from captions outside it, and take
the language from the video's Looma record, which would call a Nepali caption English. Looma's Khan Academy videos
have .srt captions (the "captions" field of the video's record).
How: imported by appai/common/resource_types/video.py and appai/cli/vtt_to_dataset.py (.vtt only); no command of
    its own.
Inputs: the text of one caption file and its path relative to the content folder.
Outputs: Cue objects, clean text (one sentence per line when the captions have sentence ends), "en" or "np".
Side effects: none.
"""

import os
import re
from dataclasses import dataclass

from .clean_video_captions_text import clean_text

NEPALI_SUFFIX = "_np"  # Looma's Nepali caption file: <video name>_np.vtt
# hh:mm:ss.mmm or mm:ss.mmm (WebVTT), then " --> ", the end time and optional cue settings ("align:start").
# WebVTT asks for three digits of milliseconds; a few Looma captions have fewer ("01:25.00"), read as a decimal part.
TIMING = re.compile(r"^((?:\d+:)?\d{2}:\d{2}\.\d{1,3})\s+-->\s+((?:\d+:)?\d{2}:\d{2}\.\d{1,3})(?:\s+.*)?$")
# hh:mm:ss,mmm --> hh:mm:ss,mmm (SubRip): a comma before the milliseconds, and the hours are always there.
SRT_TIMING = re.compile(r"^(\d+:\d{2}:\d{2},\d{3})\s+-->\s+(\d+:\d{2}:\d{2},\d{3})$")


class CaptionError(ValueError):
    """A caption file that is not usable; the message says what is wrong."""


@dataclass(frozen=True)
class Cue:
    """One caption cue: start and end in seconds, and its text lines joined by newlines."""

    start_s: float
    end_s: float
    text: str


def _seconds(stamp: str) -> float:
    parts = stamp.split(":")
    hours = int(parts[0]) if len(parts) == 3 else 0
    minutes, seconds = int(parts[-2]), float(parts[-1].replace(",", "."))
    return round(hours * 3600 + minutes * 60 + seconds, 3)


def _lines(raw: str) -> list[str]:
    """The file's lines, without a byte-order mark and whatever its line ends are."""
    return raw.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _blocks(lines: list[str]) -> list[list[str]]:
    """Groups lines into blocks; empty lines separate them."""
    blocks, current = [], []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _timing_index(block: list[str]) -> int | None:
    """Where the block's timing line is: first, or second after a cue number or name."""
    return next((i for i, line in enumerate(block[:2]) if "-->" in line), None)


def _cue(block: list[str], timing_index: int, timing: re.Pattern) -> Cue:
    match = timing.match(block[timing_index].strip())
    if not match:
        raise CaptionError(f"bad timing line {block[timing_index]!r}")
    start, end = _seconds(match.group(1)), _seconds(match.group(2))
    if end < start:
        raise CaptionError(f"cue ends before it starts: {block[timing_index]!r}")
    return Cue(start, end, "\n".join(line.strip() for line in block[timing_index + 1:]).strip())


def _with_text(cues: list[Cue]) -> list[Cue]:
    kept = [cue for cue in cues if cue.text]
    if not kept:
        raise CaptionError("no cue with text")
    return kept


def parse_vtt(raw: str) -> list[Cue]:
    """Parses WebVTT text into cues, in file order.

    Handles a byte-order mark, CRLF line ends, a header title, NOTE blocks, cue identifiers, hh:mm:ss.mmm and
    mm:ss.mmm times and cue settings. A cue with no text is dropped (it shows nothing on screen).

    Args:
        raw: the file's text.

    Returns:
        The cues with text.

    Raises:
        CaptionError: no "WEBVTT" header (an .srt file, HTML error page), a timing line that is malformed or ends
            before it starts, or no cue with text.
    """
    lines = _lines(raw)
    if not lines[0].startswith("WEBVTT"):
        raise CaptionError("no WEBVTT header")
    cues = []
    for block in _blocks(lines[1:]):
        if block[0].startswith(("NOTE", "STYLE", "REGION")):
            continue
        timing_index = _timing_index(block)
        if timing_index is None:
            continue  # header metadata lines such as "Kind: captions"
        cues.append(_cue(block, timing_index, TIMING))
    return _with_text(cues)


def parse_srt(raw: str) -> list[Cue]:
    """Parses SubRip (.srt) text into cues, in file order. A cue with no text is dropped, as in parse_vtt.

    Raises:
        CaptionError: a block without a timing line (a blank line inside a cue's text, or not an .srt file at all; its
            words are never dropped silently), a malformed timing line or one that ends before it starts, or no cue
            with text.
    """
    cues = []
    for block in _blocks(_lines(raw)):
        timing_index = _timing_index(block)
        if timing_index is None:
            raise CaptionError(f"no timing line in the block that starts with {block[0][:60]!r}")
        cues.append(_cue(block, timing_index, SRT_TIMING))
    return _with_text(cues)


def parse_captions(raw: str, path: str) -> list[Cue]:
    """Parses a caption file with the reader for its extension.

    Raises:
        CaptionError: the extension is neither .vtt nor .srt, or see parse_vtt and parse_srt.
    """
    readers = {".vtt": parse_vtt, ".srt": parse_srt}
    reader = readers.get(os.path.splitext(path)[1].lower())
    if reader is None:
        raise CaptionError(f"not a .vtt or .srt file: {path}")
    return reader(raw)


def caption_text(cues: list[Cue]) -> str:
    """The cues' words as clean text: the existing caption cleaner (tags, sound notes, ">>", repeated lines) with
    broken lines joined into sentences at ".", "!", "?" and the Devanagari full stop "।"."""
    return clean_text("\n".join(cue.text for cue in cues), sentences=True).strip()


def caption_lang(path: str) -> str:
    """"np" for <name>_np.vtt, else "en" (Looma's two caption names; Looma's language code for Nepali is "np")."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return "np" if stem.endswith(NEPALI_SUFFIX) else "en"


def video_name(path: str) -> str:
    """The video's file name without folder, extension and the "_np" suffix, e.g. "Why is Mount Everest so tall"."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.removesuffix(NEPALI_SUFFIX)
