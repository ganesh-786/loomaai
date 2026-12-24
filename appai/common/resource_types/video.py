"""The video type: a Looma video, searched by the words of its captions.

What: finds a video's caption files, turns one into clean text without times or tags, and gives the video's metadata.
How: used through RESOURCE_TYPES (appai/common/resource_types/__init__.py).
"""

import hashlib
import os

from ..vtt_captions import NEPALI_SUFFIX, CaptionError, caption_lang, caption_text, parse_captions
from .base import CleanText, ResourceFailure, ResourceType, Source, looma_metadata

DEFAULT_VIDEO_FOLDER = "../content/videos/"  # Looma-II includes/looma-utilities.php:443, a video with no fp


def accepts(record: dict) -> bool:
    return record.get("ft") == "video" and bool(record.get("fn"))


def sources(record: dict) -> list[Source]:
    """The English and the Nepali caption file.

    Khan Academy videos name their .srt file in the record's "captions" field. Other captions are next to the video,
    <name>.vtt and <name>_np.vtt (Looma-II looma-play-video.php:42-46).
    """
    folder = (record.get("fp") or DEFAULT_VIDEO_FOLDER).rstrip("/")
    video = f"{folder}/{os.path.splitext(str(record['fn']))[0]}"
    return [Source(record.get("captions") or f"{video}.vtt", "en"), Source(f"{video}{NEPALI_SUFFIX}.vtt", "np")]


def clean(data: bytes, path: str) -> list[CleanText]:
    """The spoken words of a caption file, one sentence per line.

    Raises:
        ResourceFailure: "unreadable_file", "bad_caption_file" or "empty_text".
    """
    try:
        cues = parse_captions(data.decode("utf-8"), path)
    except UnicodeDecodeError as error:
        raise ResourceFailure("unreadable_file", f"{path}: {error}") from error
    except CaptionError as error:
        raise ResourceFailure("bad_caption_file", f"{path}: {error}") from error
    text = caption_text(cues)
    if not text:
        raise ResourceFailure("empty_text", path)
    # The language is the caption's own, from Looma's file name, not the video record's.
    return [CleanText(text, caption_lang(path), {
        "caption_sha256": hashlib.sha256(data).hexdigest(), "cues": len(cues),
        "first_cue_s": cues[0].start_s, "last_cue_s": cues[-1].end_s})]


def metadata(record: dict) -> dict:
    """The shared Looma metadata, with the id under the name the chunk step knows videos by."""
    return {"video_id": record["_id"], **looma_metadata(record)}


VIDEO = ResourceType("video-captions", accepts, sources, clean, metadata)
