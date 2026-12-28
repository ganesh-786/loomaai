"""Step 3: build one record per video = Looma video metadata + clean caption text.

For every <name>.clean.txt the matching Looma video is found in the
`activities` collection (ft = "video", fn = "<name>.<ext>"), and its
metadata is combined with the clean text into one JSON record.
Chunk metadata (chunk_no, ...) is NOT added here; that happens in chunking.
"""
import json
import re
from pathlib import Path

from .clean_video_captions_text import CLEAN_SUFFIX
from .looma_metadata import LOOMA_FIELDS


def find_clean_files(path: Path) -> list[Path]:
    """A single .clean.txt file, or every .clean.txt under a folder."""
    if path.is_file():
        return [path]
    return sorted(path.rglob("*" + CLEAN_SUFFIX))


def video_name(clean_file: Path) -> str:
    """GcjgWov7mTM.clean.txt -> GcjgWov7mTM"""
    return clean_file.name.removesuffix(CLEAN_SUFFIX)


def find_looma_video(activities, name: str) -> tuple[dict | None, int]:
    """Find the Looma video whose file name is <name>.<any extension>. Returns (doc, number of matches)."""
    docs = list(activities.find({"ft": "video", "fn": {"$regex": f"^{re.escape(name)}\\.[A-Za-z0-9]+$"}}))
    return (docs[0] if docs else None), len(docs)


def build_record(clean_file: Path, root: Path, doc: dict | None) -> dict:
    doc = {k.lstrip("﻿"): v for k, v in (doc or {}).items()}  # a few Looma docs have a BOM in their keys
    text = clean_file.read_text(encoding="utf-8").strip()
    rel = clean_file.relative_to(root) if clean_file.is_relative_to(root) else Path(clean_file.name)

    record = {"video_id": str(doc["_id"]) if "_id" in doc else None}
    record.update({out: doc.get(looma) for looma, out in LOOMA_FIELDS.items()})
    record.update({
        "group": rel.parts[0] if len(rel.parts) > 2 else None,   # chapter_resources / similar
        "source_file": str(rel),
        "word_count": len(text.split()),
        "text": text,
    })
    return record


def write_jsonl(records: list[dict], out_file: Path) -> None:
    with out_file.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
