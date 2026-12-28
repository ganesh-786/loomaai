"""Shared builders for the chunking tests: a tiny offline tokenizer and valid input rows of both kinds."""

import json
import os

from tokenizers import Tokenizer, models, pre_tokenizers, processors


def make_tokenizer_file(directory: str, truncate_at: int | None = None) -> str:
    """Saves a tokenizer where each word or punctuation mark is 1 token, plus 2 special tokens per text."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "<s>": 1, "</s>": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A </s>",
                                                             special_tokens=[("<s>", 1), ("</s>", 2)])
    if truncate_at:
        tokenizer.enable_truncation(truncate_at)
        tokenizer.enable_padding(length=truncate_at)
    path = os.path.join(directory, "tokenizer.json")
    tokenizer.save(path)
    return path


def page_row(pdf_page=77, text="Cells divide.", item_id="a" * 24, **extra):
    row = {"schema": "looma.pdf_page/1", "run_id": "r1", "record_id": f"{item_id}:en:p{pdf_page}",
           "source": {"collection": "activities", "item_id": item_id, "ft": "chapter", "file": "t/S.pdf",
                      "file_sha256": "f" * 64, "pdf_page": pdf_page, "printed_page": pdf_page - 4,
                      "printed_page_source": "transcript"},
           "looma": {"ch_id": ["10S04"], "dn": "Heredity", "ndn": "वंशानुक्रम", "lang": "en",
                     "subject": {"key1": "Science", "key2": None, "key3": None, "key4": None},
                     "grade": {"lo": 10, "hi": 10, "source": "chapter_id", "raw": {}, "conflict": False}},
           "text": text, "text_method": "transcript", "review_status": "unreviewed", "checked": False}
    row.update(extra)
    return row


def video_row(video_id="b" * 24, text="Genes are units.\nDNA holds them.", **extra):
    """A row as teammate PR #12 writes it (no schema field)."""
    row = {"video_id": video_id, "fn": "x.mp4", "fp": "../content/Khan/", "title": "Heredity", "title_np": None,
           "subject": "Science", "category": "Biology", "topic": None, "subtopic": None, "ch_id": ["9S04", "10S04"],
           "class_lo": None, "class_hi": None, "lang": "en", "youtube": None, "src": "khan", "group": None,
           "source_file": "x.clean.txt", "word_count": len(text.split()), "text": text}
    row.update(extra)
    return row


def write_jsonl(directory: str, name: str, rows) -> str:
    """Writes dicts as JSON lines; a str is written verbatim and bytes raw (to test bad lines)."""
    path = os.path.join(directory, name)
    with open(path, "wb") as handle:
        for row in rows:
            data = row if isinstance(row, bytes) else (
                row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)).encode()
            handle.write(data + b"\n")
    return path
