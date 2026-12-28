"""Integration test: gates G1-G6 on the real pilot and catalog pages with both real tokenizers. Offline.

Needs INTEGRATION=1, INGEST_DIR (data/ingest) and TOKENIZERS ("e5-small=/path/tokenizer.json,mpnet=/path").
Side effects: writes only to a temporary folder.
"""

import json
import os
import re
import unittest
from collections import defaultdict

from appai.cli.chunk import PROFILES, main
from appai.common.chunking import TokenCounter
from tests.chunk_support import video_row, write_jsonl
from tests.support import temp_dir

ENABLED = os.environ.get("INTEGRATION") == "1" and "TOKENIZERS" in os.environ
INGEST_DIR = os.environ.get("INGEST_DIR", "data/ingest")
TOKENIZERS = dict(pair.split("=") for pair in os.environ.get("TOKENIZERS", "").split(",") if pair)
RUNS = ("pilot-10S04-transcript-unreviewed", "pilot-10S04-text-layer", "catalog-all-en")


def flat(text):
    return re.sub(r"\s+", "", text)


@unittest.skipUnless(ENABLED, "set INTEGRATION=1 and TOKENIZERS")
class PilotChunkTest(unittest.TestCase):
    def test_gates_on_real_pages(self):
        out = temp_dir(self)
        for profile, tokenizer in TOKENIZERS.items():
            for source in RUNS:
                with self.subTest(profile=profile, source=source):
                    path = os.path.join(INGEST_DIR, source, "pages.jsonl")
                    with open(path, encoding="utf-8") as handle:
                        pages = [json.loads(line) for line in handle]
                    reports = []
                    for attempt in "ab":
                        run_id = f"{profile}-{source}-{attempt}"
                        self.assertEqual(main(["--input", path, "--profile", profile, "--tokenizer", tokenizer,
                                               "--out", out, "--write", "--run-id", run_id]), 0)
                        with open(os.path.join(out, run_id, "report.json"), encoding="utf-8") as handle:
                            reports.append(json.load(handle))
                    self.assertEqual(reports[0]["content_sha256"], reports[1]["content_sha256"])       # G5
                    with open(os.path.join(out, run_id, "chunks.jsonl"), encoding="utf-8") as handle:
                        chunks = [json.loads(line) for line in handle]
                    self.check(profile, tokenizer, pages, chunks)

    def check(self, profile, tokenizer, pages, chunks):
        limit, prefix = PROFILES[profile]
        counter = TokenCounter(tokenizer, limit, prefix)
        self.assertEqual({c["source_type"] for c in chunks}, {"pdf"})                                  # G1
        self.assertLessEqual(max(counter.full(c["text"]) for c in chunks), limit)                      # G2
        by_item, text_of = defaultdict(list), defaultdict(dict)
        for chunk in chunks:
            by_item[chunk["item_id"]].append(chunk)
        for page in pages:
            text_of[page["source"]["item_id"]][page["source"]["pdf_page"]] = flat(page["text"])
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        for item_id, page_texts in text_of.items():
            whole = "".join(page_texts[p] for p in sorted(page_texts))
            covered = 0
            for chunk in by_item[item_id]:
                text, listed = flat(chunk["text"]), chunk["pdf_pages"]
                joined = [page_texts[p] for p in listed]
                self.assertIn(text, "".join(joined))                                                   # G4
                if len(listed) > 1:  # dropping either end page must lose the text
                    self.assertNotIn(text, "".join(joined[1:]))
                    self.assertNotIn(text, "".join(joined[:-1]))
                gaps = set(range(listed[0], listed[-1] + 1)) - set(page_texts)
                self.assertEqual(gaps, set())                                                          # G6
                # Chunks are in order, so each must start no later than where the covered text ends.    G3
                start = max(whole.rfind(text, 0, covered + len(text)), whole.find(text))
                self.assertLessEqual(start, covered)
                covered = max(covered, start + len(text))
            self.assertEqual(covered, len(whole))

    def test_video_rows_with_real_tokenizers(self):
        text = "\n".join(f"So this is sentence number {i} about genes and chromosomes." for i in range(120))
        np_text = "\n".join("बिरुवाले सूर्यको प्रकाशबाट खाना बनाउँछ।" for _ in range(80))
        out = temp_dir(self)
        path = write_jsonl(out, "dataset.jsonl", [video_row(text=text), video_row("c" * 24, np_text, lang="np"),
                                                  video_row("d" * 24, "word " * 3000)])
        for profile, tokenizer in TOKENIZERS.items():
            self.assertEqual(main(["--input", path, "--profile", profile, "--tokenizer", tokenizer, "--out", out,
                                   "--write", "--run-id", profile]), 0)
            counter = TokenCounter(tokenizer, *PROFILES[profile])
            with open(os.path.join(out, profile, "chunks.jsonl"), encoding="utf-8") as handle:
                chunks = [json.loads(line) for line in handle]
            self.assertLessEqual(max(counter.full(c["text"]) for c in chunks), PROFILES[profile][0])
            self.assertEqual({c["source_type"] for c in chunks}, {"video"})
