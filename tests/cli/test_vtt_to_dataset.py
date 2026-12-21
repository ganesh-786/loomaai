"""End-to-end tests for appai/cli/vtt_to_dataset.py with caption files and a fake read-only Looma database.

Checks the row shape the video chunker reads (appai/common/chunk_sources.py), the caption language, the Looma lookup
(exact file name and folder), failures that must not become rows, dry-run and never overwriting an output.
Run: python -m unittest discover -s tests -t .   (offline; the fake database raises on any write)
"""

import hashlib
import json
import os
import unittest

from bson import ObjectId

from appai.cli import vtt_to_dataset
from appai.common.chunk_sources import load_sources
from tests.support import FakeDb, temp_dir, write_file

EVEREST = {"_id": ObjectId("59232bf4086d9a7c38d63b26"), "ft": "video", "fn": "Why is Mount Everest so tall.mp4",
           "fp": "../content/TED/", "dn": "Why is Everest So Tall", "src": "TED", "ch_id": [], "cl_lo": 5, "cl_hi": 8,
           "lang": "en"}
EPIGENETICS = {"_id": ObjectId("5840bcc035249bb06f16e9a1"), "ft": "video", "fn": "What_Is_Epigenetics.mp4",
               "fp": "../content/TED/", "dn": "What Is Epigenetics", "src": "TED", "ch_id": ["10S04"],
               "cl_lo": 5, "cl_hi": 8, "lang": "en", "key1": "Science", "key2": "Biology"}
SAME_NAME_ELSEWHERE = {"_id": ObjectId("000000000000000000000009"), "ft": "video", "fn": "What_Is_Epigenetics.mp4",
                       "fp": "../content/videos/", "dn": "A copy in another folder", "lang": "en"}
NEPALI_VTT = "WEBVTT\n\n00:00.000 --> 00:02.000\nएभरेस्ट पर्वतको नामले पनि चिनिन्छ।\n"
ENGLISH_VTT = "WEBVTT\n\n00:00.000 --> 00:02.000\nIdentical twins share DNA.\n"


class VttToDatasetTest(unittest.TestCase):
    def setUp(self):
        self.content = temp_dir(self)
        self.out = temp_dir(self)
        write_file(self.content, "TED/Why is Mount Everest so tall_np.vtt", NEPALI_VTT.encode())
        write_file(self.content, "TED/Why is Mount Everest so tall.vtt", ENGLISH_VTT.encode())
        write_file(self.content, "TED/What_Is_Epigenetics_np.vtt", NEPALI_VTT.encode())
        self.db = FakeDb(activities=[EVEREST, EPIGENETICS, SAME_NAME_ELSEWHERE])

    def run_cli(self, *files: str, write: bool = True, db: FakeDb | None = None) -> int:
        argv = ["--content-dir", self.content, "--out", self.out, "--run-id", "vtt-test"]
        for name in files:
            argv += ["--file", name]
        argv += ["--write"] if write else []
        return vtt_to_dataset.run(vtt_to_dataset.parse_args(argv), db or self.db)

    def read(self) -> tuple[list[dict], dict]:
        folder = os.path.join(self.out, "vtt-test")
        with open(os.path.join(folder, "dataset.jsonl"), encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as handle:
            return rows, json.load(handle)

    def test_rows_carry_the_caption_language_and_the_looma_metadata(self):
        code = self.run_cli("TED/Why is Mount Everest so tall_np.vtt", "TED/Why is Mount Everest so tall.vtt")
        rows, report = self.read()
        self.assertEqual(code, 0)
        nepali, english = rows
        self.assertEqual((nepali["video_id"], nepali["lang"], english["lang"]),
                         ("59232bf4086d9a7c38d63b26", "np", "en"))
        self.assertEqual(nepali["text"], "एभरेस्ट पर्वतको नामले पनि चिनिन्छ।")
        self.assertEqual((nepali["title"], nepali["fn"], nepali["fp"], nepali["src"]),
                         ("Why is Everest So Tall", "Why is Mount Everest so tall.mp4", "../content/TED/", "TED"))
        self.assertEqual((nepali["class_lo"], nepali["class_hi"], nepali["ch_id"]), (5, 8, []))
        self.assertEqual(nepali["source_file"], "TED/Why is Mount Everest so tall_np.vtt")
        self.assertEqual(nepali["caption_sha256"], hashlib.sha256(NEPALI_VTT.encode()).hexdigest())
        self.assertEqual((nepali["review_status"], nepali["cues"]), ("unreviewed", 1))
        self.assertEqual(report["counts"], {"rows": 2, "failed": 0, "rows_by_lang": {"np": 1, "en": 1}})

    def test_the_rows_load_as_videos_for_the_chunker(self):
        self.run_cli("TED/Why is Mount Everest so tall_np.vtt", "TED/Why is Mount Everest so tall.vtt")
        items, problems = load_sources([os.path.join(self.out, "vtt-test", "dataset.jsonl")])
        self.assertEqual(problems, [])
        self.assertEqual(sorted((item.kind, item.lang) for item in items), [("video", "en"), ("video", "np")])

    def test_the_folder_decides_between_two_videos_with_the_same_file_name(self):
        self.run_cli("TED/What_Is_Epigenetics_np.vtt")
        rows, _ = self.read()
        self.assertEqual((rows[0]["video_id"], rows[0]["subject"], rows[0]["ch_id"]),
                         ("5840bcc035249bb06f16e9a1", "Science", ["10S04"]))

    def test_a_caption_without_a_looma_video_fails_and_makes_no_row(self):
        write_file(self.content, "TED/Unknown_Talk.vtt", ENGLISH_VTT.encode())
        code = self.run_cli("TED/Unknown_Talk.vtt", "TED/Why is Mount Everest so tall.vtt")
        rows, report = self.read()
        self.assertEqual(code, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual([(f["file"], f["reason"]) for f in report["failures"]], [("TED/Unknown_Talk.vtt", "video_not_found")])

    def test_two_matching_videos_are_ambiguous(self):
        twin = dict(EVEREST, _id=ObjectId("000000000000000000000008"))
        code = self.run_cli("TED/Why is Mount Everest so tall.vtt", db=FakeDb(activities=[EVEREST, twin]))
        rows, report = self.read()
        self.assertEqual((code, rows, report["failures"][0]["reason"]), (1, [], "ambiguous_video"))

    def test_a_bad_caption_file_fails_with_its_reason(self):
        write_file(self.content, "TED/Broken.vtt", b"not a caption file\n")
        self.run_cli("TED/Broken.vtt")
        _, report = self.read()
        self.assertEqual(report["failures"][0]["reason"], "bad_caption_file")

    def test_a_missing_file_fails(self):
        self.run_cli("TED/Nope.vtt")
        _, report = self.read()
        self.assertEqual(report["failures"][0]["reason"], "missing_file")

    def test_a_path_outside_the_content_folder_is_refused(self):
        self.run_cli("../secret.vtt")
        _, report = self.read()
        self.assertEqual(report["failures"][0]["reason"], "path_outside_content_dir")

    def test_dry_run_writes_nothing(self):
        self.assertEqual(self.run_cli("TED/Why is Mount Everest so tall.vtt", write=False), 0)
        self.assertEqual(os.listdir(self.out), [])

    def test_an_existing_output_is_never_overwritten(self):
        self.run_cli("TED/Why is Mount Everest so tall.vtt")
        self.assertEqual(self.run_cli("TED/Why is Mount Everest so tall.vtt"), 2)

    def test_no_files_is_a_configuration_error(self):
        self.assertEqual(self.run_cli(), 2)


if __name__ == "__main__":
    unittest.main()
