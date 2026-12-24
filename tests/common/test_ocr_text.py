"""Unit tests for appai/common/ocr_text.py: the OCR fallback decision and the OCR run loader.

The rule under test (Phase 2 Requirement 1, problem 6): the PDF text layer stays the primary source; OCR text is
used only for a page whose text layer fails (empty, garbage or cut off) and only when the OCR text passes its own
gates. Run: python -m unittest discover -s tests -t .   (offline, no Tesseract needed)
"""

import json
import os
import unittest

from appai.common.ocr_text import (ACCEPT_MIN_SHARE, JUDGE_MIN_WORDS, OCR_SCHEMA, build_lexicon, choose_page_text,
                                   drop_garbage_lines, known_stats, load_ocr_runs, words)
from tests.support import temp_dir

# 25 distinct Nepali words; every test page is built from them so the lexicon knows them.
NEPALI = ("हिमाली माटो भेकमा हिमनदीले थुपारेको बालुवा पत्थर आदि मिली बनेको यसमा जौ आलु फापर जस्ता खाद्यान्न "
          "उत्पादन गर्न सकिन्छ खाँच फेदीमा यसप्रकारको पाइन्छ कम हुन्छ").split()
GOOD_PAGE = " ".join(NEPALI)
LEXICON = build_lexicon([GOOD_PAGE, GOOD_PAGE])  # every word on 2 pages
GARBAGE_LINE = "यु थि तट रर पि दा कट नट"


class WordsAndLexiconTest(unittest.TestCase):
    def test_words_keep_vowel_signs_and_drop_digits_and_danda(self):
        self.assertEqual(words("कक्षाका विद्यार्थी १२ । Grade 10 DNA"), ["कक्षाका", "विद्यार्थी", "grade", "dna"])

    def test_a_word_must_be_on_two_pages_to_enter_the_lexicon(self):
        lexicon = build_lexicon(["माटो बालुवा माटो", "माटो पत्थर", "a ab"])
        self.assertEqual(lexicon, frozenset({"माटो"}))  # one-letter "a" and one-page words are left out

    def test_known_stats_count_words_found_in_the_lexicon(self):
        self.assertEqual(known_stats("माटो बालुवा अज्ञात", LEXICON), {"words": 3, "known": 2, "share": 0.667})
        self.assertEqual(known_stats("", LEXICON), {"words": 0, "known": 0, "share": 0.0})

    def test_garbage_lines_are_dropped_and_good_or_short_lines_kept(self):
        text = "\n".join([GOOD_PAGE, GARBAGE_LINE, "पि दा"])  # the 2-word line is too short to judge
        kept, dropped = drop_garbage_lines(text, LEXICON)
        self.assertEqual((kept, dropped), ("\n".join([GOOD_PAGE, "पि दा"]), 1))


class ChoosePageTextTest(unittest.TestCase):
    def test_a_healthy_text_layer_is_kept_even_when_ocr_is_available(self):
        decision = choose_page_text(GOOD_PAGE, {"300dpi": GOOD_PAGE + " माटो"}, LEXICON)
        self.assertFalse(decision["used"])
        self.assertEqual((decision["trigger"], decision["reason"]), (None, "text_layer_ok"))

    def test_an_empty_page_falls_back_to_the_ocr_variant_with_most_known_words(self):
        half = " ".join(NEPALI[:21])
        decision = choose_page_text("", {"300dpi": half, "150dpi": GOOD_PAGE}, LEXICON)
        self.assertTrue(decision["used"])
        self.assertEqual((decision["trigger"], decision["variant"], decision["text"]), ("empty", "150dpi", GOOD_PAGE))
        self.assertEqual(decision["ocr"]["150dpi"]["stats"]["known"], 25)

    def test_a_cut_off_text_layer_falls_back(self):
        cut = " ".join(NEPALI[:10])  # 10 known words; OCR finds 25: 10 < 0.6 x 25
        decision = choose_page_text(cut, {"300dpi": GOOD_PAGE}, LEXICON)
        self.assertEqual((decision["used"], decision["trigger"]), (True, "cut_off"))

    def test_a_text_layer_with_most_of_the_words_is_not_cut_off(self):
        most = " ".join(NEPALI[:16])  # 16 >= 0.6 x 25
        self.assertEqual(choose_page_text(most, {"300dpi": GOOD_PAGE}, LEXICON)["trigger"], None)

    def test_a_garbage_text_layer_falls_back(self):
        garbage = " ".join([GARBAGE_LINE] * 3)  # 24 words, none known
        decision = choose_page_text(garbage, {"300dpi": GOOD_PAGE}, LEXICON)
        self.assertEqual((decision["used"], decision["trigger"]), (True, "garbage"))

    def test_ocr_garbage_is_rejected_and_the_text_layer_kept(self):
        garbage = "\n".join([" ".join(NEPALI[:2] + ["यु", "थि"])] * 12)  # long enough, mostly unknown
        decision = choose_page_text("", {"300dpi": garbage}, LEXICON)
        self.assertFalse(decision["used"])
        self.assertEqual(decision["trigger"], "empty")
        self.assertTrue(decision["reason"].startswith("ocr_rejected"))

    def test_ocr_with_too_few_known_words_is_rejected(self):
        decision = choose_page_text("", {"300dpi": " ".join(NEPALI[:JUDGE_MIN_WORDS - 1])}, LEXICON)
        self.assertEqual((decision["used"], decision["ocr"]["300dpi"]["rejected"]), (False, "too_few_known_words"))

    def test_ocr_that_is_not_better_than_a_garbage_text_layer_is_not_used(self):
        mixed = " ".join(NEPALI[:20] + GARBAGE_LINE.split() * 3)  # 44 words, 20 known (0.45): garbage
        decision = choose_page_text(mixed, {"300dpi": " ".join(NEPALI[:20])}, LEXICON)  # 20 known: not more
        self.assertEqual((decision["trigger"], decision["used"], decision["reason"]), ("garbage", False,
                                                                                       "ocr_not_better"))

    def test_an_extra_check_can_reject_an_ocr_variant(self):
        decision = choose_page_text("", {"300dpi": GOOD_PAGE}, LEXICON, extra_check=lambda text: "ocr_fragments")
        self.assertEqual((decision["used"], decision["ocr"]["300dpi"]["rejected"]), (False, "ocr_fragments"))

    def test_without_ocr_the_text_layer_is_kept(self):
        decision = choose_page_text("", {}, LEXICON)
        self.assertEqual((decision["used"], decision["reason"]), (False, "no_ocr"))

    def test_the_accept_share_gate_is_the_documented_one(self):
        self.assertEqual((ACCEPT_MIN_SHARE, JUDGE_MIN_WORDS), (0.70, 20))


class LoadOcrRunsTest(unittest.TestCase):
    def write_run(self, rows, inputs=None, run="ocr-test"):
        folder = os.path.join(temp_dir(self), run)
        os.makedirs(folder)
        header = {"schema": OCR_SCHEMA, "run_id": run, "engine": {"name": "tesseract", "version": "5.5.0"},
                  "inputs": inputs if inputs is not None else [{"file": "b.pdf", "sha256": "a" * 64}]}
        with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(header, handle)
        with open(os.path.join(folder, "pages.jsonl"), "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write((row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)) + "\n")
        return folder

    def row(self, **extra):
        row = {"file": "b.pdf", "file_sha256": "a" * 64, "page": 3, "variant": "300dpi", "dpi": 300,
               "langs": "nep", "text": GOOD_PAGE}
        row.update(extra)
        return row

    def test_rows_are_found_by_file_hash_and_page(self):
        index = load_ocr_runs([self.write_run([self.row(), self.row(variant="150dpi", dpi=150)])])
        found = index.variants("b.pdf", "a" * 64, 3)
        self.assertEqual(sorted(found), ["150dpi", "300dpi"])
        self.assertEqual((found["300dpi"].run, found["300dpi"].engine["version"]), ("ocr-test", "5.5.0"))
        self.assertEqual(index.variants("b.pdf", "b" * 64, 3), {})  # another version of the file: not used
        self.assertEqual(index.problems, [])

    def test_bad_rows_are_reported_not_used(self):
        index = load_ocr_runs([self.write_run(["{not json", self.row(page=0), self.row(file_sha256="c" * 64),
                                               self.row(text=5), self.row(), self.row()])])
        reasons = sorted(problem["reason"] for problem in index.problems)
        self.assertEqual(reasons, ["bad_json", "duplicate_row", "invalid_row", "invalid_row", "sha256_mismatch"])
        self.assertEqual(list(index.variants("b.pdf", "a" * 64, 3)), ["300dpi"])

    def test_a_run_without_a_valid_header_is_skipped(self):
        folder = self.write_run([self.row()], inputs="nope")
        index = load_ocr_runs([folder])
        self.assertEqual((index.problems[0]["reason"], index.variants("b.pdf", "a" * 64, 3)), ("invalid_header", {}))

    def test_a_missing_folder_is_a_problem_not_a_crash(self):
        index = load_ocr_runs([os.path.join(temp_dir(self), "absent")])
        self.assertEqual(index.problems[0]["reason"], "missing_run")


if __name__ == "__main__":
    unittest.main()
