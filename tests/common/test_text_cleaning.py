"""Tests for appai/common/text_cleaning.py: text-layer and transcript cleaning before chunking (fork issue #3).

Rules C1-C4 (text layer) and M1-M9 (transcript markers) were fixed in the plan before any result.
Run: python -m unittest discover -s tests -t .   (offline)
"""

import random
import unittest

from appai.common.text_cleaning import (clean_text_layer_pages, clean_transcript_text, join_line_break_hyphens,
                                        low_devanagari, normalize_unicode, ocr_fragments, remove_running_lines,
                                        script_language, tidy_whitespace, transcript_tables)

FOOTER = "Science and Technology, Grade 10"


def page(*lines: str) -> str:
    return "\n".join(lines) + "\n"


class LowDevanagariTest(unittest.TestCase):  # C6: a Nepali page whose text layer is OCR junk in the wrong script
    def test_a_page_of_latin_junk_is_flagged_with_its_counts(self):
        # The shape of 5SS book p108 (5SS06.02): 933 letters, 10% Devanagari ("bar jo\nnape\neea ae Age ...").
        self.assertEqual(low_devanagari("a" * 61 + "क" * 39), {"letters": 100, "devanagari_share": 0.39})

    def test_exactly_forty_percent_is_kept(self):
        self.assertIsNone(low_devanagari("a" * 60 + "क" * 40))

    def test_nepali_prose_with_english_terms_is_kept(self):
        # 10S04 Nepali p87 has "(somatic chromosome)" and still reads 90% Devanagari.
        prose = "कामका आधारमा क्रोमोजोम दुई किसिमका हुन्छन् (somatic chromosome) र सेक्स क्रोमोजोम (sex chromosome)।"
        self.assertIsNone(low_devanagari(prose * 3))

    def test_fewer_than_one_hundred_letters_is_never_flagged(self):
        # A figure page may hold only Latin labels ("DNA", "gene"); too little text to call it junk.
        self.assertIsNone(low_devanagari("a" * 99))

    def test_vowel_signs_count_as_devanagari_letters(self):
        # 50 of 105 letters are Devanagari (25 consonants + 25 vowel signs); without the signs it would be 25 of 80.
        self.assertIsNone(low_devanagari("कि" * 25 + "a" * 55))

    def test_digits_spaces_and_punctuation_are_not_letters(self):
        self.assertEqual(low_devanagari("a" * 61 + " 123 ४५६ । , . " + "क" * 39),
                         {"letters": 100, "devanagari_share": 0.39})

    def test_empty_text_is_not_flagged(self):
        self.assertIsNone(low_devanagari(""))


class OcrFragmentsTest(unittest.TestCase):  # C5: a page whose text layer is OCR scraps of a picture
    LONG = "पहाडी प्रदेशले नेपालको अधिकांश भूभाग ओगटेको छ ।"

    def test_a_page_of_scraps_is_flagged_with_its_counts(self):
        # The shape of 5SS book p80 (5SS04.04): 591 lines, 98% of them 1-4 characters.
        scraps = ["ae", "ff", "SF", "छि", "Bogen"] * 5
        self.assertEqual(ocr_fragments("\n\n".join(scraps)), {"lines": 25, "short_lines": 20})

    def test_exactly_half_short_lines_out_of_twenty_is_flagged(self):
        self.assertIsNotNone(ocr_fragments("\n".join(["ae"] * 10 + [self.LONG] * 10)))

    def test_less_than_half_short_lines_is_kept(self):
        self.assertIsNone(ocr_fragments("\n".join(["(क)"] * 9 + [self.LONG] * 11)))

    def test_fewer_than_twenty_lines_is_never_flagged(self):
        self.assertIsNone(ocr_fragments("\n".join(["ae"] * 19)))

    def test_blank_and_space_only_lines_do_not_count(self):
        self.assertIsNone(ocr_fragments("\n  \n".join(["ae"] * 19) + "\n\n\n"))

    def test_a_short_line_is_measured_after_trimming(self):
        self.assertEqual(ocr_fragments("\n".join(["   ab   "] * 20)), {"lines": 20, "short_lines": 20})
        self.assertIsNone(ocr_fragments("\n".join(["abcde"] * 20)))  # 5 characters is not short

    def test_empty_text_is_not_flagged(self):
        self.assertIsNone(ocr_fragments(""))


class NormalizeUnicodeTest(unittest.TestCase):  # C1
    def test_ligatures_become_letters(self):
        self.assertEqual(normalize_unicode("ﬁsh ﬂower eﬀect"), "fish flower effect")

    def test_soft_hyphen_zero_width_space_and_bom_are_removed(self):
        self.assertEqual(normalize_unicode("in­heri​tance﻿"), "inheritance")

    def test_devanagari_with_zwj_and_zwnj_is_unchanged(self):
        nepali = "क्‍ष विज्ञान‌ पानी वंशानुक्रम"
        self.assertEqual(normalize_unicode(nepali), nepali)

    def test_decomposed_accents_are_composed_nfc(self):
        self.assertEqual(normalize_unicode("Sciénce"), "Sciénce")


class TidyWhitespaceTest(unittest.TestCase):  # C4
    def test_collapses_spaces_and_blank_lines_and_strips_edges(self):
        self.assertEqual(tidy_whitespace("\n\n  a   b \t\n\n\n\n c  \n\n"), "a b\n\nc")

    def test_is_idempotent(self):
        text = " x  y \n\n\n z "
        self.assertEqual(tidy_whitespace(tidy_whitespace(text)), tidy_whitespace(text))


class RemoveRunningLinesTest(unittest.TestCase):  # C2
    def test_footer_variants_and_page_numbers_are_removed_from_every_page(self):
        pages = [page("Heredity", "Genes carry traits", f"{FOOTER} cm"),
                 page("Mendel crossed peas", "Seeds were round", f"cm {FOOTER}"),
                 page("Chromosomes pair up", f"2 {FOOTER}"),
                 page("Meiosis halves cells", "Sciénco:and Technology, Grade 10"),
                 page("Sex determination", f"{FOOTER} 105"),
                 page("Genetic disorders", "106")]
        cleaned, removed = remove_running_lines(pages)
        self.assertTrue(all("Grade 10" not in p and "Sciénco" not in p for p in cleaned))
        self.assertNotIn("106", cleaned[5])
        self.assertEqual(sum(1 for r in removed if r["rule"] == "running_line"), 5)
        self.assertEqual(sum(1 for r in removed if r["rule"] == "page_number"), 1)
        self.assertIn("Heredity", cleaned[0])
        self.assertIn("Meiosis halves cells", cleaned[3])

    def test_a_heading_repeated_on_few_pages_does_not_become_the_running_line(self):
        pages = [page("Activity", f"text {n}", FOOTER) for n in range(3)] + \
                [page(f"other {n}", FOOTER) for n in range(5)]
        cleaned, removed = remove_running_lines(pages)
        self.assertTrue(all("Activity" in p for p in cleaned[:3]))
        self.assertEqual(len(removed), 8)

    def test_body_lines_in_the_middle_of_a_page_are_never_removed(self):
        pages = [page("top", FOOTER, "middle", "end text", "end two") for _ in range(4)]
        cleaned, _ = remove_running_lines(pages)
        self.assertTrue(all("middle" in p for p in cleaned))

    def test_a_long_sentence_sharing_the_footer_words_is_kept(self):
        sentence = "Science and technology help every grade student learn about heredity and genes"
        pages = [page("body", FOOTER) for _ in range(3)] + [page(sentence, "body", FOOTER)]
        cleaned, _ = remove_running_lines(pages)
        self.assertIn(sentence, cleaned[3])

    def test_fewer_than_three_pages_are_left_alone(self):
        pages = [page("body", FOOTER, "12"), page("body", FOOTER, "13")]
        self.assertEqual(remove_running_lines(pages), (pages, []))

    def test_a_footer_on_only_two_of_five_pages_is_not_running(self):
        pages = [page("a", FOOTER), page("b", FOOTER), page("c"), page("d"), page("e")]
        cleaned, removed = remove_running_lines(pages)
        self.assertEqual(removed, [])
        self.assertEqual(cleaned, pages)

    def test_footer_placed_mid_page_by_the_text_order_is_removed(self):
        # PhET guides: PyMuPDF puts "Rouinfar & Dalton, December 2017" at line 7 of 29 on page 1 (pilot probe).
        footer = "Rouinfar & Dalton, December 2017"
        pages = [page("Expression Screen", "Explore events", footer, "OBSERVE", "translation"),
                 page("Multiple Cells Screen", "Explore factors", footer, "average protein", "level"),
                 page("Suggestions for Use", "Sample prompts", "Tips for PhET", footer)]
        cleaned, removed = remove_running_lines(pages)
        self.assertTrue(all("Rouinfar" not in p for p in cleaned))
        self.assertEqual(len(removed), 3)

    def test_a_repeated_line_never_at_an_edge_is_not_a_footer(self):
        pages = [page(f"top {n}", f"lead {n}", "Remember the key words", f"tail {n}", f"end {n}") for n in "abcd"]
        cleaned, removed = remove_running_lines(pages)
        self.assertEqual(removed, [])

    def test_fuzzy_ocr_variants_are_matched_only_at_page_edges(self):
        pages = [page(f"Heading {n}", f"intro {n}", "Science and Technology", f"body {n}", f"more {n}", FOOTER)
                 for n in "abc"]  # line 3 of 6 is not among the first or last 2 lines
        cleaned, _ = remove_running_lines(pages)
        self.assertTrue(all("Science and Technology" in p for p in cleaned))  # mid-page heading kept
        self.assertTrue(all("Grade 10" not in p for p in cleaned))

    def test_devanagari_footer_is_removed(self):
        footer = "विज्ञान तथा प्रविधि, कक्षा १०"
        pages = [page(f"पाठ {n}", footer) for n in range(3)]
        cleaned, removed = remove_running_lines(pages)
        self.assertEqual(len(removed), 3)
        self.assertTrue(all("प्रविधि" not in p for p in cleaned))


NEPALI_FOOTER = "(७) विज्ञान तथा प्रविधि / कक्षा १०"
GARBLED_FOOTER = "विज्ञान Feit WATE! ' कक्षा IO (७)"  # OCR of the same footer, Science_10_Nepali_0020.pdf p78


class RunningLinesWithContextTest(unittest.TestCase):  # C2a: neighbouring pages of the same book
    def test_a_short_chapter_gets_its_footer_from_the_neighbouring_pages(self):
        footer = "सामाजिक अध्ययन तथा मानव मूल्य शिक्षा, कक्षा ५"
        chapter = [page("नेपालको हावापानी", "हिमाली प्रदेश चिसो हुन्छ", footer), page("तराई गर्मी हुन्छ", footer)]
        context = [page(f"अर्को पाठ {n}", footer) for n in range(6)]
        alone, removed_alone = remove_running_lines(chapter)
        self.assertEqual(removed_alone, [])  # 2 pages: too few on their own
        cleaned, removed = remove_running_lines(chapter, context_pages=context)
        self.assertEqual(len(cleaned), 2)  # context pages are only read, never returned
        self.assertTrue(all("शिक्षा" not in p for p in cleaned))
        self.assertEqual([r["page_index"] for r in removed], [0, 1])  # indexes are the chapter's own pages
        self.assertIn("हिमाली प्रदेश चिसो हुन्छ", cleaned[0])

    def test_context_footer_on_too_few_pages_still_does_not_count(self):
        chapter = [page("क", "ख"), page("ग", "घ")]
        context = [page("a", FOOTER), page("b", FOOTER), page("c"), page("d"), page("e"), page("f")]
        self.assertEqual(remove_running_lines(chapter, context_pages=context), (chapter, []))


class PartialEdgeMatchTest(unittest.TestCase):  # C2b: OCR-garbled footer at a page edge, opt-in
    def pages(self, garbled_line_position: int = -1) -> list[str]:
        lines = ["वंशानुक्रम", "गुण सर्छ", "जिन"]
        lines.insert(len(lines) + 1 + garbled_line_position if garbled_line_position < 0 else garbled_line_position,
                     GARBLED_FOOTER)
        return [page(f"पाठ {n}", "शरीर", NEPALI_FOOTER) for n in range(4)] + [page(*lines)]

    def test_garbled_footer_at_the_edge_is_removed_only_when_enabled(self):
        kept, _ = remove_running_lines(self.pages())
        self.assertIn(GARBLED_FOOTER, kept[4])
        cleaned, removed = remove_running_lines(self.pages(), partial_edge_match=True)
        self.assertNotIn(GARBLED_FOOTER, cleaned[4])
        self.assertIn(GARBLED_FOOTER, [r["line"] for r in removed])

    def test_garbled_footer_in_the_middle_of_a_page_is_kept(self):
        pages = [page(f"पाठ {n}", "शरीर", NEPALI_FOOTER) for n in range(4)] + \
                [page("एक", "दुई", GARBLED_FOOTER, "तीन", "चार")]
        cleaned, _ = remove_running_lines(pages, partial_edge_match=True)
        self.assertIn(GARBLED_FOOTER, cleaned[4])

    def test_a_long_edge_line_sharing_footer_words_is_kept(self):
        sentence = "विज्ञान कक्षामा विद्यार्थीले वंशानुक्रम आनुवंशिकी क्रोमोजोम बारे पढ्छन्"
        sentence = "विज्ञान " + sentence + " कक्षा"
        pages = [page(f"पाठ {n}", "शरीर", NEPALI_FOOTER) for n in range(4)] + [page("एक", "दुई", sentence)]
        cleaned, _ = remove_running_lines(pages, partial_edge_match=True)
        self.assertIn(sentence, cleaned[4])

    def test_clean_text_layer_pages_passes_context_and_partial_match_through(self):
        chapter = [page("तराई गर्मी हुन्छ", GARBLED_FOOTER), page("पहाड", NEPALI_FOOTER)]
        context = [page(f"अर्को {n}", NEPALI_FOOTER) for n in range(4)]
        cleaned, stats = clean_text_layer_pages(chapter, context_pages=context, partial_edge_match=True)
        self.assertEqual(cleaned, ["तराई गर्मी हुन्छ", "पहाड"])
        self.assertEqual(len(stats["removed_lines"]), 2)


class JoinLineBreakHyphensTest(unittest.TestCase):  # C3
    def test_joins_when_the_whole_word_appears_elsewhere(self):
        pages = ["Traits pass by inheri-\ntance.", "Inheritance is studied."]
        cleaned, decisions = join_line_break_hyphens(pages)
        self.assertIn("inheritance.", cleaned[0])
        self.assertEqual(decisions[0]["result"], "joined")

    def test_keeps_the_hyphen_for_a_compound_word(self):
        cleaned, decisions = join_line_break_hyphens(["Pea plants are self-\npollinating."])
        self.assertIn("self-pollinating", cleaned[0])
        self.assertEqual(decisions[0]["result"], "kept_hyphen")

    def test_capitalised_next_line_is_not_touched(self):
        pages = ["Gregor-\nMendel"]
        self.assertEqual(join_line_break_hyphens(pages), (pages, []))


class CleanTextLayerPagesTest(unittest.TestCase):
    def test_runs_c1_to_c4_and_reports_what_it_removed(self):
        pages = [page("Gene ﬁle", "inheri-", "tance", FOOTER),
                 page("Inheritance  here", FOOTER),
                 page("third", FOOTER, "77")]
        cleaned, stats = clean_text_layer_pages(pages)
        self.assertEqual(cleaned[0], "Gene file\ninheritance")
        self.assertEqual(cleaned[1], "Inheritance here")
        self.assertEqual(len(stats["removed_lines"]), 4)
        self.assertEqual(stats["hyphens"][0]["result"], "joined")

    def test_words_change_only_where_a_rule_fired(self):
        pages = [page("alpha beta", "gamma", FOOTER), page("delta", FOOTER), page("epsilon zeta", FOOTER)]
        cleaned, _ = clean_text_layer_pages(pages)
        kept_words = " ".join(cleaned).split()
        self.assertEqual(kept_words, ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])


class CleanTranscriptTextTest(unittest.TestCase):  # M1-M9
    def test_caption_keeps_its_number_and_words(self):
        text, counts = clean_transcript_text("[Figure 4.1: Gene, Sex determination, Genetic Technology]")
        self.assertEqual(text, "Figure 4.1 Gene, Sex determination, Genetic Technology")
        self.assertEqual(counts["figure_caption"], 1)

    def test_figure_text_callouts_and_screenshot_text_keep_only_their_words(self):
        text, counts = clean_transcript_text(
            "[Figure text: cell; chromosome]\n[Callouts: OBSERVE translation]\n[Screenshot text: mRNA; Time (s)]")
        self.assertEqual(text, "cell; chromosome\nOBSERVE translation\nmRNA; Time (s)")
        self.assertEqual((counts["figure_text"], counts["callouts"], counts["screenshot_text"]), (1, 1, 1))

    def test_nested_cut_off_keeps_the_visible_letters(self):
        text, counts = clean_transcript_text("[Figure text: nucleotide; nucleosi[cut off]; phosphate]")
        self.assertEqual(text, "nucleotide; nucleosi; phosphate")
        self.assertEqual((counts["figure_text"], counts["cut_off"]), (1, 1))

    def test_table_rows_keep_their_cells_without_tags_or_trailing_empty_cells(self):
        text, counts = clean_transcript_text(
            "Compare:\n[Table]\nBasis of difference | DNA | RNA\nNitrogen bases |  | \n[End table]\nNext")
        self.assertEqual(text, "Compare:\nBasis of difference; DNA; RNA\nNitrogen bases\nNext")
        self.assertEqual(counts["table"], 1)

    def test_an_empty_cell_before_a_filled_one_keeps_its_place(self):
        # Science 10 English PDF p375: without the gap, the shell total "2 + 6 = 8" reads as the subshell maximum.
        text, _ = clean_transcript_text(
            "[Table]\nshell | subshell | in subshell | in shell\nL | 2s |  | 2 + 6 = 8\n | 2p | 6 | \n[End table]")
        self.assertEqual(text, "shell; subshell; in subshell; in shell\nL; 2s; ; 2 + 6 = 8\n; 2p; 6")

    def test_a_table_row_with_only_empty_cells_is_dropped(self):
        text, _ = clean_transcript_text("[Table]\nMetal | Non Metal\n | \n |  | \n[End table]\nNext")
        self.assertEqual(text, "Metal; Non Metal\nNext")

    def test_transcript_tables_match_the_cleaned_page(self):
        raw = ("Compare:\n[Table]\nshell | in[blank] | max[cut off]\nL |  | 8\n[End table]\nNext\n"
               "[Table]\nMetal | Use\n[End table]\n[Figure description: Picture: a nail.]")
        text, _ = clean_transcript_text(raw)
        first, second = transcript_tables(raw)
        self.assertEqual(first, {"text": "shell; in; max\nL; ; 8", "first_cells": ["shell", "in", "max"], "columns": 3,
                                 "ends_page": False})
        self.assertEqual((second["text"], second["ends_page"]), ("Metal; Use", True))  # only a picture follows
        for table in (first, second):
            self.assertIn(table["text"], text)

    def test_a_page_without_a_closed_table_has_no_tables(self):
        self.assertEqual(transcript_tables("Text\n[Table]\nMetal | Use"), [])

    def test_concept_map_keeps_arrows_and_drops_blanks(self):
        text, counts = clean_transcript_text(
            "[Concept map]\nA: Reproductive cell → [blank] cell division → gamete\n[End concept map]")
        self.assertEqual(text, "A: Reproductive cell → cell division → gamete")
        self.assertEqual((counts["concept_map"], counts["blank"]), (1, 1))

    def test_illegible_is_dropped_and_counted(self):
        text, counts = clean_transcript_text("word [illegible] word")
        self.assertEqual((text, counts["illegible"]), ("word word", 1))

    def test_unknown_tag_keeps_its_words_and_is_counted(self):
        text, counts = clean_transcript_text("[Margin note: remember this]")
        self.assertEqual((text, counts["unknown_marker"]), ("remember this", 1))

    def test_a_printed_answer_is_kept_as_printed(self):
        # Science 10 English PDF p331, p244 and p297: these brackets are in the book, they are not our markers.
        for printed in ("windings of the charger. [Answer: 50]", "to 85°C. [Answer:147 KJ]", "to air. [Answer 1.5]"):
            text, counts = clean_transcript_text(printed)
            self.assertEqual((text, counts), (printed, {}))

    def test_brackets_that_are_not_markers_are_left_as_printed(self):
        text, counts = clean_transcript_text("see [1] and [H+] and [edit]")
        self.assertEqual(text, "see [1] and [H+] and [edit]")
        self.assertEqual(sum(counts.values()), 0)

    def test_unbalanced_brackets_do_not_crash_and_are_counted(self):
        text, counts = clean_transcript_text("open [Figure text: a; b\nand close")
        self.assertEqual(text, "open [Figure text: a; b\nand close")  # kept as printed, nothing lost
        self.assertEqual(counts["unbalanced_bracket"], 1)

    def test_randomized_inputs_never_crash_leave_no_known_tag_and_are_idempotent(self):
        pieces = ["[", "]", "Figure text: ", "Figure 4.2: ", "cut off", "blank", "Answer: ", "Table", "End table",
                  "word", " ", "\n", "|", "→", "क्ष", "×", "[cut off]", "[blank]"]
        rng = random.Random(20261127)
        for _ in range(500):
            sample = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 40)))
            once, _ = clean_transcript_text(sample)
            twice, _ = clean_transcript_text(once)
            self.assertEqual(twice, once, sample)
            for tag in ("[cut off]", "[blank]", "[Table]", "[End table]"):  # closed tags; unclosed text is kept
                self.assertNotIn(tag, once, sample)

    def test_multiplication_sign_and_devanagari_survive(self):
        text, _ = clean_transcript_text("46 (2×23) chromosomes; वंशानुक्रम")
        self.assertEqual(text, "46 (2×23) chromosomes; वंशानुक्रम")


class ScriptLanguageTest(unittest.TestCase):  # problem 2: a PDF with no lang gets one from its script, marked detected
    def test_devanagari_text_is_nepali_and_latin_text_is_english(self):
        self.assertEqual(script_language("नेपालको भूगोल र जनजीवन " * 8), "np")
        self.assertEqual(script_language("Buoyancy is the upward force of a fluid. " * 4), "en")

    def test_nepali_prose_with_english_terms_is_nepali(self):
        self.assertEqual(script_language("कोषमा डिएनए (DNA) हुन्छ । " * 10), "np")

    def test_too_few_letters_is_not_judged(self):
        self.assertIsNone(script_language("DNA 46 (2×23)"))
        self.assertIsNone(script_language(""))


if __name__ == "__main__":
    unittest.main()
