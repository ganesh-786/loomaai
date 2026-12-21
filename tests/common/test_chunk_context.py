"""Unit tests for appai/common/chunk_context.py, the CR-meta header of contextual retrieval.

What: checks heading detection on English and Nepali textbook pages (numbered sections, numbered activities, and the
lines that must not count: figures, sentences, other chapters' numbers), locating a chunk on its page, choosing the
section and activity in force at a chunk, the header for textbook chunks, videos and PDF guides in each language,
and cutting a header to its token budget.
Why: the header is the only thing that changes between the raw and CR-meta runs of the 2026-12-10 experiment; a wrong
section, a header in the wrong language or a header over budget would change the result without any error.
How: python -m unittest tests.common.test_chunk_context
Inputs: strings written here. Side effects: none. No files, Qdrant, Mongo or network.
"""

import unittest

from appai.common import chunk_context as cc

PAGE_78 = "\n".join([
    "Heredity",
    "4.1 Cell division",
    "Cells divide to make new cells. Mitosis gives two cells.",
    "Figure 4.2 Model of mitosis",
    "4.2 and 4.1, write the differences between mitosis and meiosis.",
])
PAGE_83 = "\n".join([
    "The bases in DNA are adenine and guanine.",
    "4.2 Deoxyribonucleic acid (DNA)",
    "DNA is a long molecule.",
    "Activity 4.3 Make a model of DNA",
    "Take paper strips of four colours and join them.",
    "5.1 Blood circulation",
])
PAGE_NP = "\n".join([
    "4.4 क्रोमोजोम (Chromosome)",
    "क्रोमोजोम कोषको केन्द्रकमा हुन्छ ।",
    "चित्र 4.6 डिएनएको बनावट",
    "क्रियाकलाप 4.5 विभिन्न किसिमका केराउको अध्ययन",
    "केराउका बिउ हेर्नुहोस् ।",
])


def chunk(**fields) -> dict:
    base = {"source_type": "pdf", "ft": "chapter", "lang": "en", "ch_id": ["10S04"], "title": "Heredity",
            "title_np": "वंशानुक्रम", "subject": {"key1": "Science", "key2": "Biology", "key3": "", "key4": ""},
            "text": "DNA is a long molecule.", "pdf_pages": [83]}
    return base | fields


def words(text: str) -> int:
    return len(text.split())


class ChapterIdTest(unittest.TestCase):
    def test_chapter_number_is_the_last_number_of_the_id(self):
        self.assertEqual(cc.chapter_number("10S04"), 4)
        self.assertEqual(cc.chapter_number("5SS07.03"), 3)
        self.assertIsNone(cc.chapter_number("unknown"))

    def test_grade_and_subject_come_from_the_id(self):
        self.assertEqual(cc.grade_and_subject("10S04"), (10, "S"))
        self.assertEqual(cc.grade_and_subject("5SS07.03"), (5, "SS"))
        self.assertIsNone(cc.grade_and_subject("S04"))


class FindHeadingsTest(unittest.TestCase):
    def test_numbered_sections_of_this_chapter_are_found_with_their_place(self):
        found = cc.find_headings(PAGE_78, chapter_no=4, page=78)
        self.assertEqual([(h.kind, h.number, h.title, h.page) for h in found],
                         [(cc.SECTION, "4.1", "Cell division", 78)])
        self.assertEqual(found[0].offset, PAGE_78.index("4.1 Cell"))

    def test_figures_sentences_and_other_chapters_numbers_are_not_headings(self):
        found = cc.find_headings(PAGE_83, chapter_no=4, page=83)
        self.assertEqual([(h.kind, h.number, h.title) for h in found],
                         [(cc.SECTION, "4.2", "Deoxyribonucleic acid (DNA)"),
                          (cc.ACTIVITY, "4.3", "Make a model of DNA")])

    def test_nepali_sections_and_activities_are_found_and_figures_skipped(self):
        found = cc.find_headings(PAGE_NP, chapter_no=4, page=85)
        self.assertEqual([(h.kind, h.number, h.title) for h in found],
                         [(cc.SECTION, "4.4", "क्रोमोजोम (Chromosome)"),
                          (cc.ACTIVITY, "4.5", "विभिन्न किसिमका केराउको अध्ययन")])

    def test_devanagari_digits_are_read_as_numbers(self):
        found = cc.find_headings("४.४ क्रोमोजोम", chapter_no=4, page=1)
        self.assertEqual([(h.number, h.title) for h in found], [("4.4", "क्रोमोजोम")])

    def test_activity_without_a_title_keeps_its_number(self):
        found = cc.find_headings("Activity 4.7\nDo this at home.", chapter_no=4, page=1)
        self.assertEqual([(h.kind, h.number, h.title) for h in found], [(cc.ACTIVITY, "4.7", "")])

    def test_unknown_chapter_number_finds_activities_only(self):
        found = cc.find_headings(PAGE_83, chapter_no=None, page=83)
        self.assertEqual([h.kind for h in found], [cc.ACTIVITY])


class LocateAndSectionTest(unittest.TestCase):
    def test_chunk_start_is_found_on_its_page_despite_different_line_breaks(self):
        self.assertEqual(cc.locate("DNA is a\nlong molecule.", PAGE_83), PAGE_83.index("DNA is a long"))

    def test_chunk_not_on_the_page_gives_none(self):
        self.assertIsNone(cc.locate("Nothing like this is written there.", PAGE_83))

    def test_section_and_activity_in_force_at_a_place(self):
        headings = cc.find_headings(PAGE_78, 4, 78) + cc.find_headings(PAGE_83, 4, 83)
        section, activity = cc.heading_at(headings, page=83, offset=PAGE_83.index("Take paper"))
        self.assertEqual((section.number, activity.number), ("4.2", "4.3"))

    def test_a_new_section_ends_the_previous_activity(self):
        headings = [cc.Heading(cc.ACTIVITY, "4.3", "Old", 80, 10), cc.Heading(cc.SECTION, "4.4", "New", 81, 0)]
        section, activity = cc.heading_at(headings, page=81, offset=50)
        self.assertEqual((section.number, activity), ("4.4", None))

    def test_before_the_first_heading_there_is_neither(self):
        headings = cc.find_headings(PAGE_83, 4, 83)
        self.assertEqual(cc.heading_at(headings, page=83, offset=0), (None, None))

    def test_a_heading_on_an_earlier_page_carries_over(self):
        headings = cc.find_headings(PAGE_78, 4, 78)
        section, _ = cc.heading_at(headings, page=80, offset=0)
        self.assertEqual(section.number, "4.1")


class HeaderTest(unittest.TestCase):
    def test_english_textbook_header_has_subject_grade_both_titles_section_and_activity(self):
        section = cc.Heading(cc.SECTION, "4.2", "Deoxyribonucleic acid (DNA)", 83, 0)
        activity = cc.Heading(cc.ACTIVITY, "4.3", "Make a model of DNA", 83, 40)
        self.assertEqual(cc.build_header(chunk(), {}, section, activity),
                         "Science · Grade 10 · Chapter: Heredity / वंशानुक्रम · "
                         "Section 4.2 Deoxyribonucleic acid (DNA) · Activity 4.3 Make a model of DNA")

    def test_nepali_textbook_header_uses_nepali_words_and_the_nepali_title_first(self):
        header = cc.build_header(chunk(lang="np", ch_id=["5SS07.03"], title="Nature & climate of Nepal",
                                       title_np="नेपालको प्राकृतिक स्वरूप र हावापानी",
                                       subject={"key1": "", "key2": "", "key3": "", "key4": ""}), {}, None, None)
        self.assertEqual(header, "सामाजिक अध्ययन · कक्षा 5 · पाठ: नेपालको प्राकृतिक स्वरूप र हावापानी / "
                                 "Nature & climate of Nepal")

    def test_video_header_has_kind_title_topic_path_and_linked_chapters(self):
        video = chunk(source_type="video", ft="video", title="What Is Epigenetics", title_np=None, pdf_pages=None,
                      subject={"key1": "Science", "key2": "Biology", "key3": "Cells", "key4": "DNA"},
                      ch_id=["10S04", "8S03"])
        catalog = {"10S04": ("Heredity", "वंशानुक्रम"), "8S03": ("Cell", "कोष")}
        self.assertEqual(cc.build_header(video, catalog, None, None),
                         "Video: What Is Epigenetics · Topic: Science > Biology > Cells > DNA · "
                         "Chapter: Heredity / वंशानुक्रम; Cell / कोष")

    def test_nepali_video_header_uses_nepali_words(self):
        video = chunk(source_type="video", ft="video", lang="np", title="What Is Epigenetics", title_np=None,
                      subject={"key1": "Science", "key2": "", "key3": "", "key4": ""}, ch_id=["10S04"])
        self.assertEqual(cc.build_header(video, {"10S04": ("Heredity", "वंशानुक्रम")}, None, None),
                         "भिडियो: What Is Epigenetics · विषय: Science · पाठ: वंशानुक्रम / Heredity")

    def test_guide_without_topic_or_chapter_keeps_only_its_title(self):
        guide = chunk(ft="pdf", ch_id=[], title="Toilet Training", title_np=None,
                      subject={"key1": "", "key2": "", "key3": "", "key4": ""})
        self.assertEqual(cc.build_header(guide, {}, None, None), "Document: Toilet Training")

    def test_linked_chapter_missing_from_the_catalog_is_left_out(self):
        guide = chunk(ft="pdf", ch_id=["9S04"], title="Natural Selection Guide", title_np=None,
                      subject={"key1": "", "key2": "", "key3": "", "key4": ""})
        self.assertEqual(cc.build_header(guide, {}, None, None), "Document: Natural Selection Guide")


class FitHeaderTest(unittest.TestCase):
    def test_header_within_budget_is_unchanged(self):
        self.assertEqual(cc.fit_header("a b c", words, 3), "a b c")

    def test_header_over_budget_is_cut_at_a_word_boundary(self):
        self.assertEqual(cc.fit_header("one two three four · five", words, 3), "one two three")

    def test_a_cut_never_leaves_a_dangling_separator(self):
        self.assertEqual(cc.fit_header("one two · three", words, 3), "one two")

    def test_budget_below_one_word_is_refused(self):
        with self.assertRaises(ValueError):
            cc.fit_header("one", words, 0)


if __name__ == "__main__":
    unittest.main()
