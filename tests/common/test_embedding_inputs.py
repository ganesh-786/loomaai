"""Tests for appai/common/embedding_inputs.py: the three texts a chunk can be embedded as. Offline, no model."""

import unittest

from appai.common.embedding_inputs import FULL, TEXT, TITLE, header, passage
from appai.common.embedding_profiles import PROFILES

GEMMA, HORIZON = PROFILES["embeddinggemma-2-int8"], PROFILES["horizon-mml-small-int8"]


def chunk(**changes) -> dict:
    """A textbook chunk with every field the header can use."""
    return {"text": "Genes carry traits.", "title": "Heredity", "title_np": "वंशानुक्रम", "main_subject": "science",
            "main_subject_source": "chapter_id", "grade_lo": 10, "grade_hi": 10, "grade_source": "chapter_id",
            "topics": ["Life Sciences", "Genetics"], "table_header": None, "ch_id": ["10S04"], **changes}


class HeaderTest(unittest.TestCase):
    def test_text_has_no_header_even_when_the_chunk_has_metadata(self):
        self.assertEqual(header(chunk(table_header="Trait; Ratio"), TEXT), ("", []))

    def test_title_holds_both_languages(self):
        self.assertEqual(header(chunk(), TITLE), ("Heredity / वंशानुक्रम", []))

    def test_full_adds_subject_grade_and_topics(self):
        self.assertEqual(header(chunk(), FULL),
                         ("Heredity / वंशानुक्रम", ["science · Grade 10 · Life Sciences · Genetics"]))

    def test_table_columns_come_last_so_they_sit_on_the_rows(self):
        self.assertEqual(header(chunk(table_header="Trait; Ratio"), TITLE)[1], ["Trait; Ratio"])
        self.assertEqual(header(chunk(table_header="Trait; Ratio"), FULL)[1][-1], "Trait; Ratio")

    def test_grade_range(self):
        self.assertIn("Grade 5-8", header(chunk(grade_lo=5, grade_hi=8), FULL)[1][0])

    def test_same_or_missing_titles_are_not_repeated(self):
        for title, title_np, expected in (("A", "A", "A"), ("A", None, "A"), (None, "क", "क"), ("A", "  ", "A"),
                                          (None, None, "")):
            with self.subTest(title=title, title_np=title_np):
                self.assertEqual(header(chunk(title=title, title_np=title_np), TITLE)[0], expected)

    def test_line_breaks_in_metadata_become_spaces(self):
        self.assertEqual(header(chunk(title="Two\n lines", title_np=None), TITLE)[0], "Two lines")

    def test_missing_fields_leave_no_gaps(self):
        bare = {"text": "x", "title": "A"}  # a video chunk has no main_subject, topics or table_header yet
        self.assertEqual(header(bare, FULL), ("A", []))
        self.assertEqual(header(chunk(topics=[], grade_lo=None, grade_hi=None), FULL)[1], ["science"])

    def test_values_known_only_from_chapter_links_are_left_out(self):
        # Chapter links have been used as relevance labels: embedding them would let a model find its own answer key.
        linked = "linked_chapters"
        self.assertEqual(header(chunk(grade_source=linked), FULL)[1], ["science · Life Sciences · Genetics"])
        self.assertEqual(header(chunk(main_subject_source=linked), FULL)[1], ["Grade 10 · Life Sciences · Genetics"])

    def test_chapter_ids_are_never_embedded(self):
        prefix, text = passage(chunk(), FULL, HORIZON)
        self.assertNotIn("10S04", prefix + text)

    def test_unknown_variant_is_refused(self):
        with self.assertRaisesRegex(ValueError, "variant"):
            header(chunk(), "everything")


class PassageTest(unittest.TestCase):
    def test_text_is_what_was_embedded_before_variants_existed(self):
        for profile in PROFILES.values():
            with self.subTest(profile.name):
                self.assertEqual(passage(chunk(), TEXT, profile), (profile.passage_prefix, "Genes carry traits."))

    def test_gemma_gets_the_title_in_its_own_slot(self):
        self.assertEqual(passage(chunk(table_header="Trait; Ratio"), TITLE, GEMMA),
                         ("title: Heredity / वंशानुक्रम | text: ", "Trait; Ratio\nGenes carry traits."))

    def test_other_models_get_the_title_as_the_first_line(self):
        self.assertEqual(passage(chunk(), FULL, HORIZON),
                         ("", "Heredity / वंशानुक्रम\nscience · Grade 10 · Life Sciences · Genetics\nGenes carry traits."))

    def test_both_models_get_the_same_words_in_the_same_order(self):
        for variant in (TITLE, FULL):
            item = chunk(table_header="Trait; Ratio")
            gemma = "".join(passage(item, variant, GEMMA)).replace("title: ", "").replace(" | text: ", "\n")
            self.assertEqual(gemma, "".join(passage(item, variant, HORIZON)))

    def test_gemma_without_a_title_says_none(self):
        self.assertEqual(passage(chunk(title=None, title_np=None), TITLE, GEMMA)[0], GEMMA.passage_prefix)

    def test_braces_in_a_title_are_kept(self):
        self.assertEqual(passage(chunk(title="Set {1, 2}", title_np=None), TITLE, GEMMA)[0],
                         "title: Set {1, 2} | text: ")

    def test_a_context_header_is_used_as_before_and_never_doubled(self):
        contextual = chunk(context="Science · Grade 10")
        self.assertEqual(passage(contextual, TEXT, HORIZON), ("", "Science · Grade 10\nGenes carry traits."))
        with self.assertRaisesRegex(ValueError, "context"):
            passage(contextual, TITLE, HORIZON)


if __name__ == "__main__":
    unittest.main()
