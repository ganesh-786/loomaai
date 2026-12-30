"""Tests for appai/common/table_headers.py: where a page's tables are and which row names their columns. Offline."""

import unittest

from appai.common import table_headers
from appai.common.table_headers import (FIRST_ROW, NO_HEADER, POSITION_UNKNOWN, PREVIOUS_PAGE, item_tables,
                                         missing_header)
from appai.common.text_cleaning import clean_transcript_text

BEES = "[Table]\nS.N. | Type | Work\n1. | Drone | Keeps the hive warm\n2. | Queen | Lays eggs\n[End table]"


def tables_of(*raw_pages, first_page=10, sha="f" * 64, cleaned=None):
    """item_tables() for transcript pages with consecutive page numbers; cleaned replaces the cleaned texts."""
    pages = [(first_page + n, clean_transcript_text(raw)[0] if cleaned is None else cleaned[n], raw)
             for n, raw in enumerate(raw_pages)]
    return item_tables(pages, sha)


class PositionTest(unittest.TestCase):
    def test_a_table_is_found_at_its_exact_place(self):
        raw = f"Bees share work.\n{BEES}\nThey dance."
        text = clean_transcript_text(raw)[0]
        table = tables_of(raw)[10][0]
        self.assertEqual(text[table["start"]:table["end"]],
                         "S.N.; Type; Work\n1.; Drone; Keeps the hive warm\n2.; Queen; Lays eggs")
        self.assertEqual((table["header"], table["header_source"], table["rows"], table["columns"]),
                         ("S.N.; Type; Work", FIRST_ROW, 3, 3))

    def test_two_equal_tables_get_two_places(self):
        first, second = tables_of(f"{BEES}\nAgain:\n{BEES}")[10]
        self.assertLess(first["end"], second["start"])

    def test_a_table_that_is_not_in_the_text_has_no_place_and_no_header(self):
        table = tables_of(BEES, cleaned=["Other text."])[10][0]
        self.assertEqual((table["start"], table["end"], table["header"], table["header_source"]),
                         (None, None, None, POSITION_UNKNOWN))

    def test_a_page_without_transcript_is_unknown_and_one_without_tables_is_empty(self):
        self.assertEqual(item_tables([(1, "Layer text.", None), (2, "Read text.", "Read text.")], "f"),
                         {1: None, 2: []})

    def test_an_empty_table_is_left_out(self):
        self.assertEqual(tables_of("Text\n[Table]\n | \n[End table]")[10], [])


class HeaderRuleTest(unittest.TestCase):
    def source(self, rows):
        table = tables_of(f"Text\n[Table]\n{rows}\n[End table]")[10][0]
        return table["header"], table["header_source"]

    def test_an_empty_first_cell_or_a_missing_last_one_is_still_a_header(self):
        self.assertEqual(self.source(" | Land | Water\nMeaning | on land | in water"), ("; Land; Water", FIRST_ROW))
        # 10M12 p7: the book leaves the number column without a name.
        self.assertEqual(self.source("Statements | Reasons\n1. | a = b | given"), ("Statements; Reasons", FIRST_ROW))

    def test_a_gap_between_filled_cells_is_not_a_header(self):
        self.assertEqual(self.source("1 H |  |  | 2 He\n3 Li | 4 Be |  | 10 Ne"), (None, NO_HEADER))

    def test_only_numbers_is_not_a_header_in_either_script(self):
        self.assertEqual(self.source("1 | 2 | 3\nIA | IIA | IIIB"), (None, NO_HEADER))
        self.assertEqual(self.source("१ | २ | ३\nIA | IIA | IIIB"), (None, NO_HEADER))

    def test_a_table_a_person_found_wrong_has_no_header(self):
        sha, page, number = next(iter(table_headers.NOT_A_HEADER))
        raw = f"Text\n{BEES}"
        self.assertEqual(tables_of(raw, first_page=page, sha=sha)[page][number - 1]["header_source"], NO_HEADER)
        self.assertEqual(tables_of(raw, first_page=page, sha="other")[page][number - 1]["header_source"], FIRST_ROW)


class ContinuedTableTest(unittest.TestCase):
    TOP = "Text\n[Table]\nNo | Name\n9 | Fluorine\n[End table]"
    REST = "[Table]\n10 | Neon\n11 | Sodium\n[End table]\nMore text."

    def test_the_header_comes_from_the_page_before(self):
        table = tables_of(self.TOP, self.REST)[11][0]
        self.assertEqual((table["header"], table["header_source"]), ("No; Name", PREVIOUS_PAGE))

    def test_it_passes_over_several_pages_and_over_picture_descriptions(self):
        picture = "\n[Figure description: Picture: a chart [cut off] with labels.]"
        middle = "[Table]\n10 | Neon\n[End table]" + picture
        tables = tables_of(self.TOP + picture, middle, self.REST)
        self.assertEqual([tables[page][0]["header"] for page in (11, 12)], ["No; Name"] * 2)

    def test_it_is_not_continued_when_something_stands_between(self):
        cases = {"text after the table": (self.TOP + "\nText.", self.REST),
                 "a printed answer after it": (self.TOP + "\n[Answer: 50]", self.REST),
                 "text before the next": (self.TOP, "Text\n" + self.REST),
                 "other columns": (self.TOP, "[Table]\nMetal | Use | Price\nIron | nails | low\n[End table]")}
        for name, pages in cases.items():
            with self.subTest(name):
                self.assertEqual(tables_of(*pages)[11][0]["header_source"], FIRST_ROW)

    def test_a_missing_page_breaks_the_table(self):
        pages = [(page, clean_transcript_text(raw)[0], raw) for page, raw in ((10, self.TOP), (12, self.REST))]
        self.assertEqual(item_tables(pages, "f")[12][0]["header_source"], FIRST_ROW)

    def test_a_header_printed_again_is_the_tables_own(self):
        self.assertEqual(tables_of(self.TOP, "[Table]\nNo | Name\n10 | Neon\n[End table]")[11][0]["header_source"],
                         FIRST_ROW)

    def test_the_rest_of_a_table_without_header_has_none(self):
        tables = tables_of("[Table]\n1 H |  | 2 He\n[End table]", "[Table]\nLi | Be | Ne\nNa | Mg | Ar\n[End table]")
        self.assertEqual((tables[11][0]["header"], tables[11][0]["header_source"]), (None, NO_HEADER))


class MissingHeaderTest(unittest.TestCase):
    """missing_header(): what a chunk that covers [start, end) of a text needs."""

    def setUp(self):
        self.text = clean_transcript_text(f"Bees share work.\n{BEES}\nThey dance.")[0]
        self.tables = tables_of(f"Bees share work.\n{BEES}\nThey dance.")[10]

    def need(self, first, last, tables=None):
        start = self.text.index(first)
        return missing_header(self.text, start, self.text.index(last) + len(last), tables or self.tables)

    def test_rows_without_their_header_need_it(self):
        self.assertEqual(self.need("2.; Queen", "They dance."), ("S.N.; Type; Work", FIRST_ROW))
        self.assertEqual(self.need("Type; Work", "Lays eggs"), ("S.N.; Type; Work", FIRST_ROW))  # header cut

    def test_nothing_is_needed_with_the_header_or_without_rows(self):
        self.assertEqual(self.need("S.N.", "warm"), (None, None))
        self.assertEqual(self.need("They", "dance."), (None, None))
        self.assertEqual(self.need("Bees", "S.N.; Type"), (None, None))  # part of the header but no row of data

    def test_a_table_without_header_gives_the_reason(self):
        tables = [dict(self.tables[0], header=None, header_source=NO_HEADER)]
        self.assertEqual(self.need("2.; Queen", "eggs", tables), (None, NO_HEADER))

    def test_a_continued_table_needs_it_from_its_first_row(self):
        tables = [dict(self.tables[0], header="No; Kind; Job", header_source=PREVIOUS_PAGE)]
        self.assertEqual(self.need("S.N.", "warm", tables), ("No; Kind; Job", PREVIOUS_PAGE))

    def test_a_table_without_a_place_is_ignored_here(self):
        self.assertEqual(self.need("2.;", "eggs", [dict(self.tables[0], start=None, end=None)]), (None, None))


if __name__ == "__main__":
    unittest.main()
