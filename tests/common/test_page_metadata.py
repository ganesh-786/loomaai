"""Tests for appai/common/page_metadata.py: Looma metadata and provenance on each page record (fork issue #4).

Run: python -m unittest discover -s tests -t .   (offline)
"""

import unittest

from appai.common.page_metadata import (SCHEMA, book_titles, build_page_record, chapter_grade, chapter_numbers,
                                        chapter_prefix, clean_title, item_grade, item_grades, item_subjects,
                                        main_subject, metadata_issues, normalize_ch_ids, page_validation,
                                        subject_map, topic_path,
                                        parse_grade, printed_page_offset, resolve_printed_page)
from appai.common.transcripts import TranscriptPage

GENE_GUIDE = {"_id": "5dd481b75c9304f25c311abd", "﻿cl_lo": 9, "cl_hi": 10, "cl_lo": 9, "key1": "Science",
              "key2": "Biology", "key3": "Cells", "key4": "DNA", "ft": "pdf", "dn": "Gene Expression Guide",
              "fp": "../content/PhET/", "fn": "gene_expression_essentials_guide.pdf", "lang": "en",
              "ch_id": ["10S04", "8S03"]}
NATURAL_SELECTION = {"_id": "6426ffa474f612aec9318a2a", "cl_lo": 0, "cl_hi": 0, "ft": "pdf",
                     "dn": "Natural Selection Guide", "lang": "en", "ch_id": ["9S04", "10S04", "11SS04.01"]}
CHAPTER = {"_id": "66cfa53deffa289e1ea97541", "ft": "chapter", "ID": "10S04", "dn": "Heredity",
           "ndn": "वंशानुक्रम", "key1": "Science", "key2": "Biology", "key3": "Other Biology",
           "key4": "Evolution", "lang": "en"}


class GradeTest(unittest.TestCase):
    def test_parse_grade_accepts_looma_types_within_grades_1_to_12(self):
        self.assertEqual([parse_grade(v) for v in (9, "10", 9.0, " 3 ")], [9, 10, 9, 3])

    def test_parse_grade_treats_zero_out_of_range_and_text_as_unset(self):
        self.assertEqual([parse_grade(v) for v in (0, 13, "", None, "ten", 9.5)], [None] * 6)

    def test_chapter_grade_comes_from_the_chapter_id(self):
        self.assertEqual([chapter_grade(c) for c in ("10S04", "11SS04.01", "5SS07.03", "1EN01")], [10, 11, 5, 1])

    def test_unparseable_chapter_id_has_no_grade(self):
        self.assertEqual([chapter_grade(c) for c in ("bad", None, "")], [None, None, None])

    def test_chapter_item_uses_its_id(self):
        grade = item_grade(CHAPTER)
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (10, 10, "chapter_id"))

    def test_pdf_with_valid_grades_uses_them_and_the_bom_key_agrees(self):
        grade = item_grade(GENE_GUIDE)
        self.assertEqual((grade["lo"], grade["hi"], grade["source"], grade["conflict"]), (9, 10, "activity_cl", False))
        self.assertEqual(grade["raw"], {"cl_lo": 9, "cl_hi": 10, "﻿cl_lo": 9})

    def test_zero_grades_fall_back_to_the_linked_chapters(self):
        grade = item_grade(NATURAL_SELECTION)
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (9, 11, "linked_chapters"))
        self.assertEqual(grade["raw"], {"cl_lo": 0, "cl_hi": 0})

    def test_conflicting_plain_and_bom_keys_are_not_trusted(self):
        grade = item_grade({"ft": "pdf", "cl_lo": 5, "﻿cl_lo": 7, "cl_hi": 8})
        self.assertEqual((grade["lo"], grade["source"], grade["conflict"]), (None, "none", True))

    def test_string_grades_are_read(self):
        grade = item_grade({"ft": "worksheet", "cl_lo": "3", "cl_hi": "5"})
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (3, 5, "activity_cl"))

    def test_low_above_high_is_not_trusted(self):
        grade = item_grade({"ft": "pdf", "cl_lo": 8, "cl_hi": 3, "ch_id": "6S01"})
        self.assertEqual((grade["lo"], grade["hi"], grade["source"]), (6, 6, "linked_chapters"))

    def test_no_grade_anywhere_is_none(self):
        grade = item_grade({"ft": "pdf"})
        self.assertEqual((grade["lo"], grade["hi"], grade["source"], grade["raw"]), (None, None, "none", {}))


class ChapterIdsTest(unittest.TestCase):
    def test_chapter_item_lists_its_own_id(self):
        self.assertEqual(normalize_ch_ids(CHAPTER), ["10S04"])

    def test_pdf_ch_id_string_list_duplicates_and_missing(self):
        self.assertEqual(normalize_ch_ids({"ft": "pdf", "ch_id": "8S03"}), ["8S03"])
        self.assertEqual(normalize_ch_ids({"ft": "pdf", "ch_id": ["10S04", "8S03", "10S04", 5]}), ["10S04", "8S03"])
        self.assertEqual(normalize_ch_ids({"ft": "pdf"}), [])


def footer_lines(pages_and_numbers):
    return [{"page_index": index, "line": f"Science and Technology, Grade 10 {number}", "rule": "running_line"}
            for index, number in pages_and_numbers]


class PrintedPageTest(unittest.TestCase):
    PDF_PAGES = list(range(77, 115))

    def test_offset_with_enough_agreeing_votes_is_accepted(self):
        # Pilot probe: the footer number survives OCR on a few pages only; offset 4 got 4 votes.
        removed = footer_lines([(0, 73), (19, 92), (32, 105), (37, 110)])
        removed.append({"page_index": 5, "line": "2", "rule": "page_number"})
        vote = printed_page_offset(removed, self.PDF_PAGES)
        self.assertEqual((vote["offset"], vote["votes"]), (4, 4))

    def test_a_number_on_most_footer_lines_is_footer_text_not_a_page_number(self):
        # Pilot: "Grade 10" is on all 38 footers; its 10 voted pdf_page - 10 on every page and collided with
        # OCR digit fragments, so offset 4 (4 votes) lost to a 3-vote runner-up before this rule.
        removed = footer_lines([(27, 100), (29, 102), (31, 104), (32, 105)])  # offset 4, four votes
        removed += [{"page_index": 23, "line": "Science and Technology, Grade 10", "rule": "running_line"},
                    {"page_index": 20, "line": "Science and Technology, Grade 10 7", "rule": "running_line"},
                    {"page_index": 15, "line": "2 Science and Technology, Grade 10", "rule": "running_line"}]
        # Counting the "10" too, offset 90 gets 3 votes (pdf 100 - 10, 97 - 7, 92 - 2) and offset 4 is refused.
        vote = printed_page_offset(removed, self.PDF_PAGES)
        self.assertEqual((vote["offset"], vote["votes"]), (4, 4))
        self.assertEqual(vote["ignored_numbers"], [10])

    def test_truncated_page_numbers_do_not_vote(self):
        # Catalog run, chapter "Motion and Force": OCR kept only the last digits of printed 170, 174, 177, 184
        # ("0", "m4", "7", "14"), which all voted for offset 174 and gave 26 wrong printed pages.
        pdf_pages = list(range(171, 201))
        removed = [{"page_index": p - 171, "line": line, "rule": "running_line"} for p, line in (
            (174, "0 Science and Technology, Grade 10"), (178, "m4 Science and Technology, Grade 10"),
            (181, "Science and Technology, Grade 10 7"), (188, "14 Science and Technology, Grade 10"))]
        self.assertIsNone(printed_page_offset(removed, pdf_pages)["offset"])

    def test_too_few_votes_give_no_offset(self):
        self.assertIsNone(printed_page_offset(footer_lines([(0, 73), (19, 92)]), self.PDF_PAGES)["offset"])

    def test_a_close_runner_up_gives_no_offset(self):
        removed = footer_lines([(0, 73), (1, 74), (2, 75), (3, 77), (4, 78)])  # offset 4 x3, offset 3 x2
        self.assertIsNone(printed_page_offset(removed, self.PDF_PAGES)["offset"])

    def test_transcript_page_number_wins(self):
        self.assertEqual(resolve_printed_page(77, "73", {"offset": 9}), (73, "transcript"))

    def test_footer_offset_is_used_without_a_transcript_number(self):
        self.assertEqual(resolve_printed_page(109, None, {"offset": 4}), (105, "footer_offset"))
        self.assertEqual(resolve_printed_page(109, "iv", {"offset": 4}), (105, "footer_offset"))

    def test_no_number_and_no_offset_or_a_non_positive_result_is_none(self):
        self.assertEqual(resolve_printed_page(3, None, {"offset": None}), (None, "none"))
        self.assertEqual(resolve_printed_page(3, None, {"offset": 4}), (None, "none"))


class BuildPageRecordTest(unittest.TestCase):
    def record(self, transcript=None, **overrides):
        values = dict(run_id="pdfingest-test", item=CHAPTER, base={"collection": "activities",
                      "source_id": CHAPTER["_id"], "title": "Heredity"}, lang="en",
                      relative_path="textbooks/Class10/Science/Science_10_0016.pdf", file_sha256="f" * 64,
                      pdf_page=77, printed_page=(73, "transcript"), text="Heredity text",
                      fallback_reason=None if transcript else "transcript_unreviewed", transcript=transcript,
                      cleaning={"lines_removed": 1})
        values.update(overrides)
        return build_page_record(**values)

    def test_text_layer_record_carries_source_looma_fields_and_is_unchecked(self):
        record = self.record()
        self.assertEqual(record["schema"], SCHEMA)
        self.assertEqual(record["record_id"], "66cfa53deffa289e1ea97541:en:p77")
        self.assertEqual(record["source"], {"collection": "activities", "item_id": CHAPTER["_id"], "ft": "chapter",
                                            "file": "textbooks/Class10/Science/Science_10_0016.pdf",
                                            "file_sha256": "f" * 64, "pdf_page": 77, "printed_page": 73,
                                            "printed_page_source": "transcript"})
        self.assertEqual(record["looma"]["ch_id"], ["10S04"])
        self.assertEqual(record["looma"]["subject"], {"key1": "Science", "key2": "Biology",
                                                      "key3": "Other Biology", "key4": "Evolution"})
        self.assertEqual((record["looma"]["dn"], record["looma"]["ndn"]), ("Heredity", "वंशानुक्रम"))
        self.assertEqual(record["looma"]["grade"]["source"], "chapter_id")
        self.assertEqual((record["text_method"], record["review_status"], record["checked"]),
                         ("text_layer", "unchecked", False))
        self.assertIsNone(record["transcript"])
        self.assertEqual(record["quality"], {"chars": 13, "words": 2})

    def test_approved_transcript_record_is_checked_and_traceable(self):
        page = TranscriptPage(run="D", model="claude-opus-5-5", review_status="approved", file="f.pdf",
                              file_sha256="f" * 64, page=77, text="raw", printed_page="73", line_no=1)
        record = self.record(transcript=page)
        self.assertEqual((record["text_method"], record["review_status"], record["checked"]),
                         ("transcript", "approved", True))
        self.assertEqual(record["transcript"], {"run": "D", "model": "claude-opus-5-5", "review_status": "approved",
                                                "line": 1})

    def test_unreviewed_transcript_is_not_checked(self):
        page = TranscriptPage(run="D", model=None, review_status="unreviewed", file="f.pdf", file_sha256="f" * 64,
                              page=77, text="raw", printed_page=None, line_no=3)
        self.assertFalse(self.record(transcript=page)["checked"])

    def test_missing_language_is_recorded_as_unknown_in_the_id(self):
        self.assertEqual(self.record(lang=None)["record_id"], "66cfa53deffa289e1ea97541:unknown:p77")


SUBJECTS = {"10S": "science", "8S": "science", "9S": "science", "5SS": "social studies", "10M": "math"}


class GradeSetTest(unittest.TestCase):  # problem 1: a curated range that leaves out a linked chapter's grade
    def test_a_linked_chapter_grade_outside_the_curated_range_is_added_and_the_range_kept(self):
        item = dict(GENE_GUIDE, cl_lo=8, cl_hi=8, ch_id=["10S04"])
        item.pop("\ufeffcl_lo")
        self.assertEqual(item_grades(item, item_grade(item)), {"grades": [8, 10], "linked": [10],
                                                               "sources": ["activity_cl", "linked_chapters"]})
        self.assertEqual(item_grade(item)["lo"], 8)  # the curated value itself is never changed

    def test_linked_grades_inside_the_curated_range_add_nothing(self):
        grades = item_grades(dict(GENE_GUIDE, ch_id=["10S04"]), item_grade(GENE_GUIDE))
        self.assertEqual((grades["grades"], grades["sources"]), ([9, 10], ["activity_cl"]))

    def test_a_chapter_has_its_own_grade(self):
        self.assertEqual(item_grades(CHAPTER, item_grade(CHAPTER)),
                         {"grades": [10], "linked": [10], "sources": ["chapter_id"]})

    def test_no_grade_anywhere_gives_an_empty_set(self):
        item = {"ft": "pdf", "ch_id": []}
        self.assertEqual(item_grades(item, item_grade(item)), {"grades": [], "linked": [], "sources": []})


class SubjectTest(unittest.TestCase):  # problem 5: subject from the chapter's textbook, keys kept as stored
    def test_chapter_prefix(self):
        self.assertEqual([chapter_prefix(v) for v in ("10S04", "5SS07.03", "10M01", "S04", None)],
                         ["10S", "5SS", "10M", None, None])

    def test_a_chapter_gets_its_textbook_subject(self):
        self.assertEqual(item_subjects(CHAPTER, SUBJECTS), {"subjects": ["science"], "source": "chapter_id"})

    def test_a_pdf_gets_the_subjects_of_its_linked_chapters(self):
        item = dict(NATURAL_SELECTION, ch_id=["9S04", "5SS07.03", "99X01"])
        self.assertEqual(item_subjects(item, SUBJECTS), {"subjects": ["science", "social studies"],
                                                         "source": "linked_chapters"})

    def test_an_unknown_prefix_gives_no_subject(self):
        self.assertEqual(item_subjects(CHAPTER, {}), {"subjects": [], "source": "none"})

    def test_the_subject_map_comes_from_textbooks_and_refuses_a_prefix_with_two_subjects(self):
        rows = [{"prefix": "10S", "subject": "science"}, {"prefix": "10S", "subject": "science"},
                {"prefix": "9X", "subject": "math"}, {"prefix": "9X", "subject": "english"}, {"prefix": "7S"}]
        mapping, problems = subject_map(rows)
        self.assertEqual(mapping, {"10S": "science"})
        self.assertEqual(problems, [{"prefix": "7S", "reason": "no_subject", "subjects": []},
                                    {"prefix": "9X", "reason": "ambiguous", "subjects": ["english", "math"]}])


class MetadataIssuesTest(unittest.TestCase):  # problems 1, 2, 3 and 5 reported, never silently fixed
    def issues(self, item, subjects=SUBJECTS):
        grade = item_grade(item)
        return metadata_issues(item, grade, item_grades(item, grade), item_subjects(item, subjects))

    def test_a_clean_chapter_has_no_issue(self):
        self.assertEqual(self.issues(CHAPTER), [])

    def test_each_curation_problem_is_named(self):
        excluded = dict(GENE_GUIDE, cl_lo=8, cl_hi=8, ch_id=["10S04"])
        excluded.pop("\ufeffcl_lo")
        self.assertEqual(self.issues(excluded), ["curated_grade_excludes_linked_chapter"])
        self.assertEqual(self.issues(dict(GENE_GUIDE, cl_lo=7)), ["grade_key_conflict"])  # BOM twin says 9
        self.assertIn("lang_missing", self.issues(dict(GENE_GUIDE, lang=None)))
        self.assertIn("subject_keys_empty", self.issues(dict(GENE_GUIDE, key1=None, key2="", key3=None, key4=None)))
        self.assertEqual(self.issues(dict(CHAPTER, key1="Math")), ["chapter_key1_differs_from_textbook_subject"])
        self.assertEqual(self.issues(CHAPTER, subjects={}), ["subject_missing"])
        self.assertEqual(self.issues({"ft": "pdf", "lang": "en", "key1": "Science"}), ["grade_missing",
                                                                                       "subject_missing"])

    def test_two_names_of_one_subject_are_not_an_issue(self):
        # corpus v4 (2026-12-26): 296 of 299 maths pages were flagged only because key1 says "Mathematics", not "math".
        maths = dict(CHAPTER, ID="10M02", key1="Mathematics", key2="Arithmetic")
        self.assertEqual(self.issues(maths), [])
        for prefix, subject in (("10EN", "english"), ("10N", "nepali")):  # 407 chapters say "Language"
            language = dict(CHAPTER, ID=f"{prefix}01", key1="Language")
            self.assertEqual(self.issues(language, subjects={prefix: subject}), [])
        self.assertEqual(self.issues(dict(CHAPTER, key1="Language")), ["chapter_key1_differs_from_textbook_subject"])

    def test_untidy_titles_and_misspelled_topics_are_reported(self):
        self.assertEqual(self.issues(dict(CHAPTER, dn="Classification of  Living Beings")), ["title_untidy"])
        self.assertEqual(self.issues(dict(CHAPTER, ndn="विपत् पहिचान गरौं :")), ["title_untidy"])
        self.assertEqual(self.issues(dict(CHAPTER, key3="Electroagnetism")), ["topic_misspelled"])
        self.assertEqual(self.issues(dict(CHAPTER, key2="biology")), [])  # letter case alone is not worth a report

    def test_a_finer_pdf_key1_is_not_an_issue(self):
        self.assertEqual(self.issues(dict(GENE_GUIDE, key1="Physics", ch_id=["10S04"])), [])  # part of science


class RecordAdditionsTest(unittest.TestCase):
    def record(self, item=GENE_GUIDE, lang="en", **extra):
        return build_page_record(run_id="r", item=item, base={"collection": "activities", "source_id": "x",
                                 "title": item.get("dn")}, lang=lang, relative_path="PhET/g.pdf", file_sha256="f" * 64,
                                 pdf_page=1, printed_page=(None, "none"), text="Some text", fallback_reason=None,
                                 transcript=None, cleaning={}, **extra)

    def test_new_fields_sit_next_to_the_unchanged_curated_ones(self):
        record = self.record(subject_by_prefix=SUBJECTS)
        looma = record["looma"]
        self.assertEqual(looma["grade"], item_grade(GENE_GUIDE))
        self.assertEqual((looma["grades"], looma["grades_source"], looma["linked_chapter_grades"]),
                         ([8, 9, 10], ["activity_cl", "linked_chapters"], [8, 10]))
        self.assertEqual((looma["subjects"], looma["subject_source"]), (["science"], "linked_chapters"))
        self.assertEqual((looma["lang_source"], looma["lang_raw"]), ("activity", "en"))
        self.assertEqual(looma["issues"], ["curated_grade_excludes_linked_chapter"])  # 8S03 is grade 8
        self.assertEqual((record["duplicate_group"], record["text_check"]), (None, None))
        self.assertEqual(record["validation"], {"status": "flagged",
                                                "flags": ["curated_grade_excludes_linked_chapter"]})

    def test_a_detected_language_is_recorded_with_its_source(self):
        looma = self.record(item=dict(GENE_GUIDE, lang=None), lang="en", lang_source="detected_script")["looma"]
        self.assertEqual((looma["lang"], looma["lang_source"], looma["lang_raw"]), ("en", "detected_script", None))

    def test_a_chapter_edition_is_the_language_source(self):
        looma = self.record(item=CHAPTER, lang="np", subject_by_prefix=SUBJECTS)["looma"]
        self.assertEqual((looma["lang"], looma["lang_source"], looma["lang_raw"]), ("np", "edition", "en"))


class CleanTitleTest(unittest.TestCase):  # derived titles for display and embedding; dn/ndn stay as stored
    def test_spaces_and_trailing_punctuation_are_tidied(self):
        self.assertEqual(clean_title("Classification of  Living Beings"), "Classification of Living Beings")
        self.assertEqual(clean_title(" विपत् पहिचान गरौं : "), "विपत् पहिचान गरौं")
        self.assertEqual(clean_title("Heat\u00a0and\nLight -"), "Heat and Light")

    def test_meaningful_punctuation_and_devanagari_signs_stay(self):
        for title in ("What is force?", "pH Scale (Basics)", "दुःख", "नेपाल सरकारः", "Faraday's Law Guide"):
            self.assertEqual(clean_title(title), title)

    def test_no_title_is_none(self):
        self.assertEqual([clean_title(v) for v in (None, "", "  ", ":", 5)], [None] * 5)


class TopicPathTest(unittest.TestCase):  # key2-key4 tidied; the keys themselves stay as stored
    def topics(self, *keys):
        return topic_path(dict(zip(("key2", "key3", "key4"), keys)))

    def test_letter_case_blanks_and_known_typos_are_tidied(self):
        self.assertEqual(self.topics("physics", None, ""), ["Physics"])
        self.assertEqual(self.topics("Physics", "Electroagnetism", "Wave"), ["Physics", "Electromagnetism", "Wave"])
        self.assertEqual(self.topics("Numbers ", "Date and time", "DNA"), ["Numbers", "Date and Time", "DNA"])

    def test_a_catch_all_becomes_its_topic_and_repeats_are_dropped(self):
        self.assertEqual(self.topics("Biology", "Other Biology", "Evolution"), ["Biology", "Evolution"])
        self.assertEqual(self.topics("Technology", "Other Innovations", None), ["Technology", "Innovations"])
        self.assertEqual(self.topics("Community", "Other", None), ["Community"])

    def test_no_keys_give_an_empty_path(self):
        self.assertEqual((self.topics(), topic_path({"key2": 5})), ([], []))


class MainSubjectTest(unittest.TestCase):  # one subject per item for a filter; "subjects" keeps every linked one
    def subject(self, item, subjects=SUBJECTS):
        return main_subject(item, item_subjects(item, subjects))

    def test_a_chapter_takes_its_textbook_not_key1(self):
        self.assertEqual(self.subject(dict(CHAPTER, ID="10S08", key1="Math")), ("science", "chapter_id"))

    def test_a_pdf_takes_its_own_key1_so_a_stray_link_adds_no_subject(self):
        isotopes = dict(GENE_GUIDE, ch_id=["10S04", "9EN08"])
        subjects = dict(SUBJECTS, **{"9EN": "english"})
        self.assertEqual(item_subjects(isotopes, subjects)["subjects"], ["english", "science"])
        self.assertEqual(self.subject(isotopes, subjects), ("science", "key1"))
        self.assertEqual(self.subject(dict(GENE_GUIDE, key1="Mathematics")), ("math", "key1"))

    def test_without_key1_one_linked_subject_is_used_and_two_are_not_guessed(self):
        self.assertEqual(self.subject(dict(GENE_GUIDE, key1=None)), ("science", "linked_chapters"))
        self.assertEqual(self.subject(dict(GENE_GUIDE, key1="", ch_id=["10S04", "5SS07.03"])), (None, "none"))
        self.assertEqual(self.subject({"ft": "pdf"}), (None, "none"))

    def test_language_means_the_linked_english_or_nepali_book(self):
        subjects = {"9EN": "english", "9N": "nepali", "9S": "science"}
        item = dict(GENE_GUIDE, key1="Language")
        self.assertEqual(self.subject(dict(item, ch_id=["9EN01", "9S01"]), subjects), ("english", "linked_chapters"))
        self.assertEqual(self.subject(dict(item, ch_id=["9S01"]), subjects), (None, "none"))
        self.assertEqual(self.subject(dict(item, ch_id=["9EN01", "9N01"]), subjects), (None, "none"))


class BookTest(unittest.TestCase):
    def test_chapter_numbers_come_from_the_id(self):
        self.assertEqual([chapter_numbers(v) for v in ("10S04", "5SS07.03", "Glossary", None)],
                         [(4, None), (7, 3), (None, None), (None, None)])

    def test_book_titles_are_tidied_per_edition(self):
        books = [{"prefix": "10M", "dn": "Grade 10 Math", "ndn": "कक्षा 10  गणित"}, {"prefix": "5SS", "dn": ""},
                 {"dn": "no prefix"}]
        self.assertEqual(book_titles(books), {"10M": {"en": "Grade 10 Math", "np": "कक्षा 10 गणित"},
                                              "5SS": {"en": None, "np": None}})


class DerivedBlockTest(unittest.TestCase):
    BOOKS = {"10S": {"en": "Grade 10 Science", "np": "कक्षा 10 बिज्ञान"}}

    def derived(self, item, lang="en", **extra):
        extra.setdefault("book_by_prefix", self.BOOKS)
        record = build_page_record(run_id="r", item=item, base={"collection": "activities", "source_id": "x",
                                   "title": item.get("dn")}, lang=lang, relative_path="f.pdf", file_sha256="f" * 64,
                                   pdf_page=1, printed_page=(None, "none"), text="Some text", fallback_reason=None,
                                   transcript=None, cleaning={}, subject_by_prefix=SUBJECTS, **extra)
        self.assertIsNone(record["sample_check"])  # the ingest fills it for a run with a passed or failed check
        return record

    def test_a_chapter_gets_clean_titles_topics_and_its_place_in_the_book(self):
        item = dict(CHAPTER, dn="Heredity :")
        record = self.derived(item)
        self.assertEqual(record["derived"], {
            "title_en": "Heredity", "title_np": "वंशानुक्रम", "main_subject": "science",
            "main_subject_source": "chapter_id", "topics": ["Biology", "Evolution"], "book_title_en": "Grade 10 Science",
            "book_title_np": "कक्षा 10 बिज्ञान", "chapter_no": 4, "lesson_no": None, "content_source": None})
        self.assertEqual((record["looma"]["dn"], record["looma"]["subject"]["key3"]), ("Heredity :", "Other Biology"))

    def test_a_pdf_has_a_source_but_no_book(self):
        derived = self.derived(dict(GENE_GUIDE, src=" PhET "))["derived"]
        self.assertEqual((derived["content_source"], derived["topics"]), ("PhET", ["Biology", "Cells", "DNA"]))
        self.assertEqual([derived[k] for k in ("book_title_en", "book_title_np", "chapter_no", "lesson_no")],
                         [None] * 4)  # a linked chapter's number must not look like the PDF's own

    def test_missing_values_are_null_not_guessed(self):
        derived = self.derived({"ft": "pdf", "src": ""}, book_by_prefix=None)["derived"]
        self.assertEqual({k: v for k, v in derived.items() if v}, {"main_subject_source": "none"})


class ValidationTest(unittest.TestCase):  # problem 7: machine checks, kept apart from the human "checked" flag
    def record(self, **fields):
        base = {"text": "Some text", "text_method": "text_layer", "cleaning": {}, "text_check": None,
                "looma": {"issues": []}}
        base.update(fields)
        return base

    def test_a_clean_page_passes(self):
        self.assertEqual(page_validation(self.record()), {"status": "passed", "flags": []})

    def test_text_problems_are_flagged(self):
        emptied = self.record(text="", cleaning={"low_devanagari": {"letters": 120, "devanagari_share": 0.1}})
        self.assertEqual(page_validation(emptied)["flags"], ["empty_text", "low_devanagari"])
        scraps = self.record(text="", cleaning={"ocr_fragments": {"lines": 30, "short_lines": 20}})
        self.assertEqual(page_validation(scraps)["flags"], ["empty_text", "ocr_fragments"])
        ocr = self.record(text_method="ocr", cleaning={"ocr_fragments": {"lines": 30, "short_lines": 20}},
                          text_check={"trigger": "empty", "used": True})
        self.assertEqual(page_validation(ocr)["flags"], ["ocr_text"])  # the text layer's problem is solved
        kept = self.record(text_check={"trigger": "garbage", "used": False})
        self.assertEqual(page_validation(kept), {"status": "flagged", "flags": ["text_layer_garbage"]})

    def test_metadata_issues_are_flagged_too(self):
        flags = page_validation(self.record(looma={"issues": ["lang_missing"]}))["flags"]
        self.assertEqual(flags, ["lang_missing"])


if __name__ == "__main__":
    unittest.main()
