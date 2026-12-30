"""Tests for appai/common/chunking.py: gates G1-G6. Offline; uses a 1-word-1-token tokenizer."""

import random
import re
import unittest

from langchain_text_splitters import RecursiveCharacterTextSplitter

from appai.common.chunk_sources import PDF, VIDEO, SourceItem
from appai.common.chunking import (PDF_BREAK, ChunkConfig, ChunkError, TokenCounter, _document, _split,
                                   build_chunk_chain, locate, pdf_segments)
from tests.chunk_support import make_tokenizer_file, page_row, video_row
from tests.support import temp_dir


def pdf_item(pages, item_id="a" * 24):
    rows = [page_row(number, text, item_id) for number, text in pages]
    return SourceItem(PDF, item_id, "en", rows)


def video_item(text, **extra):
    row = video_row(text=text, **extra)
    return SourceItem(VIDEO, row["video_id"], row["lang"], [row])


def words(text):
    return re.findall(r"\S+", text)


class ChunkCase(unittest.TestCase):
    def setUp(self):
        self.dir = temp_dir(self)

    def chain(self, target=30, overlap=8, max_tokens=40, prefix=""):
        counter = TokenCounter(make_tokenizer_file(self.dir), max_tokens, prefix)
        return build_chunk_chain(ChunkConfig("test", target, overlap), counter)


class TokenCounterTest(ChunkCase):
    def test_counts_prefix_and_special_tokens(self):
        counter = TokenCounter(make_tokenizer_file(self.dir), 40, "passage: ")
        self.assertEqual(counter.full("one two"), 2 + 2 + 2)  # 2 special, "passage" ":", 2 words

    def test_truncation_saved_in_the_tokenizer_file_is_switched_off(self):
        # mpnet's own tokenizer.json truncates at 128 and pads to 128
        counter = TokenCounter(make_tokenizer_file(self.dir, truncate_at=128), 384, "")
        self.assertEqual((counter.full("w " * 300), counter.full("w")), (302, 3))

    def test_settings_that_cannot_hold_are_refused(self):
        # 2 special tokens leave 28 of 30 for text, so an overlap of 28 would never move forward
        for bad in (dict(target=41), dict(overlap=28), dict(target=2, overlap=0), dict(overlap=-1)):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.chain(**bad)

    def test_target_may_equal_the_model_limit(self):
        self.assertEqual(len(self.chain(target=40).invoke(video_item("Genes are units."))), 1)


class LimitGuardTest(ChunkCase):
    def test_a_chunk_over_the_model_limit_is_refused_not_truncated(self):
        counter = TokenCounter(make_tokenizer_file(self.dir), 10, "")
        with self.assertRaises(ChunkError):
            _document(video_item("x"), "video-v1", "w " * 9, 1, 1, counter, {})


class RoutingTest(ChunkCase):
    def test_each_kind_goes_to_its_own_chunker(self):
        chain = self.chain()
        pdf = chain.invoke(pdf_item([(77, "Cells divide. They grow.")]))
        video = chain.invoke(video_item("Genes are units.\nDNA holds them."))
        self.assertEqual({d.metadata["source_type"] for d in pdf}, {"pdf"})
        self.assertEqual({d.metadata["source_type"] for d in video}, {"video"})
        self.assertEqual({d.metadata["chunker"].split(":")[0] for d in pdf + video}, {"pdf-v2", "video-v2"})

    def test_unknown_kind_raises(self):
        with self.assertRaises(ChunkError):
            self.chain().invoke(SourceItem("audio", "x", "en", []))


class SentenceTest(unittest.TestCase):
    def units(self, text):
        return re.split(PDF_BREAK, text)

    def test_abbreviations_enumerators_and_decimals_do_not_split(self):
        for text in ("Dr. Dann said so.", "See Fig. 4.2 here.", "i. Make a cell.", "2. Copy it.", "It is 3.2 long.",
                     "The U.S. Army left."):
            with self.subTest(text):
                self.assertEqual(self.units(text), [text])

    def test_english_and_nepali_sentences_split(self):
        self.assertEqual(self.units("One here. Two here? Three!"), ["One here.", "Two here?", "Three!"])
        self.assertEqual(self.units("बिरुवा बढ्छ। पानी चाहिन्छ।"), ["बिरुवा बढ्छ।", "पानी चाहिन्छ।"])

    def test_list_items_and_paragraphs_split(self):
        self.assertEqual(self.units("Method\ni. Take paper\nii. Fold it\n\nResult"),
                         ["Method", "i. Take paper", "ii. Fold it", "Result"])

    def test_hard_wrapped_line_stays_one_sentence(self):
        self.assertEqual(self.units("the number\nof cells"), ["the number\nof cells"])


class PdfChunkTest(ChunkCase):
    def test_sentence_crossing_a_page_stays_whole_and_lists_both_pages(self):
        docs = self.chain().invoke(pdf_item([(77, "Organisms have millions of"), (78, "genes in chromosomes.")]))
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["pdf_pages"], [77, 78])
        self.assertEqual(words(docs[0].page_content), words("Organisms have millions of genes in chromosomes."))

    def test_clean_page_end_starts_a_new_chunk(self):
        docs = self.chain().invoke(pdf_item([(1, "Aa " * 9 + "end."), (2, "Bb " * 9 + "end.")]))
        self.assertEqual([d.metadata["pdf_pages"] for d in docs], [[1], [2]])

    def test_clean_page_end_is_never_crossed_even_by_short_pages(self):
        docs = self.chain().invoke(pdf_item([(1, "Short."), (2, "Also short.")]))
        self.assertEqual([(d.page_content, d.metadata["pdf_pages"]) for d in docs],
                         [("Short.", [1]), ("Also short.", [2])])

    def test_neighbouring_chunks_of_a_page_share_whole_sentences(self):
        sentences = [f"Fact {i} is here." for i in range(20)]  # 5 tokens each
        docs = self.chain(overlap=12).invoke(pdf_item([(1, " ".join(sentences))]))
        split = [re.split(PDF_BREAK, d.page_content) for d in docs]
        self.assertGreater(len(docs), 1)
        for left, right in zip(split, split[1:]):
            self.assertTrue(set(left + right) <= set(sentences))
            self.assertEqual(len(set(left) & set(right)), 2)

    def test_chunks_do_not_end_at_an_abbreviation_or_enumerator(self):
        text = " ".join(f"See Fig. {i} by Dr. Dann for it." for i in range(20)) + "\n2. Copy it."
        for doc in self.chain(overlap=0).invoke(pdf_item([(1, text)])):
            self.assertRegex(doc.page_content, r"it\.$")

    def test_chunks_of_a_crossing_segment_list_exactly_their_pages(self):
        # the same sentences are on both pages: only the position tells the pages apart
        same = " ".join(f"Fact {i} is here." for i in range(8))
        docs = self.chain(overlap=0).invoke(pdf_item([(1, same + " It has many"), (2, "parts inside. " + same)]))
        pages = [d.metadata["pdf_pages"] for d in docs]
        self.assertEqual((pages[0], pages[-1]), ([1], [2]))
        crossing = [d.metadata["pdf_pages"] for d in docs if "many\nparts" in d.page_content]
        self.assertEqual(crossing, [[1, 2]])
        for d in docs:
            if "many" not in d.page_content and "parts" not in d.page_content:
                self.assertEqual(len(d.metadata["pdf_pages"]), 1)

    def test_repeated_text_across_pages_is_refused_not_guessed(self):
        with self.assertRaises(ChunkError):
            self.chain().invoke(pdf_item([(1, "word " * 60), (2, "word " * 60)]))

    def test_repeated_text_on_one_page_is_kept(self):
        docs = self.chain().invoke(pdf_item([(1, "word " * 60)]))
        self.assertEqual({tuple(d.metadata["pdf_pages"]) for d in docs}, {(1,)})

    def test_missing_page_is_a_hard_boundary(self):
        docs = self.chain().invoke(pdf_item([(1, "Short one"), (3, "short two")]))
        self.assertEqual([d.metadata["pdf_pages"] for d in docs], [[1], [3]])

    def test_empty_page_is_bridged_but_never_listed(self):
        docs = self.chain().invoke(pdf_item([(1, "It has many"), (2, " \n"), (3, "parts inside.")]))
        self.assertEqual([d.metadata["pdf_pages"] for d in docs], [[1, 3]])

    def test_item_with_no_text_gives_no_chunks(self):
        self.assertEqual(self.chain().invoke(pdf_item([(1, "")])), [])

    def test_metadata_and_ids(self):
        doc = self.chain().invoke(pdf_item([(77, "Cells divide.")]))[0]
        m = doc.metadata
        self.assertEqual((m["item_id"], m["ch_id"], m["grade_lo"], m["grade_hi"], m["lang"], m["title"]),
                         ("a" * 24, ["10S04"], 10, 10, "en", "Heredity"))
        self.assertEqual((m["printed_pages"], m["review_status"], m["checked"]), ([73], "unreviewed", False))
        self.assertEqual(doc.id, m["chunk_id"])
        self.assertEqual((m["source_run_ids"], m["text_methods"]), (["r1"], ["transcript"]))
        self.assertRegex(doc.id, r"^[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-")

    def test_checked_only_when_every_page_is_checked(self):
        item = pdf_item([(1, "It has many"), (2, "parts inside.")])
        item.rows[0].update(checked=True, review_status="approved")
        m = self.chain().invoke(item)[0].metadata
        self.assertEqual((m["checked"], m["review_status"]), (False, "unreviewed"))

    def test_grade_set_subjects_duplicates_and_flags_reach_the_chunk(self):
        item = pdf_item([(1, "It has many"), (2, "parts inside.")])
        item.rows[0]["looma"].update(grades=[8, 10], subjects=["science"], subject_source="linked_chapters",
                                     lang_source="activity")
        item.rows[0].update(duplicate_group="dup:en:a", validation={"status": "flagged", "flags": ["ocr_text"]})
        item.rows[1].update(validation={"status": "flagged", "flags": ["lang_missing", "ocr_text"]})
        m = self.chain().invoke(item)[0].metadata
        self.assertEqual((m["grades"], m["subjects"], m["subject_source"], m["lang_source"], m["duplicate_group"]),
                         ([8, 10], ["science"], "linked_chapters", "activity", "dup:en:a"))
        self.assertEqual(m["validation_flags"], ["lang_missing", "ocr_text"])

    def test_rows_from_before_the_grade_set_get_it_from_the_range(self):
        m = self.chain().invoke(pdf_item([(77, "Cells divide.")]))[0].metadata
        self.assertEqual((m["grades"], m["subjects"], m["duplicate_group"], m["validation_flags"]),
                         ([10], [], None, []))

    DERIVED = {"title_en": "Heredity", "title_np": "वंशानुक्रम", "main_subject": "science",
               "main_subject_source": "chapter_id", "topics": ["Biology", "Evolution"],
               "book_title_en": "Grade 10 Science", "book_title_np": "कक्षा 10 बिज्ञान", "chapter_no": 4,
               "lesson_no": None, "content_source": None}

    def test_the_clean_metadata_of_the_page_reaches_the_chunk(self):
        item = pdf_item([(77, "Cells divide.")])
        item.rows[0]["looma"].update(dn="Heredity  :", subjects=["english", "science"])
        item.rows[0]["derived"] = self.DERIVED
        m = self.chain().invoke(item)[0].metadata
        self.assertEqual((m["title"], m["title_np"]), ("Heredity", "वंशानुक्रम"))  # tidied, not "Heredity  :"
        self.assertEqual((m["main_subject"], m["main_subject_source"], m["topics"]),
                         ("science", "chapter_id", ["Biology", "Evolution"]))
        self.assertEqual((m["book_title"], m["book_title_np"], m["chapter_no"], m["lesson_no"], m["content_source"]),
                         ("Grade 10 Science", "कक्षा 10 बिज्ञान", 4, None, None))
        # The stored values stay next to the tidied ones.
        self.assertEqual((m["subjects"], m["subject"]["key1"]), (["english", "science"], "Science"))

    def test_rows_from_before_the_clean_metadata_keep_their_stored_title(self):
        m = self.chain().invoke(pdf_item([(77, "Cells divide.")]))[0].metadata
        self.assertEqual((m["title"], m["title_np"], m["main_subject"], m["topics"], m["chapter_no"]),
                         ("Heredity", "वंशानुक्रम", None, [], None))
        self.assertFalse(m["sample_passed"])

    def test_sample_passed_needs_a_passed_check_on_every_page(self):
        passed, failed = {"run": "T", "passed": True}, {"run": "U", "passed": False}
        for checks, expected in (((passed, passed), True), ((passed, None), False), ((passed, failed), False)):
            item = pdf_item([(1, "It has many"), (2, "parts inside.")])
            for row, check in zip(item.rows, checks):
                row["sample_check"] = check
            m = self.chain().invoke(item)[0].metadata
            with self.subTest(checks):
                self.assertEqual((m["pdf_pages"], m["sample_passed"], m["checked"]), ([1, 2], expected, False))

    def test_metadata_does_not_change_the_text_or_the_ids(self):
        plain, rich = pdf_item([(77, "Cells divide.")]), pdf_item([(77, "Cells divide.")])
        rich.rows[0]["derived"] = self.DERIVED
        before, after = self.chain().invoke(plain)[0], self.chain().invoke(rich)[0]
        self.assertEqual((before.id, before.page_content), (after.id, after.page_content))


class TableHeaderTest(ChunkCase):
    """A chunk with table rows but not their column names carries the names in table_header."""

    HEADER = "No; Name; Work"
    ROWS = [f"{n}; bee{n}; does job number {n} for the hive" for n in range(1, 9)]

    def item(self, header_source="first_row", header=HEADER, with_tables=True):
        text = "Bees share work.\n" + "\n".join([self.HEADER, *self.ROWS])
        item = pdf_item([(77, text)])
        if with_tables:
            item.rows[0]["tables"] = [{"start": 17, "end": len(text), "rows": 9, "columns": 3, "header": header,
                                       "header_source": header_source}]
        return item

    def check(self, documents, with_header, without_rows=(None, None)):
        """Each chunk with rows but not the header line must have with_header; the others without_rows."""
        lacking = 0
        for document in documents:
            lines = document.page_content.split("\n")
            lacks = any("; bee" in line for line in lines) and self.HEADER not in lines
            lacking += lacks
            self.assertEqual((document.metadata["table_header"], document.metadata["table_header_source"]),
                             with_header if lacks else without_rows, document.page_content)
        self.assertGreater(lacking, 1)

    def test_later_chunks_of_a_split_table_get_its_header(self):
        self.check(self.chain().invoke(self.item()), (self.HEADER, "first_row"))

    def test_text_and_ids_do_not_change(self):
        plain, marked = (self.chain().invoke(self.item(with_tables=flag)) for flag in (False, True))
        self.assertEqual([(d.id, d.page_content) for d in plain], [(d.id, d.page_content) for d in marked])

    def test_a_table_without_header_says_so(self):
        documents = self.chain().invoke(self.item("no_header", None))
        self.assertEqual([(d.metadata["table_header"], d.metadata["table_header_source"]) for d in documents],
                         [(None, "no_header" if ";" in d.page_content else None) for d in documents])

    def test_a_table_on_the_second_page_of_a_sentence_is_found(self):
        item = pdf_item([(1, "The bees of the hive do"), (2, "work.\n" + "\n".join([self.HEADER, *self.ROWS]))])
        item.rows[1]["tables"] = [{"start": 6, "end": len(item.rows[1]["text"]), "rows": 9, "columns": 3,
                                   "header": self.HEADER, "header_source": "first_row"}]
        documents = self.chain().invoke(item)
        self.assertEqual(documents[0].metadata["pdf_pages"], [1, 2])
        self.check(documents, (self.HEADER, "first_row"))

    def test_an_unclear_position_is_said_not_guessed(self):
        # Every row is the same, so a chunk of rows fits in more than one place.
        text = "\n".join([self.HEADER] + ["x; y; z z z z"] * 20)
        item = pdf_item([(77, text)])
        plain = self.chain().invoke(item)
        item.rows[0]["tables"] = [{"start": 0, "end": len(text), "rows": 21, "columns": 3, "header": self.HEADER,
                                   "header_source": "first_row"}]
        documents = self.chain().invoke(item)
        self.assertEqual([d.id for d in documents], [d.id for d in plain])  # still chunked, nothing rejected
        self.assertEqual({(d.metadata["table_header"], d.metadata["table_header_source"]) for d in documents},
                         {(None, "position_unknown")})

    def test_rows_from_before_tables_were_recorded_have_no_header(self):
        for tables in ("absent", None, []):
            item = self.item(with_tables=False)
            if tables != "absent":
                item.rows[0]["tables"] = tables
            with self.subTest(tables):
                self.assertEqual({d.metadata["table_header_source"] for d in self.chain().invoke(item)}, {None})


class PieceSizeTest(unittest.TestCase):
    class TrailingSpaceCounter:
        """Counts a trailing space as a token, as e5's tokenizer does."""

        max_tokens = 40

        def bare(self, text):
            return len(text.split()) + text.endswith((" ", "\n"))

        def full(self, text):
            return self.bare(text) + 2

    def test_the_space_after_each_piece_does_not_shrink_the_chunks(self):
        chunks = _split("word " * 100, [" ", ""], ChunkConfig("test", 22, 0), self.TrailingSpaceCounter())
        self.assertEqual([len(c.split()) for c in chunks], [20] * 5)


class WhitespaceTokenCounter:
    """Counts each line break as a token, as harrier's and EmbeddingGemma 2's tokenizers count whitespace runs.

    LangChain adds up the sizes of stripped pieces, so the breaks between them are never counted: chunks of
    break-heavy text came out over the target (2026-12-08: up to 349 tokens for a 200 target).
    """

    max_tokens = 400

    def bare(self, text):
        return len(text.split()) + text.count("\n")

    def full(self, text):
        return self.bare(text) + 2


class ChunksFitTheTargetTest(ChunkCase):
    def test_every_chunk_fits_when_the_tokenizer_counts_whitespace(self):
        text = "".join(f"w{number}\n\n" for number in range(120))
        counter = WhitespaceTokenCounter()
        chunks = _split(text, [r"\n", " ", ""], ChunkConfig("test", 22, 4), counter)
        self.assertTrue(all(counter.full(chunk.strip()) <= 22 for chunk in chunks),
                        [counter.full(chunk.strip()) for chunk in chunks])
        locate(text, chunks)  # still exact slices, in order, covering the text
        self.assertEqual({word for chunk in chunks for word in chunk.split()}, set(text.split()))

    def test_chunks_that_already_fit_are_not_changed(self):
        # One splitter pass when nothing is over the target: the same chunks as before the fit check.
        text = " ".join(f"w{number}" for number in range(100))
        config = ChunkConfig("test", 22, 4)
        counter = PieceSizeTest.TrailingSpaceCounter()
        expected = RecursiveCharacterTextSplitter(
            separators=[" ", ""], is_separator_regex=True, keep_separator="end", strip_whitespace=False,
            chunk_size=20, chunk_overlap=4, length_function=lambda piece: counter.bare(piece.strip())).split_text(text)
        self.assertEqual(_split(text, [" ", ""], config, counter), expected)

    def test_pdf_chunks_record_sizes_within_the_target(self):
        page = "".join(f"Cell{number}\n\n" for number in range(80))
        docs = build_chunk_chain(ChunkConfig("test", 30, 8), WhitespaceTokenCounter()).invoke(pdf_item([(77, page)]))
        self.assertGreater(len(docs), 1)
        self.assertLessEqual(max(doc.metadata["n_tokens"] for doc in docs), 30)
        self.assertEqual({doc.metadata["pdf_pages"][0] for doc in docs}, {77})


class LocateTest(unittest.TestCase):
    def test_overlapping_chunks_are_found(self):
        self.assertEqual(locate("a b c d", ["a b ", "b c ", "c d"]), [(0, 4), (2, 6), (4, 7)])

    def test_text_that_repeats_later_is_not_taken_for_the_chunk(self):
        self.assertEqual(locate("a b. c d. a b.", ["a b. ", "c d. ", "a b."]), [(0, 5), (5, 10), (10, 14)])

    def test_two_possible_positions_raise(self):
        with self.assertRaises(ChunkError):
            locate("x x x x", ["x x ", "x x"])
        with self.assertRaises(ChunkError):  # either position would still reach the end of the text
            locate("x x x x x y", ["x x ", "x x ", "x x y"])

    def test_lost_or_changed_text_raises(self):
        for chunks in (["a b "], ["a b ", "d"], ["a b ", "X d"], ["b c d"], []):
            with self.subTest(chunks), self.assertRaises(ChunkError):
                locate("a b c d", chunks)


class VideoChunkTest(ChunkCase):
    def test_grade_comes_from_linked_chapters_when_class_fields_are_empty(self):
        m = self.chain().invoke(video_item("Genes are units."))[0].metadata
        self.assertEqual((m["grade_lo"], m["grade_hi"], m["grade_source"]), (9, 10, "linked_chapters"))

    def test_messy_class_fields(self):
        m = self.chain().invoke(video_item("Genes.", class_lo="6", class_hi=10.0))[0].metadata
        self.assertEqual((m["grade_lo"], m["grade_hi"], m["grade_source"]), (6, 10, "activity_cl"))

    def test_chunks_end_at_caption_lines(self):
        lines = [f"Line {i} has a few spoken words" for i in range(20)]
        docs = self.chain().invoke(video_item("\n".join(lines)))
        self.assertGreater(len(docs), 1)
        for doc in docs:
            self.assertTrue(set(doc.page_content.split("\n")) <= set(lines))

    def test_position_and_unreviewed_status(self):
        docs = self.chain().invoke(video_item("\n".join(f"Line {i} has words" for i in range(30))))
        self.assertEqual([d.metadata["chunk_no"] for d in docs], list(range(1, len(docs) + 1)))
        self.assertEqual({d.metadata["chunk_count"] for d in docs}, {len(docs)})
        self.assertEqual({(d.metadata["review_status"], d.metadata["checked"]) for d in docs}, {("unreviewed", False)})

    def test_neighbouring_chunks_share_whole_lines(self):
        docs = self.chain(target=30, overlap=12).invoke(video_item("\n".join(f"Line {i} has words" for i in range(30))))
        for left, right in zip(docs, docs[1:]):
            shared = set(left.page_content.split("\n")) & set(right.page_content.split("\n"))
            self.assertIn(len(shared), (1, 2, 3))

    def test_no_overlap_when_it_is_zero(self):
        docs = self.chain(overlap=0).invoke(video_item("\n".join(f"Line {i} has words" for i in range(30))))
        self.assertEqual(sum(len(d.page_content.split("\n")) for d in docs), 30)

    def test_ch_id_stored_as_a_string(self):
        self.assertEqual(self.chain().invoke(video_item("Genes.", ch_id="10S04"))[0].metadata["ch_id"], ["10S04"])


class InvariantTest(ChunkCase):
    """Seeded random inputs (no hypothesis library in the image): G2-G6 must hold on every one."""

    ALPHABET = ["cell", "gene", "वंश", "पानी", "X", "3:1", "a-b", "(DNA)", "i.", "Dr.", "x" * 60, "2×23", "e.g."]
    ENDS = [". ", "? ", "। ", "\n", "\n\n", " ", "; "]

    def random_text(self, rng, tag, size):
        return "".join(f"{rng.choice(self.ALPHABET)}{tag}{rng.choice(self.ENDS)}" if rng.random() < .25
                       else f"{rng.choice(self.ALPHABET)}{tag} " for _ in range(size))

    def check(self, docs, source_words, max_tokens, counter):
        out = [w for d in docs for w in words(d.page_content)]
        self.assertEqual(set(source_words) - set(out), set())                         # G3
        self.assertTrue(all(counter.full(d.page_content) <= max_tokens for d in docs))  # G2
        self.assertEqual(len({d.id for d in docs}), len(docs))

    def test_pdf_invariants(self):
        for seed in range(150):
            rng = random.Random(seed)
            pages = [(n, self.random_text(rng, f"_p{n}w{{}}".format(0), rng.choice([0, 1, 5, 40, 120])))
                     for n in sorted(rng.sample(range(1, 15), rng.randint(1, 8)))]
            # make every word unique so a lost word can't hide behind a copy
            counter_no = iter(range(10 ** 6))
            pages = [(n, re.sub(r"\S+", lambda m: f"{m.group()}#{next(counter_no)}", t)) for n, t in pages]
            chain = self.chain(prefix="passage: ")
            docs = chain.invoke(pdf_item(pages))
            counter = TokenCounter(make_tokenizer_file(self.dir), 40, "passage: ")
            with self.subTest(seed=seed):
                self.check(docs, words(" ".join(t for _, t in pages)), 40, counter)
                present = [n for n, _ in pages]
                for d in docs:
                    tagged = sorted({int(x) for x in re.findall(r"_p(\d+)w", d.page_content)})
                    self.assertEqual(d.metadata["pdf_pages"], tagged)                  # G4
                    span = range(tagged[0], tagged[-1] + 1)
                    self.assertTrue(all(n in present for n in span))                   # G6: no gap bridged
                self.assertEqual([x.model_dump() for x in docs],
                                 [x.model_dump() for x in chain.invoke(pdf_item(pages))])  # G5

    def test_video_invariants(self):
        for seed in range(150):
            rng = random.Random(1000 + seed)
            numbers = iter(range(10 ** 6))
            text = re.sub(r"\S+", lambda m: f"{m.group()}#{next(numbers)}",
                          self.random_text(rng, "", rng.choice([1, 5, 60, 300])))
            docs = self.chain().invoke(video_item(text))
            with self.subTest(seed=seed):
                self.check(docs, words(text), 40, TokenCounter(make_tokenizer_file(self.dir), 40, ""))

    def test_one_endless_word_is_split_under_the_limit_without_loss(self):
        text = ".".join(str(i) for i in range(200))
        docs = self.chain(overlap=0).invoke(video_item(text))
        self.assertEqual("".join(d.page_content for d in docs), text)
        for doc in self.chain().invoke(video_item(text)):
            self.assertIn(doc.page_content, text)


    def test_text_that_fits_is_never_cut(self):
        # LangChain cuts a text without any separator by character, even when it fits
        for text in ("x" * 60, "x" * 60 + "_y"):
            self.assertEqual([d.page_content for d in self.chain().invoke(video_item(text))], [text])
            self.assertEqual([d.page_content for d in self.chain().invoke(pdf_item([(1, text)]))], [text])


class StabilityTest(ChunkCase):
    def test_editing_one_item_leaves_other_items_ids_alone(self):
        chain = self.chain()
        before = chain.invoke(pdf_item([(1, "One thing.")], "c" * 24))
        chain.invoke(pdf_item([(1, "Changed.")]))
        self.assertEqual([d.id for d in before], [d.id for d in chain.invoke(pdf_item([(1, "One thing.")], "c" * 24))])

    def test_changed_text_changes_the_id(self):
        chain = self.chain()
        self.assertNotEqual(chain.invoke(pdf_item([(1, "One.")]))[0].id, chain.invoke(pdf_item([(1, "Two.")]))[0].id)

    def test_same_text_as_pdf_and_video_gets_different_ids(self):
        chain, item_id = self.chain(), "a" * 24
        self.assertNotEqual(chain.invoke(pdf_item([(1, "One.")], item_id))[0].id,
                            chain.invoke(video_item("One.", video_id=item_id))[0].id)

    def test_segments_report_page_spans(self):
        segments = pdf_segments(pdf_item([(1, "A b"), (2, "c d."), (4, "E.")]).rows)
        self.assertEqual([[p for p, _, _ in s.page_spans] for s in segments], [[1, 2], [4]])
