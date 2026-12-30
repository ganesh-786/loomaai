"""Tests for appai/web_chapters/server.py: what a class can see, which files can be opened, who can post a review.

A real server runs on a free local port with a small book made in memory and a temporary content folder. Offline.

The test chapter has four pages. As in English chapter 15 of the real book, the PDF is not in book order, and the
Nepali edition starts one topic a page earlier:
    PDF page   1   2   3   4        English  90 Mendel   92 Laws of Mendel   93 Exercise
    English   90  92  91  93        Nepali   90 Mendel   91 Laws of Mendel   93 Exercise
Run: python -m unittest tests.web_chapters.test_server
"""

import json
import logging
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from unittest import mock

import fitz
from tornado.testing import AsyncHTTPTestCase

from appai.common.chapter_links import write_suggestions
from appai.common.chapter_outline import EXERCISE, TOPIC, WORD, ChapterPages, Row, write_pages, write_table
from appai.common.chapter_questions import Answer, Question
from appai.common.review_log import ReviewError
from appai.web_chapters import server
from appai.web_chapters.server import REVIEW_HEADER, Library, Pages, make_app
from tests.common.test_chapter_links import BASE
from tests.support import make_pdf, temp_dir, write_file

CONTENT_URL = "https://content.example/content"
VIDEO = replace(BASE, first_page_en=2, pages_en=4, first_page_np=1, pages_np=4, page=2)
WIKI = replace(VIDEO, item_id="b2", rank=2, ft="html", src="wikipedia", title="DNA", file="W4S/wp/d/DNA.htm",
               thumb="W4S/wp/d/DNA_thumb.jpg", page=1)
GUIDE = replace(VIDEO, item_id="c3", rank=3, ft="pdf", src="PhET", title="Guide", file="PhET/guide.pdf",
                thumb="PhET/guide_thumb.jpg", page=3)
ABSENT = replace(VIDEO, item_id="d4", rank=4, title="Not here", file="TED/x y.mp4", thumb="TED/x y_thumb.jpg")
PAGES = {("10S04", "en"): ChapterPages((90, 92, 91, 93)), ("10S04", "np"): ChapterPages((90, 91, 92, 93))}
MENDEL = Row("run-1", "10S04", TOPIC, 90, 90, "Mendel", "मेन्डल", "a-model", "proposed")
ROWS = [MENDEL, replace(MENDEL, page=92, page_np=91, title="Laws of Mendel", title_np="मेन्डलका नियम"),
        replace(MENDEL, kind=EXERCISE, page=93, page_np=93, title="Exercise", title_np="अभ्यास"),
        replace(MENDEL, kind=WORD, page=91, page_np=90, title="gene", title_np="वंशाणु")]
PEA = Question("run-1", "10S04", 93, 1, 93, 93, "no", "Which plant?", "pea", "gram", "maize", "bean", "कुन बिरुवा ?",
               "चना", "केराउ", "मकै", "सिमी")
RATIO = replace(PEA, number=2, picture="yes", text="Which ratio?", text_np="कुन अनुपात ?")
SUGGESTED = [Answer("run-1", PEA.id, 1, 2, 91, 90, "a-model", "proposed", ""),
             Answer("run-1", RATIO.id, 3, 0, 92, 92, "a-model", "proposed", "The Nepali options are damaged.")]


class ServerCase(AsyncHTTPTestCase):
    preview, review, with_outline = False, True, True

    def setUp(self):
        logging.getLogger("tornado.access").setLevel(logging.CRITICAL)    # refused requests are expected here
        self.content, self.decisions = temp_dir(self), temp_dir(self)
        write_file(self.content, BASE.book_en, make_pdf([["cover"], ["90"], ["92"], ["91"], ["93"], ["next chapter"]]))
        write_file(self.content, VIDEO.file, b"0123456789")
        write_file(self.content, VIDEO.file.replace(".mp4", ".vtt"), b"WEBVTT\n")
        write_file(self.content, WIKI.file, b"<html>DNA</html>")
        write_file(self.content, "W4S/css/wp.css", b"p{}")
        write_file(self.content, GUIDE.file, make_pdf([["guide"], ["guide 2"]]))
        write_file(self.content, "private/notes.txt", b"private")
        self.set_path = os.path.join(temp_dir(self), "test-set.csv")
        write_suggestions(self.set_path, [VIDEO, WIKI, GUIDE, ABSENT])
        self.outline = os.path.join(temp_dir(self), "book-v1")
        write_table(os.path.join(self.outline, "topics.csv"), ROWS, Row)
        write_pages(os.path.join(self.outline, "pages.csv"), PAGES, "run-1")
        write_table(os.path.join(self.outline, "questions.csv"), [PEA, RATIO], Question)
        write_table(os.path.join(self.outline, "answers.csv"), SUGGESTED, Answer)
        super().setUp()

    def get_app(self):
        library = Library(self.set_path, self.content, CONTENT_URL, self.decisions, self.preview, self.review,
                          self.outline if self.with_outline else None)
        self.addCleanup(library.drawer.shutdown)
        return make_app(library, frozenset({"127.0.0.1", "localhost"}))

    def json(self, path: str) -> dict:
        answer = self.fetch(path)
        self.assertEqual(answer.code, 200, answer.body)
        return json.loads(answer.body)

    def post(self, path: str, body: dict, headers: dict | None = None):
        return self.fetch(path, method="POST", body=json.dumps(body),
                          headers={REVIEW_HEADER: "1"} if headers is None else headers)

    def decide(self, item_id: str = "a1", headers: dict | None = None, **fields):
        body = {"ch_id": "10S04", "item_id": item_id, "reviewer": "asha", "verdict": "fits", "page": 92,
                "grade_ok": "yes", **fields}
        return self.post("/api/decisions", body, headers)

    def check_list(self, **fields):
        body = {"ch_id": "10S04", "reviewer": "asha", "verdict": "right", "wrong": [], "note": "", **fields}
        return self.post("/api/topic-lists", body)

    def check_question(self, **fields):
        body = {"question_id": PEA.id, "reviewer": "asha", "verdict": "use", "answer": 1, "answer_np": 2, "page": 91,
                "page_np": 90, "note": "", **fields}
        return self.post("/api/questions", body)

    def stored(self, *path: str) -> dict:
        with open(os.path.join(self.decisions, *path), encoding="utf-8") as handle:
            return json.loads(handle.readlines()[-1])


class ClassViewTest(ServerCase):
    def test_nothing_is_shown_before_a_person_approves_it(self):
        self.assertEqual(self.json("/api/chapters")["chapters"][0]["count"], 0)
        self.assertEqual(self.json("/api/chapters/10S04")["resources"], [])

    def test_an_approved_resource_appears_on_the_page_the_reviewer_chose(self):
        self.assertEqual(self.decide(page=91).code, 200)
        self.decide("b2", verdict="no")
        shown = self.json("/api/chapters/10S04")["resources"]
        self.assertEqual([(r["id"], r["page"], r["reviewed"]) for r in shown], [("a1", 91, True)])

    def test_topics_and_questions_wait_for_a_person_too_but_page_numbers_don_t(self):
        self.decide()
        before = self.json("/api/chapters/10S04")
        self.assertEqual((before["topics"], before["words"], before["questions"]), ([], [], []))
        self.assertEqual((before["numbers"], before["resources"][0]["topic"]), ([90, 91, 92, 93], None))
        self.assertEqual((self.check_list().code, self.check_question(answer=4).code), (200, 200))
        after = self.json("/api/chapters/10S04")
        self.assertEqual([topic["title"] for topic in after["topics"]], ["Mendel", "Laws of Mendel", "Exercise"])
        self.assertEqual(after["resources"][0]["topic"], 1)
        self.assertEqual([(q["id"], q["answer"], q["reviewed"]) for q in after["questions"]], [(PEA.id, 4, True)])

    def test_a_list_with_a_wrong_line_is_not_used(self):
        self.check_list(verdict="wrong", wrong=[2])
        self.assertEqual(self.json("/api/chapters/10S04")["topics"], [])

    def test_the_model_s_scores_are_never_sent(self):
        self.decide()
        for path in ("/api/chapters/10S04", "/api/review?reviewer=asha"):
            text = self.fetch(path).body.decode()
            for word in ("score", "rank", "linked"):
                self.assertNotIn(word, text)

    def test_unknown_chapters_and_the_missing_nepali_book_are_not_found(self):
        for path in ("/api/chapters/10S99", "/nothing", "/api/nothing"):
            self.assertEqual(self.fetch(path).code, 404)
        self.assertEqual(self.fetch("/api/chapters/10S04?lang=fr").code, 400)
        self.assertEqual(self.json("/api/chapters")["chapters"][0]["pages"], {"en": 4, "np": 0})
        self.assertEqual(self.fetch("/book/np/10S04/90.jpg").code, 404)


class PreviewTest(ServerCase):
    preview = True

    def test_preview_adds_unreviewed_items_and_says_so(self):
        self.decide()
        self.decide("b2", verdict="no")
        answer = self.json("/api/chapters/10S04")
        self.assertTrue(answer["preview"])
        self.assertEqual({r["id"]: r["reviewed"] for r in answer["resources"]}, {"a1": True, "c3": False, "d4": False})
        self.assertFalse(answer["topics_reviewed"])
        self.assertEqual([q["reviewed"] for q in answer["questions"]], [False, False])

    def test_every_resource_and_question_has_its_page_and_topic(self):
        answer = self.json("/api/chapters/10S04")
        self.assertEqual({r["id"]: (r["page"], r["topic"]) for r in answer["resources"]},
                         {"a1": (92, 1), "b2": (90, 0), "c3": (91, 0), "d4": (92, 1)})
        self.assertEqual([(topic["page"], topic["exercise"]) for topic in answer["topics"]],
                         [(90, False), (92, False), (93, True)])
        self.assertEqual([(word["title"], word["page"]) for word in answer["words"]], [("gene", 91)])
        keys = ("page", "explained", "topic", "exercise", "picture", "answer")
        self.assertEqual([tuple(q[key] for key in keys) for q in answer["questions"]],
                         [(93, 91, 0, 2, False, 1), (93, 92, 1, 2, True, 3)])

    def test_a_question_nobody_answered_or_somebody_refused_is_not_shown(self):
        self.check_question(verdict="skip")
        shown = self.json("/api/chapters/10S04?lang=np")["questions"]
        self.assertEqual(shown, [])         # the first is refused; the second has no Nepali answer
        self.assertEqual([q["id"] for q in self.json("/api/chapters/10S04")["questions"]], [RATIO.id])

    def test_nepali_words_without_the_nepali_book_use_the_english_pages(self):
        answer = self.json("/api/chapters/10S04?lang=np")
        self.assertEqual((answer["book"], answer["topics"][1]["page"]), ("en", 92))
        question = answer["questions"][0]
        self.assertEqual((question["text"], question["options"][1], question["answer"], question["explained"]),
                         ("कुन बिरुवा ?", "केराउ", 2, 91))

    def test_files_come_from_this_machine_first_and_the_content_site_otherwise(self):
        found = {r["id"]: r for r in self.json("/api/chapters/10S04")["resources"]}
        self.assertEqual(found["a1"]["url"], "media/Khan/a1.mp4")
        self.assertEqual(found["a1"]["captions"], {"en": "media/Khan/a1.vtt"})
        self.assertEqual(found["a1"]["thumbs"], [])
        self.assertEqual((found["b2"]["kind"], found["c3"]["pages"]), ("wikipedia", 2))
        self.assertEqual(found["c3"]["thumbs"], ["pdf/c3/1.jpg?w=800"])
        self.assertEqual(found["d4"]["url"], f"{CONTENT_URL}/TED/x%20y.mp4")
        self.assertEqual(found["d4"]["thumbs"], [f"{CONTENT_URL}/TED/{name}" for name in
                                                 ("x%20y_thumb.jpg", "x%20y_thumb.JPG", "thumbnail.png")])


class NepaliBookTest(ServerCase):
    preview = True

    def get_app(self):
        write_file(self.content, BASE.book_np, make_pdf([["90"], ["91"], ["92"], ["93"]]))
        return super().get_app()

    def test_pages_and_topics_follow_the_nepali_book(self):
        answer = self.json("/api/chapters/10S04?lang=np")
        self.assertEqual((answer["book"], answer["numbers"]), ("np", [90, 91, 92, 93]))
        self.assertEqual([topic["page"] for topic in answer["topics"]], [90, 91, 93])
        # The guide is on English page 91, under Mendel. In Nepali, page 91 is already the next topic.
        self.assertEqual({r["id"]: (r["page"], r["topic"]) for r in answer["resources"]},
                         {"a1": (92, 1), "b2": (90, 0), "c3": (90, 0), "d4": (92, 1)})
        self.assertEqual([(q["explained"], q["topic"]) for q in answer["questions"]], [(90, 0)])
        self.assertEqual(self.fetch("/book/np/10S04/91.jpg").code, 200)


class NoOutlineTest(ServerCase):
    preview, with_outline = True, False

    def test_a_book_without_an_outline_still_works_and_counts_its_pages_from_1(self):
        answer = self.json("/api/chapters/10S04")
        self.assertEqual((answer["numbers"], answer["topics"], answer["questions"]), ([1, 2, 3, 4], [], []))
        self.assertEqual({r["id"]: (r["page"], r["topic"]) for r in answer["resources"]},
                         {"a1": (2, None), "b2": (1, None), "c3": (3, None), "d4": (2, None)})
        self.assertEqual(self.fetch("/book/en/10S04/2.jpg").code, 200)
        self.assertEqual(self.decide(page=3).code, 200)
        self.assertEqual(self.stored("test-set", "asha.jsonl")["page"], 3)
        found = self.json("/api/review?reviewer=asha")
        self.assertEqual((len(found["resources"]), found["topics"], found["questions"]), (4, [], []))


class FileTest(ServerCase):
    def test_chapter_pages_are_pictures_by_their_printed_number(self):
        answer = self.fetch("/book/en/10S04/91.jpg?w=800")
        self.assertEqual((answer.code, answer.headers["Content-Type"]), (200, "image/jpeg"))
        self.assertEqual(answer.body, Pages(self.content).jpeg(BASE.book_en, 4, 800))       # the third page of the chapter
        for path in ("/book/en/10S04/0.jpg", "/book/en/10S04/3.jpg", "/book/en/10S04/94.jpg", "/book/en/10S99/90.jpg",
                     "/pdf/c3/3.jpg", "/pdf/a1/1.jpg"):
            with self.subTest(path):
                self.assertEqual(self.fetch(path).code, 404)
        self.assertEqual(self.fetch("/book/en/10S04/90.jpg?w=99999").code, 400)

    def test_the_browser_keeps_a_page_as_long_as_the_book_is_the_same(self):
        path = "/book/en/10S04/90.jpg"
        first = self.fetch(path)
        self.assertEqual(first.headers["Cache-Control"], "private, no-cache")       # it asks each time
        known = {"If-None-Match": first.headers["Etag"]}
        with mock.patch.object(Pages, "jpeg", side_effect=AssertionError("drawn again")):
            again = self.fetch(path, headers=known)
        self.assertEqual((again.code, again.body), (304, b""))
        for other in ("/book/en/10S04/91.jpg", "/book/en/10S04/90.jpg?w=240", f"/pdf/{GUIDE.item_id}/1.jpg"):
            with self.subTest(other):
                self.assertEqual(self.fetch(other, headers=known).code, 200)
        write_file(self.content, BASE.book_en, make_pdf([["cover"], ["a new edition"], ["92"], ["91"], ["93"]]))
        self.http_server.request_callback = self.get_app()          # what a restart of the server does
        self.assertEqual(self.fetch(path, headers=known).code, 200)

    def test_a_video_can_be_read_from_the_middle(self):
        answer = self.fetch("/media/Khan/a1.mp4", headers={"Range": "bytes=4-6"})
        self.assertEqual((answer.code, answer.body), (206, b"456"))

    def test_web_pages_get_their_own_files_in_a_sandbox(self):
        self.assertEqual(self.fetch("/media/W4S/css/wp.css").body, b"p{}")
        self.assertIn("sandbox", self.fetch("/media/W4S/wp/d/DNA.htm").headers["Content-Security-Policy"])

    def test_other_files_can_t_be_opened(self):
        os.symlink("/etc/passwd", os.path.join(self.content, "W4S", "link.txt"))
        for path in ("private/notes.txt", BASE.book_en, "W4S/../private/notes.txt", "%2e%2e/%2e%2e/etc/passwd",
                     "/etc/passwd", "W4S/link.txt", "W4S", "W4S/none.css"):
            with self.subTest(path):
                self.assertIn(self.fetch(f"/media/{path}").code, (403, 404))

    def test_the_picture_cache_stays_within_its_limit(self):
        pages = Pages(self.content, cache_bytes=1)
        for number in (1, 2, 3):
            pages.jpeg(BASE.book_en, number, 240)
        self.assertEqual(len(pages._pictures), 1)

    def test_the_pdf_library_s_own_cache_is_emptied(self):
        with mock.patch.object(server.fitz.TOOLS, "store_shrink") as shrink:
            Pages(self.content).jpeg(BASE.book_en, 1, 240)
        shrink.assert_called_once_with(100)


class DamagedFileTest(ServerCase):
    preview = True

    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        fitz.TOOLS.mupdf_display_errors(False)
        self.addCleanup(fitz.TOOLS.mupdf_display_errors, True)
        super().setUp()

    def get_app(self):
        write_file(self.content, GUIDE.file, b"not a pdf")
        return super().get_app()

    def test_a_damaged_pdf_is_an_error_for_that_file_only(self):
        found = {r["id"]: r["pages"] for r in self.json("/api/chapters/10S04")["resources"]}
        self.assertEqual(found["c3"], 0)
        self.assertEqual(self.fetch("/pdf/c3/1.jpg").code, 500)
        self.assertEqual(self.fetch("/book/en/10S04/90.jpg").code, 200)


class ReviewTest(ServerCase):
    def test_a_decision_is_stored_and_comes_back_to_its_reviewer_only(self):
        done = json.loads(self.decide(note="good").body)["progress"]["resources"]
        self.assertEqual((done["approved"], done["page_right"]), (1, 1))
        self.assertEqual(self.stored("test-set", "asha.jsonl")["page"], 2)      # the file keeps the page of the PDF
        found = self.json("/api/review?reviewer=asha")
        self.assertEqual(found["progress"]["resources"], done)
        self.assertEqual(found["chapters"][0]["numbers"], {"en": [90, 91, 92, 93], "np": [90, 91, 92, 93]})
        self.assertEqual({i["id"]: i["page"] for i in found["resources"]}, {"a1": 92, "b2": 90, "c3": 91, "d4": 92})
        self.assertEqual({i["id"]: i["mine"] for i in found["resources"]}["a1"],
                         {"verdict": "fits", "page": 92, "grade_ok": "yes", "note": "good"})
        self.assertEqual({i["mine"] for i in self.json("/api/review?reviewer=bina")["resources"]}, {None})

    def test_whole_chapter_is_kept_as_no_page(self):
        self.decide(page=0)
        self.assertEqual(self.stored("test-set", "asha.jsonl")["page"], 0)
        self.assertEqual(self.json("/api/review?reviewer=asha")["resources"][0]["mine"]["page"], 0)
        self.assertEqual(self.json("/api/chapters/10S04")["resources"][0]["page"], 0)

    def test_a_topic_list_answer_is_stored_and_comes_back_to_its_reviewer_only(self):
        answer = json.loads(self.check_list(verdict="wrong", wrong=[2], note="page 91").body)
        self.assertEqual((answer["progress"]["topics"]["total"], answer["progress"]["topics"]["rejected"]), (1, 1))
        self.assertEqual(self.stored("outline-book-v1", "topics", "asha.jsonl")["wrong"], [2])
        found = self.json("/api/review?reviewer=asha")["topics"][0]
        self.assertEqual((found["ch_id"], found["mine"]), ("10S04", {"verdict": "wrong", "wrong": [2], "note": "page 91"}))
        self.assertEqual(found["rows"][1], {"kind": "topic", "title": "Laws of Mendel", "title_np": "मेन्डलका नियम",
                                            "page": 92, "page_np": 91})
        self.assertIsNone(self.json("/api/review?reviewer=bina")["topics"][0]["mine"])

    def test_what_the_computer_thought_of_a_question_is_told_only_after_the_reviewer_s_answer(self):
        questions = self.json("/api/review?reviewer=asha")["questions"]
        pea, ratio = questions
        self.assertIsNone(pea["mine"])
        self.assertEqual((pea["explained"], pea["explained_np"], pea["np"]["options"][1]), (91, 90, "केराउ"))
        for word in ("answer", "damaged"):
            self.assertNotIn(word, json.dumps(questions))
        cases = [({"answer": 4}, {"en": 1}, ""), ({}, {}, ""),          # another option than the computer's, the same
                 ({"question_id": ratio["id"], "answer": 3, "answer_np": 1}, {}, "The Nepali options are damaged."),
                 ({"question_id": ratio["id"], "answer": 0, "answer_np": 1}, {"en": 3}, "The Nepali options are damaged.")]
        for fields, computer, note in cases:
            with self.subTest(fields):
                told = json.loads(self.check_question(**fields).body)
                self.assertEqual((told["computer"], told["note"]), (computer, note))
        self.assertEqual(json.loads(self.check_question(verdict="skip").body)["computer"], {})

    def test_an_answer_to_a_question_is_stored_with_the_pages_of_both_editions(self):
        self.check_question()
        stored = self.stored("outline-book-v1", "questions", "asha.jsonl")
        self.assertEqual((stored["answer"], stored["answer_np"], stored["page"], stored["page_np"]), (1, 2, 91, 90))
        mine = self.json("/api/review?reviewer=asha")["questions"][0]["mine"]
        self.assertEqual(mine, {"verdict": "use", "answer": 1, "answer_np": 2, "page": 91, "page_np": 90, "note": ""})

    def test_an_answer_about_an_older_list_is_asked_again(self):
        self.check_list()
        self.check_question()
        write_table(os.path.join(self.outline, "topics.csv"), [replace(MENDEL, title="Heredity"), *ROWS[1:]], Row, replace=True)
        write_table(os.path.join(self.outline, "questions.csv"), [replace(PEA, a="peas"), RATIO], Question, replace=True)
        self._app = self.get_app()          # a restart with the new files
        self.http_server.request_callback = self._app
        found = self.json("/api/review?reviewer=asha")
        self.assertIsNone(found["topics"][0]["mine"])
        self.assertIsNone(found["questions"][0]["mine"])

    def test_answers_from_other_sites_are_refused(self):
        other = {REVIEW_HEADER: "1", "Origin": "https://other.example"}
        for headers in ({}, other, {"Origin": "null", REVIEW_HEADER: "1"}):
            for path in ("/api/decisions", "/api/topic-lists", "/api/questions"):
                with self.subTest(path=path, headers=headers):
                    self.assertEqual(self.post(path, {}, headers).code, 403)
        self.assertEqual(os.listdir(self.decisions), [])

    def test_bad_answers_are_refused_with_a_reason(self):
        cases = {"verdict": self.decide(verdict="maybe"), "reviewer name": self.decide(reviewer="a b"),
                 "page 94 is not in this chapter": self.decide(page=94), "page must be": self.decide(page="92"),
                 "unknown suggestion": self.decide(ch_id=[1]), "marked lines": self.check_list(wrong=[9]),
                 "unknown chapter": self.check_list(ch_id="10S99"), "right option": self.check_question(answer=5),
                 "page 500 is not in this chapter": self.check_question(page_np=500),
                 "must be an object": self.post("/api/questions", [])}
        for reason, answer in cases.items():
            with self.subTest(reason):
                self.assertEqual(answer.code, 400)
                self.assertIn(reason, json.loads(answer.body)["error"])
        broken = self.fetch("/api/decisions", method="POST", body="{", headers={REVIEW_HEADER: "1"})
        self.assertEqual((broken.code, json.loads(broken.body)["error"]), (400, "the answer is not valid JSON"))
        self.assertEqual(os.listdir(self.decisions), [])

    def test_an_answer_that_can_t_be_stored_is_reported(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        with mock.patch.object(server, "append_answer", side_effect=OSError("disk full")):
            answers = [self.decide(), self.check_list(), self.check_question()]
        for answer in answers:
            self.assertEqual(answer.code, 500)
            self.assertIn("could not be saved", json.loads(answer.body)["error"])

    def test_unknown_host_names_are_refused(self):
        for path in ("/", "/api/chapters", "/media/Khan/a1.mp4"):
            with self.subTest(path):
                self.assertEqual(self.fetch(path, headers={"Host": "evil.example"}).code, 403)

    def test_after_an_update_the_browser_does_not_mix_old_and_new_files(self):
        for path in ("/", "/static/class.js", "/static/looma.css"):
            with self.subTest(path):
                self.assertEqual(self.fetch(path).headers["Cache-Control"], "no-cache")
        tag = self.fetch("/static/class.js").headers["Etag"]
        self.assertEqual(self.fetch("/static/class.js", headers={"If-None-Match": tag}).code, 304)

    def test_pages_carry_a_content_policy(self):
        policy = self.fetch("/").headers["Content-Security-Policy"]
        self.assertIn("script-src 'self'", policy)
        self.assertIn("frame-src 'self' https://content.example", policy)


class ReviewOffTest(ServerCase):
    review = False

    def test_the_review_page_is_off_unless_switched_on(self):
        for path in ("/review", "/api/review"):
            with self.subTest(path):
                self.assertEqual(self.fetch(path).code, 404)
        self.assertEqual([self.decide().code, self.check_list().code, self.check_question().code], [404] * 3)


class SettingsTest(unittest.TestCase):
    def test_an_outline_of_another_edition_stops_the_start(self):
        """Page numbers that don't fit the book would send a class to wrong pages."""
        folder = temp_dir(self)
        set_path = os.path.join(folder, "set.csv")
        write_suggestions(set_path, [replace(VIDEO, pages_en=5)])
        write_table(os.path.join(folder, "topics.csv"), ROWS, Row)
        write_pages(os.path.join(folder, "pages.csv"), PAGES, "run-1")
        with self.assertRaisesRegex(ReviewError, "10S04 en: 4 page numbers for 5 pages"):
            Library(set_path, folder, CONTENT_URL, folder, True, True, folder)

    def test_the_server_needs_only_the_packages_in_its_requirements_file(self):
        code = ("import sys, appai.web_chapters.server; "
                "print(*({m.split('.')[0] for m in sys.modules} & "
                "{'langchain_core', 'pymongo', 'numpy', 'torch', 'streamlit', 'requests', 'pydantic'}))")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.split(), [])

    def test_a_content_url_must_be_a_plain_web_address(self):
        self.assertEqual(server.check_base_url("https://looma.website/content/"), "https://looma.website/content")
        for bad in ("looma.website", "javascript:alert(1)", "https://", "https://x.example/?a=1"):
            with self.subTest(bad), self.assertRaises(ValueError):
                server.check_base_url(bad)

    def test_wrong_settings_stop_the_start_with_code_2(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        empty = temp_dir(self)
        for arguments in ([], ["--content-dir", "/not/there"], ["--content-dir", empty],
                          ["--content-dir", empty, "--set", "/not/there.csv"]):
            with self.subTest(arguments), mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(server.main(arguments), 2)
