import io
import os
import re

from langchain_huggingface import HuggingFaceEmbeddings
from pymongo.synchronous.database import Database

from .activity import (Activity, PageSourceError, PdfPageSource, download_pdf, extract_page_texts,
                       extract_text_from_pdf, parse_looma_int, resolve_content_path)


# Pass one of textbook or mongo. If textbook is None then mongo must be provided and the function will look up the
# textbook for you.
# Returns: english looma.website URL, english local path, nepali looma.website URL, nepali local path, textbook object
def chapter_url_from_id(chapter_id: str, files_dir: str, textbook: dict | None, mongo: Database | None) -> (str, str, dict):
    groups = re.search(r"([1-9]|10|11|12)(EN|ENa|Sa|S|SF|Ma|M|SSa|SS|N|H|V|CS)[0-9]{2}(\.[0-9]{2})?",
                       chapter_id, re.IGNORECASE)
    grade_level = groups[1]  # grade level
    subject = groups[2]
    textbook = textbook if textbook is not None else mongo.textbooks.find_one({"prefix": grade_level + subject})
    url_en = None
    local_path_en = None
    url_np = None
    local_path_np = None
    if textbook['fn'] != '':
        # TODO: remote url_en and url_np are for the whole textbook. We should never embed the whole textbook in the context of a single chapter. Will need to upload final split to looma.website for this
        # local path is correct (for the single chapter)
        url_en = f"https://looma.website/content/textbooks/{textbook['fp']}{textbook['fn']}"
        local_path_en = f"{files_dir}/{textbook["fp"]}{'en'}/{chapter_id}.pdf"
    if textbook['nfn'] != '':
        url_np = f"https://looma.website/content/textbooks/{textbook['fp']}{textbook['nfn']}"
        local_path_np = f"{files_dir}/{textbook["fp"]}{'np'}/{chapter_id}-nepali.pdf"
    return url_en, local_path_en, url_np, local_path_np, textbook


class ChapterActivity(Activity):

    def __init__(self, activity: dict):
        super().__init__(activity)
        groups = re.search(r"([1-9]|10|11|12)(EN|ENa|Sa|S|SF|Ma|M|SSa|SS|N|H|V|CS)[0-9]{2}(\.[0-9]{2})?",
                           activity.get("ID"), re.IGNORECASE)
        grade_level = groups[1]  # grade level
        self.cl_official = int(grade_level)

    def get_text(self, mongo: Database, ) -> str:
        # activity['ID'] is the chapter ID (not the activity objectid)
        _, filename_en, _, filename_np, _ = chapter_url_from_id(self.activity['ID'], files_dir='', textbook=None, mongo=mongo)
        if filename_en is not None:
            with open("data"+filename_en, "rb") as file:
                pdf_stream = io.BytesIO(file.read())
                return extract_text_from_pdf(pdf_stream)

        return ""

    def embed(self, mongo: Database, embeddings: HuggingFaceEmbeddings) -> list[float]:
        return embeddings.embed_query(self.get_text(mongo))

    def payload(self) -> dict:

        return {
            "collection": "activities",
            "source_id": str(self.activity['_id']),
            "title": self.activity['dn'],
            "ft": "chapter",
            "chapter_id": self.activity['ID'],
            "cl_official": self.cl_official,
        }

    # Per edition: the textbooks field with the file name, the chapters fields with the first page and the page count,
    # and the skip reason when the book has no such edition. Nepali is textbooks.nfn and chapters.npn/nlen, as
    # chapter_url_from_id above uses them (Grade 5 Social Studies has only nfn: fn is "" in the local looma-db).
    EDITIONS = {"en": ("fn", "pn", "len", "no_english_textbook"),
                "np": ("nfn", "npn", "nlen", "no_nepali_textbook")}

    # The end of a single-chapter file's name per edition, as Looma-II names them (js/looma-utilities.js, ch_idName).
    CHAPTER_FILE_END = {"en": ".pdf", "np": "-nepali.pdf"}

    def _chapter_file(self, textbook: dict, content_dir: str, lang: str, page_count: int) -> PdfPageSource | None:
        """Finds the chapter's own PDF: textbooks/Class10/Math/ -> chapters/Class10/Math/en/10M02.pdf.

        Returns:
            The whole chapter file, or None when it isn't in the content folder.

        Raises:
            PageSourceError: "chapter_file_page_count" when its page count is not Looma's (an older or wrongly split
                copy would lose pages or add foreign ones), or a reason of extract_page_texts.
        """
        book_root = "textbooks/"
        if not textbook['fp'].startswith(book_root):  # an unknown layout: don't guess where the chapter file is
            return None
        relative_path = (f"chapters/{textbook['fp'].removeprefix(book_root)}{lang}/"
                         f"{self.activity['ID']}{self.CHAPTER_FILE_END[lang]}")
        path = resolve_content_path(content_dir, relative_path)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as handle:
            found = len(extract_page_texts(handle.read()))
        if found != page_count:
            raise PageSourceError("chapter_file_page_count", f"{relative_path}: {found} pages, Looma has {page_count}")
        return PdfPageSource(relative_path, path, 1, page_count)

    def page_source(self, mongo: Database, content_dir: str, lang: str = "en") -> PdfPageSource:
        """Locates this chapter's pages of one language edition inside its textbook PDF (PDF ingest, issue #2).

        Reads the whole textbook from the local content folder when it is there, so page numbers and
        the file's sha256 match what Looma serves (its viewer opens the chapter at chapters.pn, or npn in Nepali).
        The page range uses the same arithmetic as split.py:79-81, including Skip's Feb 2025 len=0 skip.
        Without the book, the chapter's own PDF is read instead (_chapter_file). Page numbers then count from that
        file's first page, so file and page still open the right page. This lets a chapter be ingested without its
        whole book (the maths chapters of the retrieval test, 2026-12-26). With neither, the book's path is returned
        and opening it reports the missing file.

        Args:
            mongo: the looma database (read only: textbooks.find_one, chapters.find_one).
            content_dir: the local copy of Looma's content folder.
            lang: "en" (textbooks.fn, chapters.pn/len; the default) or "np" (textbooks.nfn, chapters.npn/nlen).

        Raises:
            ValueError: lang is not "en" or "np".
            PageSourceError: "textbook_not_found", "textbook_record_incomplete", "no_english_textbook",
                "no_nepali_textbook", "chapter_not_found", "no_page_range", "path_outside_content_dir", or a
                reason of _chapter_file.
        """
        if lang not in self.EDITIONS:
            raise ValueError(f"lang must be one of {', '.join(self.EDITIONS)}, not {lang!r}")
        file_field, first_field, count_field, no_edition = self.EDITIONS[lang]
        chapter_id = self.activity['ID']
        try:
            _, _, _, _, textbook = chapter_url_from_id(chapter_id, files_dir='', textbook=None, mongo=mongo)
        except TypeError as error:  # find_one returned None, so chapter_url_from_id indexes None
            raise PageSourceError("textbook_not_found", chapter_id) from error
        except KeyError as error:
            raise PageSourceError("textbook_record_incomplete", f"{chapter_id}: no {error}") from error
        file_name = textbook.get(file_field) or ''
        if not file_name:
            raise PageSourceError(no_edition, textbook.get('prefix', chapter_id))

        chapter = mongo.chapters.find_one({"_id": chapter_id})
        if chapter is None:
            raise PageSourceError("chapter_not_found", chapter_id)
        first_page = parse_looma_int(chapter.get(first_field))
        page_count = parse_looma_int(chapter.get(count_field))
        if first_page is None or page_count is None or first_page < 1 or page_count < 1:
            raise PageSourceError("no_page_range", f"{chapter_id}: {first_field}={chapter.get(first_field)!r} "
                                                   f"{count_field}={chapter.get(count_field)!r}")

        relative_path = textbook['fp'] + file_name
        path = resolve_content_path(content_dir, relative_path)
        if not os.path.exists(path):
            chapter_file = self._chapter_file(textbook, content_dir, lang, page_count)
            if chapter_file:
                return chapter_file
        return PdfPageSource(relative_path, path, first_page, first_page + page_count - 1)
