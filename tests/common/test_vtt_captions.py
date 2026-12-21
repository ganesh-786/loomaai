"""Tests for appai/common/vtt_captions.py: WebVTT caption files to plain caption text.

Run: python -m unittest discover -s tests -t .   (offline; no Mongo, Qdrant or network)
"""

import unittest

from appai.common.vtt_captions import CaptionError, caption_lang, caption_text, parse_vtt, video_name

# The shape of Looma's TED captions (TED/Why is Mount Everest so tall_np.vtt, 2026-12-08): no cue ids, mm:ss.mmm.
NEPALI = """WEBVTT

00:00.000 --> 00:12.640
हरेक वसन्त ऋतुमा, सयौँ कलाकारहरू चोमोलङ्मा चढ्ने सपना देख्छन्, जसलाई

00:12.640 --> 00:14.760
एभरेस्ट पर्वतको नामले पनि चिनिन्छ।
"""


class ParseVttTest(unittest.TestCase):
    def test_cues_keep_their_times_and_text_in_order(self):
        cues = parse_vtt(NEPALI)
        self.assertEqual([(c.start_s, c.end_s) for c in cues], [(0.0, 12.64), (12.64, 14.76)])
        self.assertEqual(cues[1].text, "एभरेस्ट पर्वतको नामले पनि चिनिन्छ।")

    def test_cue_ids_notes_settings_hours_bom_and_crlf_are_handled(self):
        raw = ("﻿WEBVTT - TED\r\n\r\nNOTE made by hand\r\nsecond note line\r\n\r\n"
               "intro\r\n01:00:01.500 --> 01:00:03.000 align:start line:90%\r\nFirst line\r\nsecond line\r\n\r\n"
               "00:00:04.000 --> 00:00:05.250\r\nThird\r\n")
        cues = parse_vtt(raw)
        self.assertEqual([(c.start_s, c.end_s, c.text) for c in cues],
                         [(3601.5, 3603.0, "First line\nsecond line"), (4.0, 5.25, "Third")])

    def test_a_file_without_the_webvtt_header_is_refused(self):
        with self.assertRaises(CaptionError):
            parse_vtt("1\n00:00:01,000 --> 00:00:02,000\nAn SRT file\n")

    def test_a_file_without_cues_is_refused(self):
        with self.assertRaises(CaptionError):
            parse_vtt("WEBVTT\n\nNOTE nothing here\n")

    def test_a_cue_ending_before_it_starts_is_refused(self):
        with self.assertRaises(CaptionError):
            parse_vtt("WEBVTT\n\n00:05.000 --> 00:04.000\nBackwards\n")

    def test_a_bad_timestamp_is_refused(self):
        with self.assertRaises(CaptionError):
            parse_vtt("WEBVTT\n\n00:0x.000 --> 00:04.000\nBroken\n")

    def test_a_cue_with_no_text_is_dropped(self):
        cues = parse_vtt("WEBVTT\n\n00:01.000 --> 00:02.000\n\n00:02.000 --> 00:03.000\nkept\n")
        self.assertEqual([c.text for c in cues], ["kept"])


class CaptionNamesTest(unittest.TestCase):
    def test_np_suffix_means_nepali_and_anything_else_english(self):
        self.assertEqual(caption_lang("TED/Is DNA the future of data storage_np.vtt"), "np")
        self.assertEqual(caption_lang("TED/Why is Mount Everest so tall.vtt"), "en")

    def test_video_name_drops_the_folder_the_language_suffix_and_the_extension(self):
        self.assertEqual(video_name("TED/Why is Mount Everest so tall_np.vtt"), "Why is Mount Everest so tall")
        self.assertEqual(video_name("TED/Cross_The_River_Riddle.vtt"), "Cross_The_River_Riddle")


class CaptionTextTest(unittest.TestCase):
    def test_lines_are_joined_into_sentences_at_the_devanagari_full_stop(self):
        raw = NEPALI + "\n00:14.760 --> 00:20.160\nबेस क्याम्पमा अध्ययन गर्छन्।\n"
        text = caption_text(parse_vtt(raw))
        self.assertEqual(text, "हरेक वसन्त ऋतुमा, सयौँ कलाकारहरू चोमोलङ्मा चढ्ने सपना देख्छन्, जसलाई "
                               "एभरेस्ट पर्वतको नामले पनि चिनिन्छ।\nबेस क्याम्पमा अध्ययन गर्छन्।")

    def test_known_limit_a_single_final_full_stop_keeps_the_caption_lines(self):
        # clean_video_captions_text.SENTENCE_END needs a space after the stop, so with one sentence end only at the
        # very end it keeps the lines (a known limit of the shared cleaner; real captions have many sentences).
        self.assertEqual(caption_text(parse_vtt(NEPALI)).count("\n"), 1)

    def test_tags_sound_notes_and_repeated_lines_are_removed(self):
        raw = ("WEBVTT\n\n00:01.000 --> 00:02.000\n<i>[Music]</i>\n\n00:02.000 --> 00:03.000\n"
               "Genes come from parents.\n\n00:03.000 --> 00:04.000\nGenes come from parents.\n\n"
               "00:04.000 --> 00:05.000\n&gt;&gt; And from <b>their</b> parents.\n")
        self.assertEqual(caption_text(parse_vtt(raw)), "Genes come from parents.\nAnd from their parents.")


if __name__ == "__main__":
    unittest.main()
