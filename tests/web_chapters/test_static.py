"""Tests for the page files in appai/web_chapters/static: the rules that keep them working inside Looma.

Looma's own JavaScript is ES5, its pages are bilingual, the Looma Box has no internet, and a class reads the screen from
the back row of a lit room. A browser is not needed here; the browser checks are described in docs/chapter-matching.md.
Run: python -m unittest tests.web_chapters.test_static
"""

import os
import re
import unittest
import xml.etree.ElementTree as ElementTree

from appai.web_chapters.server import REVIEW_HEADER, STATIC_DIR, WIDTHS

PAGES = {"index.html": "class.js", "review.html": "review.js"}
SCRIPTS = ("common.js", *PAGES.values())
STYLES = ("looma.css", "class.css", "review.css")
THEMES = ("calm", "classic")
# Light on the wall in lux: the projector's white and the lamps of the room (docs/chapter-matching.md, "Screen rules").
PROJECTOR, ROOM = 350, 130
# (ink, what it stands on) of everything a class reads, as named in looma.css.
READ_BY_A_CLASS = (("page-ink", "page"), ("bar-ink", "bar"), ("rail-ink", "rail-button"), ("button-ink", "button"),
                   ("ink", "card"), ("soft", "card"), ("chosen-ink", "chosen"), ("main-ink", "main"), ("tag-ink", "tag"),
                   ("kind-ink", "watch"), ("kind-ink", "read"), ("kind-ink", "explore"))
# Comments and strings, which may hold any text.
NOT_CODE = re.compile(r"/\*.*?\*/|//[^\n]*|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"", re.S)
COMMENT = re.compile(r"/\*.*?\*/|<!--.*?-->", re.S)
NEWER_THAN_ES5 = re.compile(r"=>|`|\b(?:let|const|class|async|await|import|export)\b|\.\.\.|\bfetch\s*\(|\bPromise\b")
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def read(name: str) -> str:
    with open(os.path.join(STATIC_DIR, name), encoding="utf-8") as handle:
        return handle.read()


def words() -> dict[str, tuple[str, str]]:
    """The WORDS table of common.js: key -> (English, Nepali)."""
    table = read("common.js").split("var WORDS = {", 1)[1].split("\n    };", 1)[0]
    string = r"'(?:\\.|[^'\\])*'(?:\s*\+\s*'(?:\\.|[^'\\])*')*"
    return {key: (english, nepali) for key, english, nepali in
            re.findall(rf"(\w+): \[({string}),\s*({string})\]", table)}


def table_of(name: str) -> dict[str, str]:
    """A table of plain strings in common.js, such as GROUPS."""
    return dict(re.findall(r"(\w+): '([\w-]+)'", re.search(rf"var {name} = \{{(.*?)\}};", read("common.js"), re.S)[1]))


def rules(name: str) -> list[tuple[str, str]]:
    """The (selectors, declarations) of a style sheet, with those inside @media."""
    return [(selectors.strip(), rule) for selectors, rule in
            re.findall(r"([^{}]+)\{([^{}]*)\}", COMMENT.sub("", read(name)))]


def colours(theme: str, inside: str = "") -> dict[str, str]:
    """The colours of looma.css in a theme, and inside a part that changes some of them again, such as ".bar"."""
    def block(selector: str) -> dict[str, str]:
        return {name: colour for selectors, rule in rules("looma.css") if selector in selectors.split(", ")
                for name, colour in re.findall(r"--([\w-]+): (#[0-9A-Fa-f]{6})", rule)}
    classic = 'html[data-theme="classic"]'
    return {**block("html"), **(block(classic) if theme == "classic" else {}),
            **(block(f"{classic} {inside}") if theme == "classic" and inside else {})}


def light(colour: str) -> float:
    """How much light a #rrggbb colour gives, from 0 (black) to 1 (white), as WCAG 2 defines it."""
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_on_the_wall(one: str, two: str) -> float:
    """Contrast that is left on a projector's wall. The room's light falls on the dark parts too, so black is grey."""
    dark, bright = sorted((light(one), light(two)))
    return (bright * PROJECTOR + ROOM) / (dark * PROJECTOR + ROOM)


def size(selector: str) -> float:
    """The font size of a rule on a wide projector, as a share of the picture height."""
    value = next(found[1] for name in ("looma.css", "class.css") for selectors, rule in rules(name)
                 if selectors == selector and (found := re.search(r"font-size: ([^;]+);", rule)))
    if value.startswith("var("):
        value = re.search(rf"{value[4:-1]}: ([^;]+);", read("looma.css"))[1]
    return float(value.removesuffix("vh"))


class WordsTest(unittest.TestCase):
    def test_every_word_of_the_class_view_is_in_both_languages(self):
        table = words()
        self.assertGreater(len(table), 60)
        for key, (english, nepali) in table.items():
            if key in ("pdf", "language"):        # "PDF" is the same word; the language button names the other language
                continue
            with self.subTest(key):
                self.assertRegex(nepali, DEVANAGARI)
                self.assertNotRegex(english, DEVANAGARI)
                self.assertEqual(sorted(re.findall(r"\{\w+\}", english)), sorted(re.findall(r"\{\w+\}", nepali)))

    def test_every_word_that_is_used_exists_and_none_is_left_over(self):
        table = words()
        used = set(re.findall(r'data-(?:t|tip)="(\w+)"', read("index.html")))
        for name in SCRIPTS:
            for call in re.findall(r"(?:LP\.|\b)t\(([^()]*)", read(name)):
                used |= set(re.findall(r"'(\w+)'", call.split(", {")[0]))
        used |= {*table_of("GROUPS"), *table_of("GROUPS").values()}      # t(resource.kind), t(its verb)
        self.assertEqual(used - set(table), set())
        self.assertEqual(set(table) - used, set())

    def test_two_buttons_never_carry_the_same_word(self):
        table = words()
        rail = re.findall(r'data-t="(\w+)"', read("index.html").split('id="rail"', 1)[1].split("</nav>", 1)[0])
        for language in (0, 1):
            shown = [table[key][language] for key in {*rail, *table_of("GROUPS").values()}]
            with self.subTest(language):
                self.assertEqual(len(set(shown)), len(shown))

    def test_the_help_text_names_the_keys_that_work(self):
        code = read("class.js")
        per_screen = re.search(r"var PER_SCREEN = (\d)", code)[1]
        english, nepali = words()["help_keys"]
        self.assertIn(f"1 to {per_screen} choose", english)
        self.assertIn(f"१ देखि {'०१२३४५६७८९'[int(per_screen)]} ले छान्छ", nepali)
        self.assertIn(f"/^[1-{per_screen}]$/", code)
        for letter in "RFC":
            with self.subTest(letter):
                self.assertRegex(english, rf"\b{letter}\b")
                self.assertRegex(nepali, rf"\b{letter}\b")
                self.assertRegex(code, rf"'{letter.lower()}'")


class IconsAndPicturesTest(unittest.TestCase):
    def test_every_button_beside_the_book_has_its_word_and_its_icon(self):
        rail = read("index.html").split('id="rail"', 1)[1].split("</nav>", 1)[0]
        buttons = re.findall(r"<button.*?</button>", rail)
        self.assertEqual(len(buttons), 7)
        for button in buttons:
            with self.subTest(button):
                self.assertIn("data-t=", button)
                self.assertRegex(button, r'class="(?:icon i-[\w-]+|letters)"')

    def test_every_kind_of_resource_has_a_verb_and_an_icon(self):
        kinds, verbs = table_of("GROUPS"), table_of("GROUP_ICONS")
        self.assertEqual(set(kinds), {"video", "wikipedia", "simulation", "web", "pdf"})      # server.py, kinds it sends
        self.assertEqual(set(verbs), set(kinds.values()))
        for verb in verbs:                                          # the colour behind its icon
            self.assertIn(f".{verb} {{ --kind: var(--{verb}); }}", read("class.css"))

    def test_every_icon_and_picture_exists_and_none_is_left_over(self):
        rules = dict(re.findall(r"\.i-([\w-]+) \{ --icon: url\(images/([\w-]+\.svg)\); \}", read("looma.css")))
        used = set(table_of("GROUP_ICONS").values())
        for name in PAGES:
            used |= set(re.findall(r'class="icon i-([\w-]+)"', read(name)))
        for name in SCRIPTS:
            used |= set(re.findall(r"\bicon\('([\w-]+)'", read(name)))
        self.assertEqual(set(rules), used)
        self.assertEqual(rules, {name: f"{name}.svg" for name in rules})
        pictures = set(re.findall(r"[\w-]+\.(?:png|jpe?g)", "".join(map(read, (*SCRIPTS, *PAGES, *STYLES)))))
        self.assertEqual(pictures | set(rules.values()), set(os.listdir(os.path.join(STATIC_DIR, "images"))))

    def test_an_icon_is_one_small_drawing_on_the_same_grid(self):
        folder = os.path.join(STATIC_DIR, "images")
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".svg"):
                continue
            path = os.path.join(folder, name)
            root = ElementTree.parse(path).getroot()
            with self.subTest(name):
                self.assertEqual(root.get("viewBox"), "0 0 24 24")
                self.assertEqual({child.tag.split("}")[1] for child in root}, {"path"})
                self.assertLess(os.path.getsize(path), 1024)


class ScreenRulesTest(unittest.TestCase):
    """The rules for a class that reads a wall, docs/chapter-matching.md, "Screen rules"."""

    def test_what_the_back_row_reads_is_large_enough(self):
        for selector, least in ((".card .title", 6.0), ("#question", 6.0), (".card .what", 4.4), (".card .page", 4.4),
                                (".bar h1", 4.4), (".entry b", 4.4), (".entry", 3.6), (".kind", 3.6)):
            with self.subTest(selector):
                self.assertGreaterEqual(size(selector), least)

    def test_there_are_four_text_sizes(self):
        """Only a text that is too long for its box may leave them: a rule with data-fit."""
        for name in ("looma.css", "class.css"):
            for selector, rule in rules(name):
                for value in re.findall(r"font-size: ([^;]+);", rule):
                    if "data-fit" in selector or re.search(r"\.icon|\.letters|::cue|:lang", selector):
                        continue
                    with self.subTest(f"{name} {selector}"):
                        self.assertRegex(value, r"^var\(--t[1-4]\)$")

    def test_every_colour_pair_is_readable_on_the_wall(self):
        """At least 3:1 with the room's light on it. Black on white, the best there is, has 3.7."""
        for theme in THEMES:
            for inside in ("", ".bar", ".rail"):
                found = colours(theme, inside)
                for ink, ground in READ_BY_A_CLASS:
                    with self.subTest(f"{theme} {inside}: {ink} on {ground}"):
                        self.assertGreaterEqual(contrast_on_the_wall(found[ink], found[ground]), 3)

    def test_a_chosen_button_differs_from_the_others_in_light_and_not_only_in_colour(self):
        """White and yellow look the same on a pale wall, so a chosen tab must not stand beside a white one."""
        for theme in THEMES:
            found = colours(theme, ".bar")
            with self.subTest(theme):
                self.assertGreaterEqual(contrast_on_the_wall(found["chosen"], found["tab"]), 3)

    def test_colours_are_named_once(self):
        """A theme can only change what is a name in looma.css."""
        for name in ("class.css", "review.css"):
            with self.subTest(name):
                self.assertEqual(re.findall(r"#[0-9A-Fa-f]{3,8}\b(?=[\s;,)])|\b(?:yellow|white|black)\b(?!-)",
                                            COMMENT.sub("", read(name))), [])
        known = set(colours("calm"))
        for theme_only in (colours("classic"), colours("classic", ".bar"), colours("classic", ".rail")):
            self.assertEqual(set(theme_only) - known, set())


class RulesOfLoomaTest(unittest.TestCase):
    def test_scripts_are_es5(self):
        for name in SCRIPTS:
            code = NOT_CODE.sub(" ", read(name))
            with self.subTest(name):
                self.assertEqual(NEWER_THAN_ES5.findall(code), [])

    def test_pages_load_nothing_from_the_internet_and_no_inline_code(self):
        for page in PAGES:
            text = COMMENT.sub("", read(page))
            with self.subTest(page):
                self.assertNotRegex(text, r"https?://|<script>|<style|\sstyle=|\son\w+=")
        for name in (*SCRIPTS, *STYLES):
            with self.subTest(name):
                self.assertNotRegex(COMMENT.sub("", read(name)), r"https?://|@import|innerHTML|eval\(")

    def test_the_theme_is_set_before_the_page_is_drawn(self):
        """common.js sets it, so it comes first and in the head; the page's own script needs the page, so it comes last."""
        for page, script in PAGES.items():
            head, body = read(page).split("</head>", 1)
            with self.subTest(page):
                self.assertEqual(re.findall(r'<script src="static/([\w.-]+)"></script>', head), ["common.js"])
                self.assertEqual(re.findall(r'<script src="static/([\w.-]+)"></script>', body), [script])
                self.assertRegex(body, r"</script>\s*</body>")

    def test_every_element_the_scripts_use_exists(self):
        for page, script in PAGES.items():
            ids = re.findall(r'\sid="([\w-]+)"', read(page))
            used = set(re.findall(r"(?:\$|\bon|\bshow|\bactive)\('([\w-]+)'[,)]", read(script)))
            with self.subTest(script):
                self.assertEqual(len(set(ids)), len(ids))
                self.assertGreater(len(used), 5)
                self.assertEqual(used - set(ids), set())

    def test_a_pdf_is_never_put_in_a_sandbox(self):
        """Browsers show an empty frame for a PDF in a sandbox. So one function makes every frame, and it knows that."""
        for name in SCRIPTS:
            with self.subTest(name):
                self.assertEqual(read(name).count("'iframe'"), 1 if name == "common.js" else 0)
        frame = read("common.js").split("function frame(resource) {", 1)[1].split("\n    }", 1)[0]
        self.assertRegex(frame, r"if \(resource\.kind !== 'pdf'\) \{\s*node\.setAttribute\('sandbox'")

    def test_the_browser_and_the_server_agree(self):
        listed = re.search(r"var WIDTHS = \[([\d, ]+)\]", read("common.js"))[1]
        self.assertEqual(tuple(int(width) for width in listed.split(",")), WIDTHS)
        self.assertIn(f"setRequestHeader('{REVIEW_HEADER}', '1')", read("common.js"))


if __name__ == "__main__":
    unittest.main()
