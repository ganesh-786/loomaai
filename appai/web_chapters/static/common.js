/*
 * Shared parts of the class view and the review page: words in English and Nepali, the two looks, server calls, page
 * elements and the page-by-page reader.
 *
 * ES5 only, no library, like the rest of Looma, which runs on old browsers. Everything is in the one global LP. Text
 * from the server is always added as text, never as HTML. Every page loads this file in its <head>, so that the look is
 * set before anything is drawn.
 */
var LP = (function () {
    'use strict';

    /* [English, Nepali]. Looma's own words are used where it has them (includes/looma-translations.php). */
    var WORDS = {
        science: ['Science', 'विज्ञान'],
        grade: ['Grade {n}', 'कक्षा {n}'],
        chapters: ['Chapters', 'अध्यायहरू'],
        english_chapters: ['English textbook', 'अङ्ग्रेजी पाठ्यपुस्तक'],
        nepali_chapters: ['Nepali textbook', 'नेपाली पाठ्यपुस्तक'],
        continue_at: ['Continue: {title}, page {n}', 'जारी राख्नुहोस्: {title}, पृष्‍ठ {n}'],
        page: ['Page {n}', 'पृष्‍ठ {n}'],
        pages: ['Pages', 'पृष्‍ठहरू'],
        show_pages: ['Show pages', 'पृष्‍ठहरू देखाउनुहोस्'],
        previous: ['Previous page', 'अघिल्लो पृष्‍ठ'],
        next: ['Next page', 'पछिल्लो पृष्‍ठ'],
        previous_list: ['Previous', 'अघिल्लो'],
        next_list: ['Next', 'पछिल्लो'],
        zoom_in: ['Larger', 'ठूलो पार्नुहोस्'],
        page_width: ['Text width', 'पाठको चौडाइ'],
        page_fit: ['Whole page', 'पूरा पृष्‍ठ'],
        resources: ['Resources', 'स्रोतहरू'],
        this_topic: ['This topic', 'यो विषय'],
        this_page: ['This page', 'यो पृष्‍ठ'],
        whole_chapter: ['Whole chapter', 'पूरा अध्याय'],
        on_this_page: ['on this page', 'यस पृष्‍ठमा'],
        on_this_topic: ['on this topic', 'यस विषयमा'],
        in_chapter: ['in this chapter', 'यस अध्यायमा'],
        all: ['All', 'सबै'],
        watch: ['Watch', 'हेर्नुहोस्'],
        read: ['Read', 'पढ्नुहोस्'],
        explore: ['Explore', 'प्रयोग गर्नुहोस्'],
        video: ['Video', 'भिडियो'],
        wikipedia: ['Wikipedia', 'विकिपीडिया'],
        simulation: ['Simulation', 'सिमुलेसन'],
        web: ['Web page', 'वेब पृष्‍ठ'],
        pdf: ['PDF', 'PDF'],
        not_reviewed: ['Not reviewed', 'जाँच भएको छैन'],
        preview: ['PREVIEW: a computer chose the resources, topics and answers. Nobody has checked them yet.',
                  'पूर्वावलोकन: स्रोत, विषय र उत्तर कम्प्युटरले छानेको हो। कसैले अझै जाँचेको छैन।'],
        none_yet: ['No approved resources in this chapter yet.', 'यस अध्यायमा अझै स्वीकृत स्रोत छैन।'],
        find: ['Find', 'खोज्नुहोस्'],
        find_in: ['Find in {title}', '{title}: खोज्नुहोस्'],
        key_words: ['Key words', 'शब्दावली'],
        check: ['Check', 'जाँच'],
        check_question: ['Check question', 'जाँच प्रश्न'],
        question_of: ['Question {n} of {total}', 'प्रश्न {n} / {total}'],
        in_your_book: ['Your book, page {n}', 'पुस्तकको पृष्‍ठ {n}'],
        look_at_picture: ['Look at the picture on page {n} of your book.', 'पुस्तकको पृष्‍ठ {n} को चित्र हेर्नुहोस्।'],
        hands_up: ['Hands up for A, B, C or D. Then talk with your partner.',
                   'अ, आ, इ वा ई मा हात उठाउनुहोस्। अनि साथीसँग छलफल गर्नुहोस्।'],
        show_answer: ['Show the answer', 'उत्तर देखाउनुहोस्'],
        answer: ['The answer is {letter}.', 'उत्तर {letter} हो।'],
        answer_page: ['The answer is {letter}. Your book explains it on page {n}.',
                      'उत्तर {letter} हो। पुस्तकको पृष्‍ठ {n} मा यसबारे पढ्नुहोस्।'],
        next_question: ['Next question', 'अर्को प्रश्न'],
        ended: ['The video has ended.', 'भिडियो सकियो।'],
        again: ['Watch again', 'फेरि हेर्नुहोस्'],
        back_to_page: ['Back to page {n}', 'पृष्‍ठ {n} मा फिर्ता'],
        back: ['Back', 'फिर्ता'],
        new_tab: ['Open in a new tab', 'नयाँ ट्याबमा खोल्नुहोस्'],
        cannot_open: ['This resource can\'t be opened on this computer.', 'यो स्रोत यस कम्प्युटरमा खोल्न सकिएन।'],
        page_missing: ['This page can\'t be shown.', 'यो पृष्‍ठ देखाउन सकिएन।'],
        loading: ['One moment…', 'एकछिन पर्खनुहोस्…'],
        server_down: ['Looma does not answer. Check that it is running, then try again.',
                      'लुमाले जवाफ दिएन। लुमा चलेको छ कि छैन हेर्नुहोस् र फेरि प्रयास गर्नुहोस्।'],
        try_again: ['Try again', 'फेरि प्रयास गर्नुहोस्'],
        full_screen: ['Full screen', 'पूरा स्क्रीन'],
        exit_full_screen: ['Exit full screen', 'पूरा स्क्रीनबाट निकास'],
        help: ['Help', 'मदत'],
        close: ['Close', 'बन्द गर्नुहोस्'],
        language: ['नेपाली', 'English'],
        colours: ['Colours', 'रङ'],
        calm: ['Calm', 'शान्त'],
        classic: ['Looma Classic', 'लुमा क्लासिक'],
        help_read: ['Read the page together. Press a picture or a line to make it larger. Press again to go back.',
                    'पृष्‍ठ सँगै पढ्नुहोस्। चित्र वा पाठमा थिच्दा त्यो ठूलो हुन्छ। फेरि थिच्दा पहिलेको आकारमा फर्किन्छ।'],
        help_choose: ['Press Resources to see what Looma has for this topic. Choose a picture, or press its number.',
                      'यस विषयका लागि लुमामा के छ हेर्न स्रोतहरू थिच्नुहोस्। चित्र छान्नुहोस् वा त्यसको नम्बर थिच्नुहोस्।'],
        help_watch: ['Watch it in full size. The buttons hide while a video plays; move the mouse to see them. ' +
                     'Back returns to the same page.',
                     'ठूलो आकारमा हेर्नुहोस्। भिडियो चल्दा बटनहरू लुक्छन्; माउस चलाउँदा देखिन्छन्। ' +
                     'फिर्ता थिच्दा उही पृष्‍ठमा पुगिन्छ।'],
        help_check: ['Press Check for a question from the book. The class puts up hands first; then show the answer.',
                     'पुस्तकको प्रश्नका लागि जाँच थिच्नुहोस्। पहिले कक्षाले हात उठाउँछ, अनि उत्तर देखाउनुहोस्।'],
        help_find: ['Press Find to see the topics of the chapter. Press a topic or a key word to open its page.',
                    'अध्यायका विषयहरू हेर्न खोज्नुहोस् थिच्नुहोस्। विषय वा शब्द थिच्दा त्यसको पृष्‍ठ खुल्छ।'],
        help_keys: ['Keys: Page Down and Page Up move, R opens Resources, F opens Find, C opens Check, ' +
                    '1 to 4 choose, Esc goes back. A presenter clicker works too.',
                    'किहरू: Page Down र Page Up ले सार्छ, R ले स्रोतहरू, F ले विषयहरू र C ले जाँच खोल्छ, ' +
                    '१ देखि ४ ले छान्छ, Esc ले फिर्ता लैजान्छ। प्रिजेन्टर क्लिकर पनि चल्छ।']
    };

    /* What a class does with a resource, and the icon for it. Verbs, because students read them from the back row. */
    var GROUPS = {video: 'watch', simulation: 'explore', wikipedia: 'read', web: 'read', pdf: 'read'};
    var GROUP_ICONS = {watch: 'play', read: 'book', explore: 'flask'};
    var LETTERS = {en: ['A', 'B', 'C', 'D'], np: ['अ', 'आ', 'इ', 'ई']};       /* the options of a question, as a class says them */
    /* The makers whose logo Looma has. */
    var LOGOS = {khan: 'logo-khan.jpeg', wikipedia: 'logo-wikipedia.jpg', PhET: 'logo-phet.png', TED: 'logo-ted.jpg',
                 'TED Ed': 'logo-ted.jpg'};
    var WIDTHS = [240, 800, 1200, 1600, 2000];      /* the widths the server draws (server.py, WIDTHS) */
    var KEEP = 3;                                   /* pages kept on each side of the current one; the rest are freed */
    var language = 'en';

    /* A stored value, or null. Storage can be switched off in the browser, and the page must still work. */
    function recall(name) {
        try { return window.localStorage.getItem('looma-chapters-' + name); } catch (e) { return null; }
    }
    function remember(name, value) {
        try { window.localStorage.setItem('looma-chapters-' + name, value); } catch (e) { /* works without it */ }
    }

    /* The look: 'calm', or 'classic' for Looma's yellow bars. Both are lists of colours in looma.css. */
    function theme() { return document.documentElement.getAttribute('data-theme'); }
    function setTheme(name) {
        document.documentElement.setAttribute('data-theme', name === 'classic' ? 'classic' : 'calm');
        remember('theme', theme());
    }

    /* A number as a language writes it, by default the current one: the Nepali book prints ९० for 90. */
    function digits(number, lang) {
        return (lang || language) !== 'np' ? String(number) : String(number).replace(/\d/g, function (digit) {
            return String.fromCharCode(0x0966 + Number(digit));
        });
    }

    /* The words for `key` in the current language, with {name} filled in from `values`. A text in `values` stays as it
       is, so that the book's own "1:2:1" is not changed; a number gets the digits of the language. */
    function t(key, values) {
        return WORDS[key][language === 'np' ? 1 : 0].replace(/\{(\w+)\}/g, function (all, name) {
            var value = values && values[name];
            return value === undefined ? all : typeof value === 'number' ? digits(value) : value;
        });
    }

    function setLanguage(value) {
        language = value === 'np' ? 'np' : 'en';
        remember('language', language);
        document.documentElement.lang = language === 'np' ? 'ne' : 'en';
    }

    /* Title of a chapter, topic or resource in the current language, in English when it has no Nepali title. */
    function titleOf(thing) { return language === 'np' && thing.title_np ? thing.title_np : thing.title; }

    /* A sentence of the book. The Nepali edition prints a space before its full stop and its question mark; a space that
       doesn't break keeps the sign from standing alone on the next line. */
    function sentence(text) { return text.replace(/ ([।?])/g, '\u00a0$1'); }

    /* Fills in the words of every element with data-t (its text) or data-tip (its tooltip and label). */
    function translate(root) {
        var i, list = root.querySelectorAll('[data-t]');
        for (i = 0; i < list.length; i++) { list[i].textContent = t(list[i].getAttribute('data-t')); }
        list = root.querySelectorAll('[data-tip]');
        for (i = 0; i < list.length; i++) {
            list[i].title = t(list[i].getAttribute('data-tip'));
            list[i].setAttribute('aria-label', list[i].title);
        }
    }

    /* Creates an element. attrs: plain attributes, plus text (its text) and onclick. children: elements to add. */
    function el(tag, attrs, children) {
        var node = document.createElement(tag), name, i;
        for (name in attrs || {}) {
            if (!Object.prototype.hasOwnProperty.call(attrs, name)) { continue; }
            if (name === 'text') { node.textContent = attrs.text; }
            else if (name === 'onclick') { node.addEventListener('click', attrs.onclick); }
            else { node.setAttribute(name, attrs[name]); }
        }
        for (i = 0; i < (children || []).length; i++) { if (children[i]) { node.appendChild(children[i]); } }
        return node;
    }

    /* An icon of static/images in the colour of the text around it (looma.css, .icon). */
    function icon(name) { return el('i', {'class': 'icon i-' + name}); }

    function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }

    /* Calls the server. done(data) on success; failed(message) otherwise. body: an object to send, or null. */
    function call(url, body, done, failed) {
        var request = new XMLHttpRequest();
        request.open(body ? 'POST' : 'GET', url);
        request.timeout = 15000;
        if (body) {
            request.setRequestHeader('Content-Type', 'application/json');
            request.setRequestHeader('X-Looma-Review', '1');
        }
        request.onload = function () {
            var data = null;
            try { data = JSON.parse(request.responseText); } catch (e) { /* handled below */ }
            if (request.status === 200 && data) { done(data); }
            else { failed(data && data.error ? data.error : t('server_down')); }
        };
        request.onerror = request.ontimeout = function () { failed(t('server_down')); };
        request.send(body ? JSON.stringify(body) : null);
    }

    /* True when nothing in `node` is cut. A text may stick out by a third of a letter, because a font reserves more room
       above and below its letters than a line gives it; one line too many is more than a whole letter. */
    function fits(node) {
        var text = node.firstChild && node.firstChild.nodeType === 3;
        var slack = text ? parseFloat(window.getComputedStyle(node).fontSize) / 3 : 1;
        return node.scrollHeight <= node.clientHeight + slack && node.scrollWidth <= node.clientWidth + 1;
    }

    /*
     * Gives each text that may have to shrink the largest of its sizes at which nothing is cut. data-sizes says how many
     * smaller sizes it has; they are in the style sheet as [data-fit="1"] and so on. Measured and not counted in letters,
     * because Nepali, English and every font need another width.
     */
    function fit(root) {
        var list = root.querySelectorAll('[data-sizes]'), i, node, step;
        for (i = 0; i < list.length; i++) {
            node = list[i];
            for (step = 0; step <= Number(node.getAttribute('data-sizes')); step++) {
                node.setAttribute('data-fit', step);
                if (fits(node)) { break; }
            }
        }
    }

    /* The picture of a resource. The icon of its kind shows until the picture is there, and stays when there is none. */
    function thumb(resource) {
        var left = resource.thumbs.slice(), image = el('img', {alt: '', draggable: 'false', hidden: ''});
        function next() { if (left.length) { image.src = left.shift(); } }
        image.addEventListener('load', function () { image.hidden = false; });
        image.addEventListener('error', next);
        next();
        return el('span', {'class': 'picture'}, [image, icon(GROUP_ICONS[GROUPS[resource.kind]])]);
    }

    /*
     * A web page or a PDF of another site in a frame of its own. A page gets the storage of its own site back; one from
     * this server must stay in the sandbox. A PDF goes without a sandbox, because browsers show nothing for a PDF in one.
     */
    function frame(resource) {
        var node = el('iframe', {title: titleOf(resource), src: resource.url, allow: 'fullscreen'});
        if (resource.kind !== 'pdf') {
            node.setAttribute('sandbox', 'allow-scripts allow-forms allow-popups' + (resource.local ? '' : ' allow-same-origin'));
        }
        return node;
    }

    /*
     * Shows the pages of a book or PDF one under the other, as large as the box is wide.
     *
     * Only the pages near the current one hold a picture. Looma's own PDF page keeps a canvas for every page
     * (Looma-II js/looma-pdf-utilities.js): calculated, 38 pages of 10.5 MB each, about 400 MB in the browser.
     *
     * options: numbers (the page numbers from top to bottom, rising), ratio (height / width), picture(number, width) ->
     * address, onPage(number) when the current page changes.
     * page is the number of the current page and place its position, from 0.
     */
    function Reader(box, options) {
        var self = this;
        this.box = box;
        this.options = options;
        this.zoom = 1;              /* 1 is the width of the box; 'fit' shows a whole page */
        this.place = 0;
        this.page = options.numbers[0];
        clear(box);
        this.sheets = options.numbers.map(function (number) {
            return box.appendChild(el('div', {'class': 'sheet', 'data-page': number}));
        });
        this._onscroll = function () { self._look(); };
        this._onresize = function () { self.layout(); };
        box.addEventListener('scroll', this._onscroll);
        window.addEventListener('resize', this._onresize);
        this.layout();
        this.show(this.page);
    }

    /* Stops listening and frees the pictures. */
    Reader.prototype.close = function () {
        this.box.removeEventListener('scroll', this._onscroll);
        window.removeEventListener('resize', this._onresize);
        clear(this.box);
        this.sheets = [];
    };

    /* Width of a page as a share of the box. */
    Reader.prototype.share = function () {
        return this.zoom === 'fit' ? Math.min(1, this.box.clientHeight / this.options.ratio / this.box.clientWidth)
                                   : this.zoom;
    };

    /* Sizes the pages again and keeps the same part of the same page in view. */
    Reader.prototype.layout = function () {
        if (!this.box.clientWidth || !this.sheets.length) { return; }     /* hidden: sized when it is shown */
        var top = this.step ? this.box.scrollTop / this.step : 0, half = this.box.clientWidth / 2;
        var across = this.width ? (this.box.scrollLeft + half) / this.box.scrollWidth : 0.5;
        this.width = Math.floor(this.box.clientWidth * this.share());
        var height = Math.round(this.width * this.options.ratio), i;
        for (i = 0; i < this.sheets.length; i++) {
            this.sheets[i].style.width = this.width + 'px';
            this.sheets[i].style.height = height + 'px';
        }
        this.step = this.sheets.length > 1 ? this.sheets[1].offsetTop - this.sheets[0].offsetTop : height;
        this.box.scrollTop = Math.round(top * this.step);
        if (this.centred) { this.middle(); } else { this.box.scrollLeft = across * this.box.scrollWidth - half; }
        this._look();
    };

    /* Works out the current page (the one in the middle of the box) and loads the pages around it. */
    Reader.prototype._look = function () {
        if (!this.step) { return; }
        var middle = this.box.scrollTop + this.box.clientHeight / 2;
        var place = Math.max(0, Math.min(this.sheets.length - 1, Math.floor(middle / this.step)));
        this._load(place);
        if (place !== this.place) {
            this.place = place;
            this.page = this.options.numbers[place];
            this.options.onPage(this.page);
        }
    };

    Reader.prototype._load = function (place) {
        var wanted = this.width * (window.devicePixelRatio || 1), size = WIDTHS[WIDTHS.length - 1], i;
        for (i = WIDTHS.length - 1; i >= 0; i--) { if (WIDTHS[i] >= wanted) { size = WIDTHS[i]; } }
        for (i = 0; i < this.sheets.length; i++) {
            var sheet = this.sheets[i], away = Math.abs(i - place);
            if (away <= 1 && sheet.getAttribute('data-size') !== String(size)) { this._draw(sheet, i, size); }
            else if (away > KEEP && sheet.firstChild) {
                clear(sheet);
                sheet.removeAttribute('data-size');
            }
        }
    };

    Reader.prototype._draw = function (sheet, place, size) {
        var number = this.options.numbers[place], image = el('img', {alt: t('page', {n: number}), draggable: 'false'});
        var note = el('div', {'class': 'wait', text: t('loading')});
        sheet.setAttribute('data-size', size);
        if (!sheet.firstChild) { sheet.appendChild(note); }
        image.onload = function () {        /* the old picture stays until the sharper one is ready */
            if (sheet.getAttribute('data-size') !== String(size)) { return; }
            clear(sheet);
            sheet.appendChild(image);
        };
        image.onerror = function () { note.textContent = t('page_missing'); };
        image.src = this.options.picture(number, size);
    };

    /* Changes the size around a point of the box, so that the pressed picture ends up in the middle of the screen. */
    Reader.prototype.zoomAt = function (zoom, x, y) {
        var box = this.box, sheet = this.sheets[Math.min(this.sheets.length - 1,
                                                         Math.floor((box.scrollTop + y) / this.step))];
        var across = (box.scrollLeft + x - sheet.offsetLeft) / sheet.offsetWidth;
        var down = (box.scrollTop + y - sheet.offsetTop) / sheet.offsetHeight;
        this.setZoom(zoom);
        box.scrollLeft = sheet.offsetLeft + across * sheet.offsetWidth - box.clientWidth / 2;
        box.scrollTop = sheet.offsetTop + down * sheet.offsetHeight - box.clientHeight / 2;
    };

    /* Goes to the top of a page: the one with this number, else the last one before it, else the first. */
    Reader.prototype.show = function (number) {
        var place = 0, i;
        for (i = 0; i < this.sheets.length; i++) { if (this.options.numbers[i] <= number) { place = i; } }
        this.box.scrollTop = place * this.step;
        this._look();
    };

    /* Goes to the page before (-1) or after (1) the current one. */
    Reader.prototype.turn = function (dir) {
        var place = this.place + dir;
        if (this.sheets[place]) { this.show(this.options.numbers[place]); }
    };

    /* Moves by most of a screen, so that no line is skipped; dir is 1 or -1. */
    Reader.prototype.move = function (dir) { this.box.scrollTop += dir * this.box.clientHeight * 0.85; };

    Reader.prototype.setZoom = function (zoom) {
        this.zoom = zoom;
        this.layout();
        this.middle();
    };

    /* Moves the page to the middle, left to right. */
    Reader.prototype.middle = function () {
        this.box.scrollLeft = Math.max(0, (this.box.scrollWidth - this.box.clientWidth) / 2);
    };

    /* Opens a chapter in one edition of the book, 'en' or 'np'. onPage(number) is called when the current page changes. */
    function openBook(box, id, edition, numbers, ratio, onPage) {
        return new Reader(box, {numbers: numbers, ratio: ratio || 1.33, onPage: onPage, picture: function (number, width) {
            return 'book/' + edition + '/' + id + '/' + number + '.jpg?w=' + width;
        }});
    }

    /* Opens a PDF resource. Its pages count from 1. */
    function openPdf(box, resource) {
        var numbers = [], n;
        for (n = 1; n <= resource.pages; n++) { numbers.push(n); }
        return new Reader(box, {numbers: numbers, ratio: resource.ratio || 1.33, onPage: function () { /* no counter */ },
                                picture: function (number, width) {
                                    return 'pdf/' + resource.id + '/' + number + '.jpg?w=' + width;
                                }});
    }

    setTheme(recall('theme'));
    return {GROUPS: GROUPS, GROUP_ICONS: GROUP_ICONS, LETTERS: LETTERS, LOGOS: LOGOS, call: call, clear: clear, digits: digits,
            el: el, fit: fit, fits: fits, frame: frame, icon: icon, language: function () { return language; },
            openBook: openBook, openPdf: openPdf, recall: recall, remember: remember, sentence: sentence,
            setLanguage: setLanguage, setTheme: setTheme, t: t, theme: theme, thumb: thumb, titleOf: titleOf, translate: translate};
}());
