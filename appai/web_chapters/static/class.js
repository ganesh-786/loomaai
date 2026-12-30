/*
 * Class view: Read -> Choose -> Watch -> Check, one thing at a time and always at full size.
 *
 * The address holds the state, so the browser's own Back button works and a page can be bookmarked:
 *     #/                              the chapters
 *     #/10S04/90                      page 90, the number printed in the book
 *     #/10S04/90/here | /all          the resources of the topic on page 90, or of the whole chapter
 *     #/10S04/90/see/<id>             one resource
 *     #/10S04/90/find                 the topics and key words of the chapter
 *     #/10S04/90/check/<id>           one question of the book
 * The book stays open under the other screens, so Back shows the same page at the same size.
 *
 * The server decides what a class may see (server.py). A chapter whose topic list nobody has approved comes without
 * topics; then "here" is the open page instead of its topic, and there is no Find.
 * ES5 only (see common.js).
 */
(function () {
    'use strict';

    var SCREENS = ['chapters', 'choose', 'watch', 'find', 'check'];     /* and 'read', which stays open under them */
    var PER_SCREEN = 4;             /* 2 x 2 cards, so that titles can be 6% of the picture height (back row) */
    var TOPICS = 16;                /* 2 x 8 topics on the find screen; 17 of the 19 Grade 10 Science chapters fit on one */
    /* The normal size: 1.15 times the box width. It crops 6.5% of the page on each side, which is blank on all 921
       pages of the two Grade 10 Science books (docs/chapter-matching.md). Measure it before opening another book. */
    var TEXT_WIDTH = 1.15;
    var LARGER = 1.75;              /* the size when somebody presses the page */
    var ZOOMS = [0.5, 0.75, 1, TEXT_WIDTH, 1.4, LARGER, 2.25];
    var SKIP_SECONDS = 10;
    var QUIET_MS = 3000;            /* a video plays this long without a movement: the bars go away */
    var KINDS = ['watch', 'read', 'explore'];
    var chapters = null;            /* answer of /api/chapters */
    var chapter = null;             /* answer of /api/chapters/<id>, with the language it was opened in */
    var wanted = '';                /* the chapter and language that were asked for last */
    var reader = null;              /* the open book */
    var pdf = null;                 /* the open PDF resource */
    var video = null;
    var screen = 'chapters';        /* one of SCREENS or 'read', or '' while going to one */
    var came_from = '';             /* the screen before this one */
    var tab = 'here', first = 0;    /* the choose screen: which list, and its first card */
    var kind = '';                  /* the choose screen: watch | read | explore, or '' for all */
    var first_topic = 0;            /* the find screen: its first row */
    var asked = null;               /* the check screen: {list, place, shown} */
    var quiet = null, mouse = '';   /* the timer that hides the bars, and the last place of the mouse */
    var last_here = null;           /* what the Resources button stood for before the page changed */
    var address = '';               /* the address this page last read or wrote */

    function $(id) { return document.getElementById(id); }
    function on(id, action) { $(id).addEventListener('click', action); }
    function show(id, yes) { $(id).hidden = !yes; }
    function mark(node, name, yes) { node.classList[yes ? 'add' : 'remove'](name); }
    function active(id, yes) { mark($(id), 'active', yes); }

    /* ---------- where we are ---------- */

    function go(hash) { window.location.hash = hash; }
    function at(rest) { return '#/' + chapter.id + '/' + reader.page + (rest || ''); }

    /* Shows what the address says. */
    function route() {
        var parts = window.location.hash.replace(/^#\/?/, '').split('/');
        address = window.location.hash;
        if (!chapters) { return; }
        if (!parts[0]) { showChapters(); return; }
        if (!chapter || chapter.id !== parts[0] || chapter.language !== LP.language()) {
            open(parts[0], function () { place(parts); });
        } else { place(parts); }
    }

    function place(parts) {
        var page = parseInt(parts[1], 10) || 0, what = parts[2];
        came_from = screen;
        screen = '';            /* still on the way: turning to the page must not change the address */
        if ($('read').hidden) {     /* coming from the chapters: a hidden book can't be turned, and the window may have changed */
            show('read', true);
            reader.layout();
        }
        if (page !== reader.page) { reader.show(page); }
        if (what === 'here' || what === 'all') { choose(what); }
        else if (what === 'see') { watch(parts[3]); }
        else if (what === 'find' && chapter.topics.length) { find(); }
        else if (what === 'check') { check(parts[3]); }
        else { read(); }
    }

    function show_only(name) {
        screen = name;
        SCREENS.forEach(function (id) { show(id, id === name); });
        show('read', name !== 'chapters' && !!chapter);
        show('problem', false);
        active('home', name === 'chapters');
        active('find-open', name === 'find');
        active('check-open', name === 'check');
        $('back').disabled = name === 'chapters';
        if (name !== 'watch') { stop(); }
        if (reader) { show_tools(); }
    }

    /* Find and Check are there only when something is behind them: no empty promise. */
    function show_tools() {
        show('find-open', screen !== 'chapters' && chapter.topics.length > 0);
        show('check-open', screen !== 'chapters' && questions(section()).length > 0);
        [].forEach.call(document.querySelectorAll('.where-to'), function (node) {
            node.textContent = LP.t('page', {n: reader.page});
        });
    }

    function problem(text, again) {
        var box = $('problem');
        LP.clear(box);
        box.appendChild(LP.el('div', {text: text}));
        box.appendChild(LP.el('button', {'class': 'text-button main', text: LP.t('try_again'), onclick: again}));
        SCREENS.concat('read').forEach(function (id) { show(id, false); });
        show('problem', true);
    }

    /* ---------- the topic of the open page ---------- */

    /* Position in chapter.topics of the topic or exercise that the open page belongs to: the last one that starts on it
       or before it, else the first (the same rule as section_at in chapter_outline.py). -1 without a topic list. */
    function section() {
        var found = chapter.topics.length ? 0 : -1;
        chapter.topics.forEach(function (topic, i) { if (topic.page <= reader.page) { found = i; } });
        return found;
    }

    function here() {
        var now = section();
        return chapter.resources.filter(function (r) { return now < 0 ? r.page === reader.page : r.topic === now; });
    }

    /* The questions about a topic, or the questions of an exercise. Without a topic list: those of the open page. */
    function questions(position) {
        return chapter.questions.filter(function (q) {
            return position < 0 ? q.explained === reader.page || q.page === reader.page
                                : q.topic === position || q.exercise === position;
        });
    }

    /* ---------- 1. chapters ---------- */

    function load() {
        LP.call('api/chapters', null, function (data) {
            chapters = data;
            show('banner', data.preview);
            words();
            route();
        }, function (message) { problem(message, load); });
    }

    function showChapters() {
        show_only('chapters');
        var list = $('chapter-list'), nepali = chapters.chapters.some(function (c) { return c.pages.np; });
        LP.clear(list);
        list.appendChild(LP.el('div', {'class': 'chapter-row'}, [
            LP.el('span', {text: LP.t('english_chapters')}),
            LP.el('span', {text: nepali ? LP.t('nepali_chapters') : ''}),
            LP.el('span', {text: LP.t('resources')})]));
        chapters.chapters.forEach(function (c) {
            function title(language, text) {
                var button = LP.el('button', {'class': 'entry', title: text, onclick: function () {
                    change_language(language);
                    go('#/' + c.id);
                }}, [LP.el('b', {text: LP.digits(c.number, language)}), LP.el('span', {'class': 'name', 'data-sizes': 2, text: text})]);
                button.disabled = !c.pages[language];
                return button;
            }
            var count = LP.el('button', {'class': 'entry open', onclick: function () { go('#/' + c.id + '/0/all'); },
                                         'aria-label': LP.t('resources') + ': ' + LP.digits(c.count)}, [
                LP.el('span', {'class': 'count', text: LP.digits(c.count)})]);
            count.disabled = !c.count;
            list.appendChild(LP.el('div', {'class': 'chapter-row'}, [title('en', c.title), title('np', c.title_np),
                                                                     count]));
        });
        show_continue();
        LP.fit($('chapters'));
    }

    /* The page this browser had open last, for the next lesson. */
    function show_continue() {
        var last = null, found = null;
        try { last = JSON.parse(LP.recall('place')); } catch (e) { /* no saved place */ }
        if (last) { found = chapters.chapters.filter(function (c) { return c.id === last.id; })[0]; }
        show('continue', !!found);
        if (found) {
            $('continue').textContent = LP.t('continue_at', {title: LP.titleOf(found), n: last.page});
            $('continue').onclick = function () { go('#/' + last.id + '/' + last.page); };
        }
    }

    /* ---------- 2. read ---------- */

    /* Loads a chapter and opens its book in the current language; in English when there is no Nepali book. */
    function open(id, then) {
        var language = LP.language(), request = id + ' ' + language;
        wanted = request;
        LP.call('api/chapters/' + encodeURIComponent(id) + '?lang=' + language, null, function (data) {
            if (wanted !== request) { return; }     /* a slow answer; another chapter was chosen meanwhile */
            if (reader) { reader.close(); reader = null; }
            chapter = data;
            chapter.language = language;
            show_only('read');
            show('pages-panel', false);
            last_here = null;
            reader = LP.openBook($('book'), id, data.book, data.numbers, data.ratio[data.book], turned);
            zoom(TEXT_WIDTH);
            then();
        }, function (message) { problem(message, route); });
    }

    function read() {
        show_only('read');
        turned();
        $('book').focus({preventScroll: true});
    }

    /* The current page changed: the page number, the buttons beside the book and the saved place follow it. */
    function turned() {
        var found = here().length, now = section(), topic = chapter.topics[now], where, small = $('resources').querySelector('.where');
        $('page-count').textContent = LP.t('page', {n: reader.page});
        $('previous').disabled = reader.place === 0;
        $('next').disabled = reader.place === reader.sheets.length - 1;
        show_tools();
        where = !found ? LP.t('in_chapter') : topic ? LP.titleOf(topic) : LP.t('on_this_page');
        now = topic ? now : found;      /* the button moves when it stands for something else */
        [$('resources'), $('float-resources')].forEach(function (button) {
            button.hidden = !chapter.resources.length;
            mark(button, 'main', found > 0);
            button.querySelector('.count').textContent = LP.digits(found || chapter.resources.length);
            button.title = LP.t('resources') + ', ' + where + ': ' + LP.digits(found || chapter.resources.length);
            button.setAttribute('aria-label', button.title);
            mark(button, 'changed', false);
            if (found && last_here !== null && now !== last_here) {
                void button.offsetWidth;    /* restarts the short animation */
                mark(button, 'changed', true);
            }
        });
        small.textContent = where;
        if (found && topic && small.scrollWidth > small.clientWidth) {
            small.textContent = LP.t('on_this_topic');      /* better than half a name; the title attribute has all of it */
        }
        last_here = now;
        /* The book may still glide when Resources, Chapters or Back is pressed: then the new address must stay. */
        if (screen === 'read' && window.location.hash === address) {
            address = at();
            window.history.replaceState(null, '', address);
            LP.remember('place', JSON.stringify({id: chapter.id, page: reader.page}));
        }
        mark_panel();
    }

    function open_resources() { if (chapter.resources.length) { go(at(here().length ? '/here' : '/all')); } }

    /* Sets the size of the book; with x and y, around that point of the box. */
    function zoom(value, x, y) {
        var large = value !== 'fit' && value > TEXT_WIDTH, share;
        mark(reader.box, 'fitted', !large);     /* nothing to see at the sides, so no scrollbar at the bottom */
        mark(reader.box, 'large', large);
        reader.centred = !large;                /* or words could stay hidden at one side, without a scrollbar */
        if (x === undefined) { reader.setZoom(value); } else { reader.zoomAt(value, x, y); }
        if (!large) { reader.middle(); }
        share = Math.round(reader.share() * 100);
        name_zoom();
        $('zoom-in').disabled = share >= ZOOMS[ZOOMS.length - 1] * 100;
    }

    /* The button names the other view; at any other size a press goes back to the normal one. */
    function name_zoom() { $('zoom-fit').textContent = LP.t(reader.zoom === TEXT_WIDTH ? 'page_fit' : 'page_width'); }

    /* A press on the page makes that part larger, and the next press goes back, for a class that can't read it. */
    function press(event) {
        var box = reader.box.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
        if (event.detail > 1 || x > reader.box.clientWidth || y > reader.box.clientHeight) { return; }
        zoom(reader.share() > TEXT_WIDTH + 0.01 ? TEXT_WIDTH : LARGER, x, y);
    }

    function zoom_step(dir) {
        var now = reader.share(), list = dir > 0 ? ZOOMS : ZOOMS.slice().reverse(), i;
        for (i = 0; i < list.length; i++) {
            if ((list[i] - now) * dir > 0.01) { zoom(list[i]); return; }
        }
    }

    /* The panel of small pages, with the number of resources on each, to plan a lesson at a glance. */
    function toggle_panel() {
        var panel = $('pages-panel'), open_page;
        show('pages-panel', panel.hidden);
        if (panel.hidden) { return; }
        LP.clear(panel);
        chapter.numbers.forEach(function (number) {
            var found = chapter.resources.filter(function (r) { return r.page === number; }).length;
            panel.appendChild(LP.el('button', {
                'data-page': number, onclick: function () { reader.show(number); },
                'aria-label': LP.t('page', {n: number}) + (found ? ', ' + LP.t('resources') + ': ' + LP.digits(found) : '')}, [
                LP.el('img', {alt: '', loading: 'lazy', src: reader.options.picture(number, 240), width: 240,
                              height: Math.round(240 * reader.options.ratio)}),
                LP.el('span', {'class': 'label', text: LP.digits(number)}),
                found ? LP.el('span', {'class': 'count', text: LP.digits(found)}) : null]));
        });
        mark_panel();
        open_page = panel.querySelector('.active');
        panel.scrollTop = open_page.offsetTop - panel.clientHeight / 3;
    }

    function mark_panel() {
        [].forEach.call($('pages-panel').children, function (button) {
            mark(button, 'active', button.getAttribute('data-page') === String(reader.page));
        });
    }

    /* ---------- 3. choose ---------- */

    /* The resources of the topic or the chapter. The chapter is in page order, the order in which a class meets them. */
    function in_tab() {
        if (tab === 'here') { return here(); }
        return chapter.resources.map(function (r, i) { return [r.page || Infinity, i, r]; })
            .sort(function (a, b) { return a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]; })
            .map(function (row) { return row[2]; });
    }

    function verb(r) { return LP.GROUPS[r.kind]; }

    /* The list on screen: all of them, or only those to watch, read or explore. */
    function listed() { return in_tab().filter(function (r) { return !kind || verb(r) === kind; }); }

    function choose(what) {
        if (what === 'here' && !here().length) { what = 'all'; }
        if (what !== tab || came_from !== 'watch') { first = 0; kind = ''; }     /* back from a resource: the same cards */
        tab = what;
        show_only('choose');
        cards();
    }

    function cards() {
        var list = listed(), found = here().length, box = $('cards'), now = section(), whole = chapter.resources.length;
        if (first >= list.length) { first = 0; }
        $('choose-title').textContent = tab === 'here' && now >= 0 ? LP.titleOf(chapter.topics[now])
                                                                   : LP.digits(chapter.number) + ' ' + LP.titleOf(chapter);
        $('tab-here').textContent = LP.t(now < 0 ? 'this_page' : 'this_topic') + ' ' + LP.digits(found);
        $('tab-all').textContent = LP.t('whole_chapter') + ' ' + LP.digits(whole);
        active('tab-here', tab === 'here');
        active('tab-all', tab === 'all');
        $('tab-here').disabled = !found;
        show('choose-row', in_tab().length > PER_SCREEN);       /* four cards need no filter and no second screen */
        kinds();
        counter('cards', first, PER_SCREEN, list.length);
        LP.clear(box);
        box.className = list.length === 1 ? 'few one' : list.length === 2 ? 'few' : '';
        list.slice(first, first + PER_SCREEN).forEach(function (r, i) { box.appendChild(card(r, i + 1)); });
        if (!list.length) { box.appendChild(LP.el('div', {'class': 'message', text: LP.t('none_yet')})); }
        else { box.firstChild.focus({preventScroll: true}); }
        fit_cards();
    }

    /* Titles get room for one line when that is enough for all cards on the screen, else for two. */
    function fit_cards() {
        var titles = [].slice.call($('cards').querySelectorAll('.title'));
        titles.forEach(function (title) { title.setAttribute('data-fit', 0); });
        mark($('cards'), 'short', true);
        mark($('cards'), 'short', titles.every(LP.fits));
        LP.fit($('choose'));
    }

    /* The buttons All, Watch, Read, Explore with their numbers; none when there is only one kind. */
    function kinds() {
        var all = in_tab(), box = $('kinds'), found = KINDS.filter(function (name) {
            return all.some(function (r) { return verb(r) === name; });
        });
        function button(name, count) {
            return LP.el('button', {'class': 'kind' + (name === kind ? ' active' : ''), 'aria-pressed': String(name === kind),
                                    onclick: function () { kind = name; first = 0; cards(); }}, [
                name ? LP.icon(LP.GROUP_ICONS[name]) : null,
                LP.el('span', {text: LP.t(name || 'all') + ' ' + LP.digits(count)})]);
        }
        LP.clear(box);
        if (found.length < 2) { return; }
        box.appendChild(button('', all.length));
        found.forEach(function (name) {
            box.appendChild(button(name, all.filter(function (r) { return verb(r) === name; }).length));
        });
    }

    /* "1 / 3" with its two arrows, for a list that needs more than one screen. */
    function counter(name, start, step, total) {
        show(name + '-turn', total > step);
        $(name + '-count').textContent = LP.digits(start / step + 1) + ' / ' + LP.digits(Math.ceil(total / step));
        $(name + '-previous').disabled = start === 0;
        $(name + '-next').disabled = start + step >= total;
    }

    /* A card says where a resource belongs only in the list of the whole chapter: in a topic it is the same for all. */
    function card(r, number) {
        var picture = LP.thumb(r), small = [r.kind === 'video' ? '' : LP.t(r.kind), r.reviewed ? '' : LP.t('not_reviewed')];
        picture.appendChild(LP.el('b', {text: LP.digits(number)}));
        return LP.el('button', {'class': 'card ' + verb(r), onclick: function () { go(at('/see/' + r.id)); }}, [
            LP.el('span', {'class': 'top'}, [picture, LP.el('span', {'class': 'facts'}, [
                LP.el('span', {'class': 'what'}, [LP.el('span', {'class': 'badge'}, [LP.icon(LP.GROUP_ICONS[verb(r)])]),
                                                  LP.el('span', {text: LP.t(verb(r))})]),
                tab === 'here' ? null : LP.el('span', {'class': 'page', text: r.page ? LP.t('page', {n: r.page})
                                                                                     : LP.t('whole_chapter')})
            ].concat(small.map(function (text) { return text ? LP.el('span', {'class': 'small', text: text}) : null; })))]),
            LP.el('span', {'class': 'title', 'data-sizes': 3, text: LP.titleOf(r)})]);
    }

    function turn_cards(dir) {
        var next = first + dir * PER_SCREEN;
        if (next >= 0 && next < listed().length) { first = next; cards(); }
    }

    /* Arrow keys: another button of the list, for a remote control or a keyboard without a mouse. */
    function step(selector, by) {
        var list = [].slice.call(document.querySelectorAll(selector)), next = list.indexOf(document.activeElement) + by;
        if (list[next]) { list[next].focus(); }
    }

    /* ---------- 4. watch ---------- */

    function stop() {
        if (video) { video.pause(); video = null; }
        if (pdf) { pdf.close(); pdf = null; }
        LP.clear($('player'));
        wake();
    }

    /* A message over the video. buttons: [words, action] each; the first one is the next step of the lesson. */
    function over(text, buttons) {
        var old = $('player').querySelector('.over'), list = buttons.map(function (button, i) {
            return LP.el('button', {'class': 'text-button' + (i ? '' : ' main'), text: button[0], onclick: button[1]});
        });
        if (old) { old.parentNode.removeChild(old); }
        $('player').appendChild(LP.el('div', {'class': 'over', role: 'status'}, [
            LP.el('div', {'class': 'message'}, [LP.el('div', {text: text})].concat(list))]));
        list[0].focus();
    }

    function to_page() { return [LP.t('back_to_page', {n: reader.page}), function () { go(at()); }]; }

    function watch(id) {
        var r = chapter.resources.filter(function (one) { return one.id === id; })[0], player = $('player'), box;
        if (!r) { go(at()); return; }       /* a link to something that is not approved (any more) */
        show_only('watch');
        stop();
        $('watch-title').textContent = LP.titleOf(r);
        $('watch-title').title = LP.titleOf(r);
        $('watch-tab').href = r.url;
        show('watch-source', !!LP.LOGOS[r.source]);
        if (LP.LOGOS[r.source]) { $('watch-source').src = 'static/images/' + LP.LOGOS[r.source]; }
        show('watch-tab', r.kind !== 'video');
        LP.fit($('watch'));
        if (r.kind === 'video') { player.appendChild(watch_video(r)); play(); }
        else if (r.pages) {
            box = player.appendChild(LP.el('div', {'class': 'book', tabindex: '0'}));
            pdf = LP.openPdf(box, r);
            box.focus({preventScroll: true});
        }
        else if (r.kind === 'pdf' && r.local) { over(LP.t('cannot_open'), [to_page()]); }       /* the file is damaged */
        else { player.appendChild(LP.frame(r)); }
    }

    function watch_video(r) {
        video = LP.el('video', {controls: '', playsinline: '', preload: 'metadata', src: r.url});
        Object.keys(r.captions).forEach(function (lang) {
            var track = LP.el('track', {kind: 'subtitles', srclang: lang === 'np' ? 'ne' : 'en', src: r.captions[lang],
                                        label: lang === 'np' ? 'नेपाली' : 'English'});
            if (lang === LP.language() || !r.captions[LP.language()]) { track.setAttribute('default', ''); }
            video.appendChild(track);
        });
        ['play', 'pause', 'ended'].forEach(function (name) { video.addEventListener(name, wake); });
        video.addEventListener('error', function () { over(LP.t('cannot_open'), [to_page()]); });
        video.addEventListener('ended', function () {
            /* A resource of another topic, chosen from the whole chapter, leads to a question about its own topic. */
            var question = questions(r.topic === null ? section() : r.topic)[0];
            over(LP.t('ended'), (question ? [[LP.t('check_question'), function () { go(at('/check/' + question.id)); }]] : [])
                .concat([to_page(), [LP.t('again'), again]]));
        });
        return video;
    }

    function again() {
        $('player').removeChild($('player').querySelector('.over'));
        video.currentTime = 0;
        play();
    }

    /* Browsers may refuse to start a video nobody clicked; then the play button is there to press. */
    function play() {
        var started = video.play();
        if (started && started['catch']) { started['catch'](function () { /* the controls stay */ }); }
    }

    /*
     * While a video plays, a bright bar is the brightest thing on the wall, so the bars go away and the video grows.
     * Any key, touch or movement of the mouse brings them back.
     */
    function wake() {
        window.clearTimeout(quiet);
        mark(document.body, 'cinema', false);
        if (video && !video.paused && !video.ended) {
            quiet = window.setTimeout(function () { mark(document.body, 'cinema', !!video && !video.paused); }, QUIET_MS);
        }
    }

    /* Browsers also report a movement when the page changes under a mouse that lies still. */
    function moved(event) {
        var spot = event.screenX + ',' + event.screenY;
        if (spot !== mouse) { mouse = spot; wake(); }
    }

    /* ---------- find ---------- */

    function find() {
        first_topic = Math.floor(section() / TOPICS) * TOPICS;
        show_only('find');
        topics();
    }

    /* The topics in the order of the book, down the first column and then the second. */
    function topics() {
        var some = chapter.topics.slice(first_topic, first_topic + TOPICS), now = section(), box = $('topics'), current;
        var rows = Math.max(4, Math.ceil(some.length / 2));     /* a short list keeps lines of a normal height */
        $('find-title').textContent = LP.t('find_in', {title: LP.titleOf(chapter)});
        counter('topics', first_topic, TOPICS, chapter.topics.length);
        LP.clear(box);
        box.style.gridTemplateRows = 'repeat(' + rows + ', minmax(0, 11vh))';
        some.forEach(function (topic, i) { box.appendChild(topic_row(topic, first_topic + i, first_topic + i === now)); });
        LP.clear($('words'));
        show('words', chapter.words.length > 0);
        $('words').appendChild(LP.el('span', {text: LP.t('key_words') + ':'}));
        chapter.words.forEach(function (word) {
            $('words').appendChild(LP.el('button', {'class': 'word', text: LP.titleOf(word), title: LP.t('page', {n: word.page}),
                                                    onclick: function () { go('#/' + chapter.id + '/' + word.page); }}));
        });
        current = box.querySelector('.active') || box.firstChild;
        current.focus({preventScroll: true});
        LP.fit($('find'));
    }

    /* A topic shows how many resources it has, and an exercise how many questions the class can answer here. */
    function topic_row(topic, position, current) {
        var count = topic.exercise ? questions(position).length
                                   : chapter.resources.filter(function (r) { return r.topic === position; }).length;
        return LP.el('button', {'class': 'entry topic' + (topic.exercise ? ' exercise' : '') + (current ? ' active' : ''),
                                onclick: function () { go('#/' + chapter.id + '/' + topic.page); }}, [
            LP.el('b', {text: LP.digits(topic.page)}),
            LP.el('span', {'class': 'name', 'data-sizes': 2, text: LP.titleOf(topic)}),
            count ? LP.el('span', {'class': 'behind'}, [topic.exercise ? LP.icon('hand') : null,
                                                        LP.el('span', {'class': 'count', text: LP.digits(count)})]) : null]);
    }

    function turn_topics(dir) {
        var next = first_topic + dir * TOPICS;
        if (next >= 0 && next < chapter.topics.length) { first_topic = next; topics(); }
    }

    /* ---------- 5. check ---------- */

    function open_check() {
        var list = questions(section());
        if (list.length) { go(at('/check/' + list[0].id)); }
    }

    /* One question of the book: the class puts up hands, then the teacher shows the answer. Nothing is stored. */
    function check(id) {
        var one = chapter.questions.filter(function (q) { return q.id === id; })[0], list;
        if (!one) { go(at()); return; }     /* not approved (any more), or this edition of the book lacks it */
        list = questions(section());
        if (list.indexOf(one) < 0) { list = one.topic === null ? [one] : questions(one.topic); }
        asked = {list: list, place: list.indexOf(one), shown: false};
        show_only('check');
        question();
    }

    function question() {
        var one = asked.list[asked.place], box = $('question-text'), letters = LP.LETTERS[LP.language()], letter;
        LP.clear(box);
        box.appendChild(LP.el('div', {text: LP.sentence(one.text)}));
        if (one.picture) {
            box.appendChild(LP.el('small', {}, [LP.icon('book'), LP.el('span', {text: LP.t('look_at_picture', {n: one.page})})]));
        }
        LP.clear($('answers'));
        one.options.forEach(function (text, i) {
            var right = asked.shown && i + 1 === one.answer;
            $('answers').appendChild(LP.el('li', {'class': right ? 'right' : asked.shown ? 'wrong' : ''}, [
                LP.el('b', {}, [right ? LP.icon('tick') : null, document.createTextNode(letters[i])]),
                LP.el('span', {text: LP.sentence(text)})]));
        });
        letter = letters[one.answer - 1];
        $('check-title').textContent = LP.t('question_of', {n: asked.place + 1, total: asked.list.length});
        $('check-place').textContent = LP.t('in_your_book', {n: one.page});
        show('check-unchecked', !one.reviewed);
        $('check-say').textContent = !asked.shown ? LP.t('hands_up')
            : one.explained ? LP.t('answer_page', {letter: letter, n: one.explained}) : LP.t('answer', {letter: letter});
        show('check-page', asked.shown && one.explained > 0);
        $('check-page').querySelector('span').textContent = LP.t('page', {n: one.explained});
        $('check-main').textContent = !asked.shown ? LP.t('show_answer')
            : asked.list[asked.place + 1] ? LP.t('next_question') : LP.t('back_to_page', {n: reader.page});
        $('check-main').focus({preventScroll: true});
        LP.fit($('check'));
    }

    /* The yellow button: the answer, then the next question, then the book. */
    function check_next() {
        if (!asked.shown) { asked.shown = true; question(); }
        else if (asked.list[asked.place + 1]) { go(at('/check/' + asked.list[asked.place + 1].id)); }
        else { go(at()); }
    }

    function check_previous() { if (asked.place) { go(at('/check/' + asked.list[asked.place - 1].id)); } }

    /* ---------- the toolbar on the right ---------- */

    /* One step back: every other screen -> book -> chapters. */
    function back() {
        if (!$('help').hidden) { show('help', false); }
        else if (screen === 'read' && !$('pages-panel').hidden) { show('pages-panel', false); }
        else if (screen === 'read') { go('#/'); }
        else if (screen !== 'chapters' && reader) { go(at()); }
    }

    function words() {
        LP.translate(document);
        if (chapters) { $('chapters-title').textContent = LP.t('grade', {n: chapters.grade}) + ' ' + LP.t('science'); }
        if (reader) { name_zoom(); }
    }

    function change_language(value) {
        if (value === LP.language()) { return; }
        LP.setLanguage(value);
        words();
    }

    function change_theme(name) {
        LP.setTheme(name);
        active('calm', LP.theme() === 'calm');
        active('classic', LP.theme() === 'classic');
        refit();        /* the other look has another font */
    }

    /* The window or the font changed: every text gets its size again. */
    function refit() {
        if (screen === 'choose') { fit_cards(); }
        LP.fit(document);
    }

    function full(yes) {
        var root = document.documentElement;
        if (yes && root.requestFullscreen) { root.requestFullscreen(); }
        else if (!yes && document.fullscreenElement) { document.exitFullscreen(); }
    }

    function full_changed() {
        mark(document.body, 'full', !!document.fullscreenElement);
        if (reader) { reader.layout(); }
    }

    /* ---------- keys: keyboard, presenter clicker, interactive board ---------- */

    function keys(event) {
        var key = event.key, used = true, target;
        if (event.ctrlKey || event.altKey || event.metaKey) { return; }
        if (!$('help').hidden && key !== 'Escape') { return; }
        if (key === 'Escape' || key === 'Backspace' || key === 'BrowserBack') { back(); }
        else if (/^[rfc]$/i.test(key) && screen !== 'chapters' && reader) {
            key = key.toLowerCase();
            if (key === 'r') { open_resources(); }
            else if (key === 'f' && chapter.topics.length) { go(at('/find')); }
            else if (key === 'c') { open_check(); }
        } else if (screen === 'read') {
            if (key === 'PageDown') { reader.move(1); }
            else if (key === 'PageUp') { reader.move(-1); }
            else if (key === 'ArrowRight') { reader.turn(1); }
            else if (key === 'ArrowLeft') { reader.turn(-1); }
            else if (key === '+' || key === '=') { zoom_step(1); }
            else if (key === '-') { zoom_step(-1); }
            else { used = false; }
        } else if (screen === 'chapters' && (key === 'PageDown' || key === 'PageUp')) {
            $('chapter-list').scrollTop += (key === 'PageDown' ? 0.8 : -0.8) * $('chapter-list').clientHeight;
        } else if (screen === 'choose') {
            if (/^[1-4]$/.test(key)) {
                target = $('cards').querySelectorAll('.card')[key - 1];
                if (target) { target.click(); }
            }
            else if (key === 'PageDown') { turn_cards(1); }
            else if (key === 'PageUp') { turn_cards(-1); }
            else if (key === 'ArrowRight') { step('.card', 1); }
            else if (key === 'ArrowLeft') { step('.card', -1); }
            else if (key === 'ArrowDown') { step('.card', 2); }
            else if (key === 'ArrowUp') { step('.card', -2); }
            else { used = false; }
        } else if (screen === 'find') {
            if (key === 'PageDown') { turn_topics(1); }
            else if (key === 'PageUp') { turn_topics(-1); }
            else if (key === 'ArrowDown') { step('.topic, .word', 1); }
            else if (key === 'ArrowUp') { step('.topic, .word', -1); }
            else if (key === 'ArrowRight') { step('.topic', Math.ceil($('topics').children.length / 2)); }
            else if (key === 'ArrowLeft') { step('.topic', -Math.ceil($('topics').children.length / 2)); }
            else { used = false; }
        } else if (screen === 'check') {
            if (key === 'PageDown') { check_next(); }
            else if (key === 'PageUp') { check_previous(); }
            else { used = false; }
        } else if (screen === 'watch' && video) {
            if ((key === ' ' && event.target !== video && event.target.tagName !== 'BUTTON') || key === 'PageDown') {
                if (video.paused) { play(); } else { video.pause(); }
            }
            else if (key === 'ArrowRight' && event.target !== video) { video.currentTime += SKIP_SECONDS; }
            else if (key === 'ArrowLeft' && event.target !== video) { video.currentTime -= SKIP_SECONDS; }
            else { used = false; }
        } else if (screen === 'watch' && pdf) {
            if (key === 'PageDown') { pdf.move(1); } else if (key === 'PageUp') { pdf.move(-1); } else { used = false; }
        } else { used = false; }
        if (used) { event.preventDefault(); }
    }

    /* ---------- start ---------- */

    on('show-pages', toggle_panel);
    on('previous', function () { reader.turn(-1); });
    on('next', function () { reader.turn(1); });
    on('zoom-in', function () { zoom_step(1); });
    on('zoom-fit', function () { zoom(reader.zoom === TEXT_WIDTH ? 'fit' : TEXT_WIDTH); });
    on('book', press);
    on('resources', open_resources);
    on('float-resources', open_resources);
    ['choose-back', 'watch-back', 'find-back', 'check-back'].forEach(function (id) { on(id, function () { go(at()); }); });
    on('tab-here', function () { go(at('/here')); });
    on('tab-all', function () { go(at('/all')); });
    on('cards-previous', function () { turn_cards(-1); });
    on('cards-next', function () { turn_cards(1); });
    on('watch-all', function () { go(at('/' + tab)); });
    on('topics-previous', function () { turn_topics(-1); });
    on('topics-next', function () { turn_topics(1); });
    on('check-main', check_next);
    on('check-page', function () { go('#/' + chapter.id + '/' + asked.list[asked.place].explained); });
    on('home', function () { go('#/'); });
    on('find-open', function () { go(at('/find')); });
    on('check-open', open_check);
    on('back', back);
    on('help-open', function () { show('help', true); $('help-close').focus(); });
    on('help-close', function () { show('help', false); });
    on('calm', function () { change_theme('calm'); });
    on('classic', function () { change_theme('classic'); });
    on('full-screen', function () { full(!document.fullscreenElement); });
    on('float-exit', function () { full(false); });
    on('language', function () { change_language(LP.language() === 'np' ? 'en' : 'np'); route(); });
    document.addEventListener('fullscreenchange', full_changed);
    document.addEventListener('keydown', keys);
    document.addEventListener('keydown', wake);
    document.addEventListener('mousedown', wake);
    document.addEventListener('touchstart', wake);
    document.addEventListener('mousemove', moved);
    window.addEventListener('hashchange', route);
    window.addEventListener('resize', refit);
    LP.setLanguage(LP.recall('language'));
    change_theme(LP.theme());
    words();
    load();
}());
