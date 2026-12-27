/*
 * Review page: a person checks what the computer suggested, one thing at a time, next to the textbook page.
 *
 * Three jobs, each with its own tab and address:
 *     /review#resources    does it help to teach this chapter, on which page, and is it right for the grade?
 *     /review#topics       does every line of a chapter's topic list say what the book says, in both editions?
 *     /review#questions    which option is right, and which page explains it, in both editions?
 * A class sees a thing only after a person approved it here (server.py).
 *
 * What the model thought (its scores, its rank, its answers) is not shown, so that it can't lead the reviewer. Where the
 * two chose different options, the page says so after the answer is stored and asks for a second look.
 * ES5 only (see common.js).
 */
(function () {
    'use strict';

    var NAMES = {resources: 'Resources', topics: 'Topics', questions: 'Questions'};
    var EDITIONS = {en: 'English', np: 'Nepali'};
    var KINDS = {topic: 'Topic', exercise: 'Exercise', word: 'Key word'};
    var data = null;            /* answer of /api/review */
    var job = 'resources';
    var order = [];             /* positions in data[job] that pass the filter */
    var at = 0;                 /* position in order */
    var answer = {};            /* what is chosen for the thing on the screen */
    var reader = null, opened = '';     /* the open book, and which one it is: chapter and edition */
    var edition = 'en';
    var pdf = null;             /* the open PDF resource */
    var name = LP.recall('reviewer');
    var saving = false;
    var looked = '';            /* the stored answer that got a second look, as it was sent */

    function $(id) { return document.getElementById(id); }
    function on(id, action) { $(id).addEventListener('click', action); }
    function item() { return data[job][order[at]]; }
    function chapter() { return data.chapters.filter(function (c) { return c.id === item().ch_id; })[0]; }
    function own(one, field, lang) { return one[lang === 'np' ? field + '_np' : field]; }       /* what each edition has */

    function screen(which) {
        ['work', 'notice', 'sign-in'].forEach(function (id) { $(id).hidden = id !== which; });
    }

    function notice(text, label, action) {
        LP.clear($('notice'));
        $('notice').appendChild(LP.el('div', {text: text}));
        $('notice').appendChild(LP.el('button', {'class': 'text-button main', text: label, onclick: action}));
        screen('notice');
    }

    function say(text) {
        $('message').textContent = text;
        $('message').hidden = !text;
    }

    /* ---------- which things, and which one ---------- */

    function load() {
        if (!name) {
            $('name').value = LP.recall('reviewer') || '';
            screen('sign-in');
            $('name').focus();
            return;
        }
        $('who').textContent = 'Reviewer: ' + name;
        LP.call('api/review?reviewer=' + encodeURIComponent(name), null, function (found) {
            var select = $('chapter'), before = select.value;
            data = found;
            LP.clear(select);
            select.appendChild(LP.el('option', {value: '', text: 'All'}));
            data.chapters.forEach(function (c) {
                select.appendChild(LP.el('option', {value: c.id, text: c.number + ' ' + c.title}));
            });
            select.value = before;
            $('grade-legend').textContent = '3. Is it right for Grade ' + data.grade + '?';
            choose_job();
        }, function (message) { notice(message, 'Try again', load); });
    }

    /* The job that the address names. A book without a topic list has only resources. */
    function choose_job() {
        var wanted = window.location.hash.slice(1);
        if (!data) { return; }
        job = NAMES.hasOwnProperty(wanted) && data[wanted].length ? wanted : 'resources';
        filter();
    }

    /* Lists the things to go through and opens the first one. */
    function filter() {
        var id = $('chapter').value, open = $('only-open').checked;
        order = [];
        data[job].forEach(function (one, i) {
            if ((!id || one.ch_id === id) && (!open || !one.mine)) { order.push(i); }
        });
        at = 0;
        show();
    }

    /* The tabs with how much this reviewer has done; the tooltip has everyone's work. */
    function tabs() {
        Object.keys(NAMES).forEach(function (one) {
            var done = data[one].filter(function (thing) { return thing.mine; }).length, all = data.progress[one];
            $(one).textContent = NAMES[one] + ' ' + done + '/' + data[one].length;
            $(one).title = 'You: ' + done + ' of ' + data[one].length + '. Everyone: ' + all.reviewed + ' reviewed, ' +
                all.approved + ' approved, ' + all.conflict + ' where reviewers disagree.';
            $(one).hidden = !data[one].length;
            $(one).classList[one === job ? 'add' : 'remove']('active');
            $(one).setAttribute('aria-pressed', one === job);
            $('on-' + one).hidden = one !== job;
        });
    }

    function show() {
        var one, c;
        tabs();
        close_preview();
        say('');
        looked = '';
        $('where').textContent = '';
        if (at >= order.length) { finished(); return; }
        screen('work');
        one = item();
        c = chapter();
        if (!c.pages.np) { edition = 'en'; }
        $('where').textContent = (at + 1) + ' of ' + order.length + ': ' + c.number + ' ' + c.title;
        $('where').title = $('where').textContent;
        $('note').value = one.mine ? one.mine.note : '';
        $('editions').hidden = job === 'resources';
        $('page-suggested').hidden = job === 'topics';
        $('refuse').hidden = !JOBS[job].refuse;
        $('refuse').textContent = JOBS[job].refuse || '';
        $('save-key').hidden = !JOBS[job].enter;
        $('save-words').textContent = JOBS[job].save;
        $('back').disabled = at === 0;
        $('on-' + job).scrollTop = 0;
        JOBS[job].show(one);
        document.activeElement.blur();      /* so that the keys answer and don't press the last button again */
    }

    /* The end of the list. What was skipped is still open, and the page says so. */
    function finished() {
        var id = $('chapter').value, left = data[job].filter(function (one) {
            return !one.mine && (!id || one.ch_id === id);
        }).length;
        if (left) { notice('This is the end of the list. ' + left + ' still open.', 'Go through them', function () {
            $('only-open').checked = true;
            filter();
        }); }
        else { notice('Nothing left to review here. Thank you!', 'Show everything', function () {
            $('only-open').checked = false;
            $('chapter').value = '';
            filter();
        }); }
    }

    function heading(text, small) {
        LP.clear($('title'));
        $('title').appendChild(document.createTextNode(text + ' '));
        $('title').appendChild(LP.el('small', {text: small}));
    }

    function step(dir) {
        if (at + dir >= 0) { at += dir; show(); }
    }

    /* ---------- the book on the left ---------- */

    /* Opens a page of the chapter in an edition, in English when the Nepali book is not here. */
    function turn_to(lang, number) {
        var c = chapter();
        edition = lang === 'np' && c.pages.np ? 'np' : 'en';
        if (opened !== c.id + ' ' + edition) {
            if (reader) { reader.close(); }
            opened = c.id + ' ' + edition;
            reader = LP.openBook($('book'), c.id, edition, c.numbers[edition], c.ratio[edition], paint);
        }
        reader.show(number);
        paint();
    }

    /* The page of this edition that the computer suggests for the thing on the screen, or 0. */
    function suggested() {
        return job === 'resources' ? item().page : job === 'questions' ? own(item(), 'explained', edition) : 0;
    }

    /* Shows what is chosen and where the book is open. */
    function paint() {
        var all = $('form').querySelectorAll('[data-group]'), i, chosen;
        if (!reader || at >= order.length) { return; }
        for (i = 0; i < all.length; i++) {
            chosen = String(answer[all[i].getAttribute('data-group')]) === all[i].getAttribute('data-value');
            all[i].classList[chosen ? 'add' : 'remove']('active');
            all[i].setAttribute('aria-pressed', chosen);
        }
        $('page-now').textContent = 'Page ' + reader.page + (reader.page === suggested() ? ', suggested' : '');
        $('page-suggested').disabled = !suggested() || reader.page === suggested();
        $('book-en').classList[edition === 'en' ? 'add' : 'remove']('active');
        $('book-np').classList[edition === 'np' ? 'add' : 'remove']('active');
        $('book-np').disabled = !chapter().pages.np;
        JOBS[job].paint();
    }

    /* ---------- answers ---------- */

    function choose(group, value) {
        answer[group] = value;
        say('');
        if (looked) { $('save-words').textContent = JOBS[job].save; }
        paint();
    }

    /* Stores the answer and goes on. It stays for a second look when the computer chose something else, or when it noted
       a fault of the book. */
    function send(refused) {
        var one = item(), body = JOBS[job].body(one, refused), sent, again;
        if (saving) { return; }
        if (typeof body === 'string') { say(body); return; }        /* something is missing */
        body.reviewer = name;
        body.note = $('note').value;
        sent = JSON.stringify(body);
        if (sent === looked) { step(1); return; }                   /* the second look changed nothing */
        saving = true;
        $('save').disabled = $('refuse').disabled = true;
        LP.call(JOBS[job].url, body, function (saved) {
            Object.keys(saved.progress).forEach(function (part) { data.progress[part] = saved.progress[part]; });
            one.mine = body;            /* the same names as the server uses for a stored answer */
            again = refused || looked ? '' : doubt(saved);
            done();
            if (again) {
                looked = sent;
                tabs();
                say(again);
                $('save-words').textContent = 'Next';
            } else { step(1); }
        }, function (message) {             /* the answer stays on the screen, so nothing is lost */
            done();
            say('Not saved: ' + message);
        });
        function done() {
            saving = false;
            $('save').disabled = $('refuse').disabled = false;
            paint();
        }
    }

    function doubt(saved) {
        var text = Object.keys(EDITIONS).filter(function (lang) { return saved.computer && saved.computer[lang]; })
            .map(function (lang) {
                return 'The computer chose ' + LP.LETTERS[lang][saved.computer[lang] - 1] + ' in the ' + EDITIONS[lang] + ' question.';
            });
        if (saved.note) { text.push('The computer noted: ' + saved.note); }
        return text.length ? 'Saved. ' + text.join(' ') + ' Look again: change your answer, or press Next.' : '';
    }

    /* ---------- the three jobs ----------
     * show(one)            fills the right side, sets `answer` and opens the book
     * paint()              what follows the open page or the choices
     * body(one, refused)   the answer to send, or a text that says what is missing
     * keys                 key -> [what is asked, answer]
     * refuse, save         the words on the two buttons
     * enter                the Enter key saves. Not for a topic list: one key must not approve thirty lines */
    var JOBS = {
        resources: {
            url: 'api/decisions', save: 'Save and next', enter: true,
            keys: {'1': ['verdict', 'fits'], '2': ['verdict', 'partly'], '3': ['verdict', 'no'], p: ['place', 'page'],
                   w: ['place', 'chapter'], y: ['grade', 'yes'], n: ['grade', 'no'], u: ['grade', 'unsure']},
            show: function (one) {
                var mine = one.mine;
                answer = mine ? {verdict: mine.verdict, place: mine.page ? 'page' : 'chapter', grade: mine.grade_ok}
                              : {verdict: null, place: 'page', grade: null};
                heading(one.title, LP.t(one.kind) + (one.source ? ', ' + one.source : '') + '. Looma\'s grade: ' +
                    (!one.grade_lo ? 'not set' : one.grade_lo === one.grade_hi ? one.grade_lo : one.grade_lo + ' to ' + one.grade_hi));
                preview(one);
                turn_to('en', mine && mine.page || one.page);
            },
            paint: function () {
                $('place-page').textContent = 'Page ' + reader.page + ', open on the left';
                /* A resource that doesn't fit needs no page and no grade. */
                $('place').disabled = $('grade').disabled = answer.verdict === 'no';
            },
            body: function (one) {
                var no = answer.verdict === 'no';
                if (!answer.verdict) { return 'Answer question 1 first.'; }
                if (!no && !answer.grade) { return 'Answer question 3 first.'; }
                return {ch_id: one.ch_id, item_id: one.id, verdict: answer.verdict, grade_ok: no ? 'unsure' : answer.grade,
                        page: no ? one.page : answer.place === 'chapter' ? 0 : reader.page};
            }
        },

        topics: {
            url: 'api/topic-lists', save: 'All of it is right', refuse: 'Something is wrong', keys: {},
            show: function (one) {
                var box = $('lines');
                answer = {wrong: one.mine ? one.mine.wrong.slice() : []};
                heading(chapter().title, one.rows.length + ' lines' + (!one.mine ? '' : one.mine.verdict === 'right'
                    ? '. You answered: all of it is right' : '. You answered: something is wrong'));
                LP.clear(box);
                one.rows.forEach(function (row, i) { box.appendChild(line(row, i + 1)); });
                turn_to(edition, own(one.rows[0], 'page', edition));
            },
            paint: function () {
                var list = $('lines').querySelectorAll('button'), i;
                for (i = 0; i < list.length; i++) {
                    list[i].classList[list[i].getAttribute('data-page') === edition + reader.page ? 'add' : 'remove']('active');
                }
                $('save').disabled = answer.wrong.length > 0;
            },
            body: function (one, refused) {
                if (refused && !answer.wrong.length && !$('note').value.trim()) {
                    return 'Mark the lines that are wrong, or write in the note what is missing.';
                }
                return {ch_id: one.ch_id, verdict: refused ? 'wrong' : 'right', wrong: answer.wrong};
            }
        },

        questions: {
            url: 'api/questions', save: 'Save and next', refuse: 'Do not use this question', enter: true,
            keys: {'1': ['en', 1], '2': ['en', 2], '3': ['en', 3], '4': ['en', 4],
                   '5': ['np', 1], '6': ['np', 2], '7': ['np', 3], '8': ['np', 4]},
            show: function (one) {
                var mine = one.mine, used = mine && mine.verdict === 'use', from = used ? mine : one, field = used ? 'page' : 'explained';
                answer = {en: used ? mine.answer : null, np: used ? mine.answer_np : null,
                          page_en: own(from, field, 'en'), page_np: own(from, field, 'np')};
                heading('Question ' + one.number, (one.picture ? 'It needs the picture or table on its page. ' : '') +
                    (mine && !used ? 'You answered: do not use it' : ''));
                LP.clear($('both'));
                Object.keys(EDITIONS).forEach(function (lang) { $('both').appendChild(column(one, lang)); });
                turn_to(edition, answer['page_' + edition] || own(one, 'page', edition));
            },
            paint: function () {
                Object.keys(EDITIONS).forEach(function (lang) {
                    var number = answer['page_' + lang], box = $('both').querySelector('.' + lang + ' .explained'), list;
                    if (!box) { return; }           /* this edition lacks the question */
                    list = box.querySelectorAll('button');
                    list[0].textContent = number ? 'Page ' + number : 'No page';
                    list[0].disabled = !number;
                    list[1].textContent = 'Use page ' + reader.page;
                    list[1].hidden = lang !== edition || reader.page === number;
                    list[2].hidden = !number;
                });
            },
            body: function (one, refused) {
                var missing = Object.keys(EDITIONS).filter(function (lang) { return one[lang] && answer[lang] === null; });
                if (refused) { return {question_id: one.id, verdict: 'skip', answer: 0, answer_np: 0, page: 0, page_np: 0}; }
                if (missing.length) {
                    return 'Choose the right option in the ' + EDITIONS[missing[0]] + ' question, or "None is right".';
                }
                return {question_id: one.id, verdict: 'use', answer: answer.en || 0, answer_np: answer.np || 0,
                        page: answer.page_en, page_np: answer.page_np};
            }
        }
    };

    /* ---------- job 1: the resource itself ---------- */

    function close_preview() {
        var video = $('preview').querySelector('video');
        if (video) { video.pause(); }
        if (pdf) { pdf.close(); pdf = null; }
        LP.clear($('preview'));
    }

    function preview(one) {
        var box = $('preview'), video;
        function failed() {
            LP.clear(box);
            box.appendChild(LP.el('div', {'class': 'message', text: 'This can\'t be opened here. Skip it, or judge it later.'}));
        }
        if (one.kind === 'video') {
            video = box.appendChild(LP.el('video', {controls: '', preload: 'metadata', src: one.url}));
            video.addEventListener('error', failed);
        } else if (one.pages) {
            pdf = LP.openPdf(box.appendChild(LP.el('div', {'class': 'book', tabindex: '0'})), one);
        } else if (one.kind === 'pdf' && one.local) { failed(); }       /* the file is damaged */
        else { box.appendChild(LP.frame(one)); }
    }

    /* ---------- job 2: one line of a topic list ---------- */

    function line(row, number) {
        var box = LP.el('input', {type: 'checkbox', 'aria-label': 'Line ' + number + ' is wrong'});
        function place(lang) {
            var button = LP.el('button', {type: 'button', 'class': 'choice', 'data-page': lang + own(row, 'page', lang),
                                          onclick: function () { turn_to(lang, own(row, 'page', lang)); }}, [
                LP.el('b', {text: own(row, 'page', lang)}), LP.el('span', {text: own(row, 'title', lang)})]);
            button.disabled = !chapter().pages[lang];
            return LP.el('td', {}, [button]);
        }
        box.checked = answer.wrong.indexOf(number) >= 0;
        box.addEventListener('change', function () {
            answer.wrong = answer.wrong.filter(function (one) { return one !== number; }).concat(box.checked ? [number] : []);
            say('');
            paint();
        });
        return LP.el('tr', {'class': row.kind}, [LP.el('td', {}, [LP.el('label', {}, [box])]),
                                                 LP.el('td', {text: KINDS[row.kind]}), place('en'), place('np')]);
    }

    /* ---------- job 3: a question in one edition ---------- */

    function column(one, lang) {
        var words = one[lang], box = LP.el('div', {'class': lang, lang: lang === 'np' ? 'ne' : 'en'});
        function button(text, action, children) {
            return LP.el('button', {type: 'button', 'class': 'choice', text: text, onclick: action}, children);
        }
        function option(value, text) {
            var node = button('', null, [value ? LP.el('kbd', {text: value + (lang === 'np' ? 4 : 0)}) : null,
                                         value ? LP.el('b', {text: LP.LETTERS[lang][value - 1]}) : null, LP.el('span', {text: text})]);
            node.setAttribute('data-group', lang);
            node.setAttribute('data-value', value);
            return node;
        }
        box.appendChild(LP.el('h2', {lang: 'en'}, [document.createTextNode(EDITIONS[lang] + ' '), !words ? null :
            button('Page ' + own(one, 'page', lang), function () { turn_to(lang, own(one, 'page', lang)); })]));
        if (!words) {
            box.appendChild(LP.el('p', {lang: 'en', text: 'This edition does not have the question with four options.'}));
            return box;
        }
        box.appendChild(LP.el('p', {'class': 'asked', text: LP.sentence(words.text)}));
        words.options.forEach(function (text, i) { box.appendChild(option(i + 1, LP.sentence(text))); });
        box.appendChild(LP.el('div', {lang: 'en'}, [option(0, 'None is right')]));
        box.appendChild(LP.el('div', {'class': 'explained', lang: 'en'}, [
            LP.el('span', {text: 'Explained on'}),
            button('', function () { turn_to(lang, answer['page_' + lang]); }),
            button('', function () { choose('page_' + lang, reader.page); }),
            button('No page explains it', function () { choose('page_' + lang, 0); })]));
        return box;
    }

    /* ---------- events ---------- */

    Object.keys(NAMES).forEach(function (one) { on(one, function () { window.location.hash = one; }); });
    window.addEventListener('hashchange', choose_job);
    $('chapter').addEventListener('change', filter);
    $('only-open').addEventListener('change', filter);
    on('who', function () { close_preview(); name = null; load(); });
    $('sign-in').addEventListener('submit', function (event) {
        event.preventDefault();
        name = $('name').value;
        LP.remember('reviewer', name);
        load();
    });

    on('page-up', function () { reader.turn(-1); });
    on('page-down', function () { reader.turn(1); });
    on('page-suggested', function () { reader.show(suggested()); });
    ['en', 'np'].forEach(function (lang) {
        on('book-' + lang, function () { turn_to(lang, job === 'questions' && answer['page_' + lang] || reader.page); });
    });

    on('form', function (event) {
        var button = event.target, value;
        while (button !== this && !button.getAttribute('data-group')) { button = button.parentNode; }
        if (button === this) { return; }
        value = button.getAttribute('data-value');
        choose(button.getAttribute('data-group'), job === 'questions' ? Number(value) : value);
        if (event.detail) { button.blur(); }        /* after a click with the mouse, Enter saves */
    });
    $('form').addEventListener('submit', function (event) { event.preventDefault(); });      /* Enter in the note: see keys */
    on('save', function () { send(false); });
    on('refuse', function () { send(true); });
    on('skip', function () { step(1); });
    on('back', function () { step(-1); });

    document.addEventListener('keydown', function (event) {
        var key = event.key.toLowerCase(), tag = event.target.tagName, keys = data && JOBS[job].keys;
        if ($('work').hidden || event.ctrlKey || event.altKey || event.metaKey) { return; }
        if (key === 'enter' && JOBS[job].enter && (tag === 'BODY' || tag === 'DIV' || event.target === $('note'))) {
            send(false);
            event.preventDefault();
            return;
        }
        if (tag === 'INPUT' || tag === 'SELECT' || tag === 'VIDEO') { return; }
        if (keys.hasOwnProperty(key)) {
            if (!$(keys[key][0]) || !$(keys[key][0]).disabled) { choose(keys[key][0], keys[key][1]); }
        }
        else if (key === 's') { step(1); }
        else if (key === 'arrowdown') { reader.turn(1); }
        else if (key === 'arrowup') { reader.turn(-1); }
        else { return; }
        event.preventDefault();
    });

    load();
}());
