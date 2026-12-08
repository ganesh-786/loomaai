# Search page

For developers and testers running or changing the Search page (`appai/pages/02_Search.py`).

Last verified: 2026-12-03: unit and integration tests and the measurements below, run on branch
`feat/p5-15-search-demo-ux` (based on `b0b433ae`) before its first commit (see [testing.md](testing.md))

Ask a question in your own words and open the videos and PDF pages that answer it. It uses
[retrieval.md](retrieval.md) to find them and [content-resolver.md](content-resolver.md) to link to them. The page is
also the English semantic search demo for Skip, so by default it shows no engineering controls.

```
 Search Looma
 ┌─ search column (3/4) ──────────────────────────────────┐   ┌─ right column (1/4) ───┐
 │ Searching 21 textbook chapters and PDFs and 13 videos. │   │ ▸ Settings for testers │
 │ [ What do you want to learn?                         ] │   │   (collapsed; opened:  │
 │ [What is heredity?] [Why do children…] [Mendel's…] […] │   │    model, minimum      │
 │ Show (•) All ( ) Textbooks and PDFs ( ) Videos         │   │    score + Reset, max  │
 │ 2 results, best first · model e5-small                 │   │    results, show       │
 │ ┌────────────────────────────────────────────────────┐ │   │    scores, stacked)    │
 │ │ 1. 📄 Electricity and Magnetism           [ Open ] │ │   └────────────────────────┘
 │ │ Grade 10 · Science › Physics › … · 10S11 · p. 314  │ │
 │ │ > the passage that matched, at most 240 chars…     │ │
 │ └────────────────────────────────────────────────────┘ │
 └────────────────────────────────────────────────────────┘
 Page width at most 80rem. On a phone the columns stack: the settings come after the results.
```

| Part | What it does |
|---|---|
| Coverage line | how many items each kind holds for the model in use, counted in Qdrant (re-read every 5 minutes). If counting fails, it says "Can't count what is indexed right now." and search still works |
| Examples | four questions from `eval/golden/heredity-10S04-en-v1.csv` (T01, S01, K08, N01), in that order, not picked by result. The last is off-topic on purpose |
| Show | All, or one kind; only the chosen kinds are searched |
| Results | **one list for videos and PDFs, ranked by score**, at most **Max results** (default 10). Scores of one model can be compared across kinds, because both kinds are searched with it |
| Card | rank, icon (📄 PDF, 🎬 video), title; grade (**Grade not set** when Looma has none, as for 9 of the 13 eval videos), subject, chapter and page (PDF) or source (video); the start of the passage that matched; **Open** (the PDF at that page, new tab) or **▶ Play** (a player in a popup) |
| No result | "No confident match for this question." with the coverage line and "Try other words.", never an empty page |
| No grade filter | removed on 2026-12-03 (the user's decision): the index holds Grade 10 only (19 chapters Grade 10, 2 PhET guides Grades 9-11 and 9-10, 9 of 13 videos ungraded), so the filter could only drop ungraded videos. Add it back when the index covers more grades |
| Settings for testers | collapsed panel in the narrow right column: model, **Minimum score** (with **Reset**), **Max results**, **Show scores**, one under the other. The result line always names the model |

The page opens with the sidebar collapsed and on **e5-small** (`SEARCH_PROFILE` overrides it). e5-small is the
working default, not a decision: [comparisons/embedding-models.md](comparisons/embedding-models.md) has no pick yet.

The **Minimum score** box sets the cutoff: results scoring below it are hidden. Each model starts at
its own measured value (`min_score` in `appai/common/embedding_profiles.py`: mpnet 0.40, e5-small 0.84,
embeddinggemma-2 0.69) and keeps its own value when you switch models. **Reset** puts it back. A changed value lasts for your browser session
only; to change the default, edit `min_score` in the profile.

## What the demo shows today (measured)

Measured on 2026-12-03 with the page's default settings (e5-small `614241f6`, cutoff 0.84, Max results 10, one
ranked list) on the evaluation Qdrant (corpus v1: 21 Grade 10 Science PDFs and 13 heredity videos), with a
read-only script that calls the same functions as the page. The expected chapter comes from the golden file's
`expect_ch` (chapter level, **not reviewed labels**), so these are checks, not quality scores.

| Questions (n) | Empty | Expected chapter at rank 1 | Expected chapter shown |
|---|---|---|---|
| keyword (10) | 0 | 7 | 10 |
| textbook (10) | 0 | 7 | 10 |
| student (10) | 0 | **2** | 10 |
| off-topic (8) | **4** | n/a | n/a |

- **"what is magnet"** shows 2 results: *Electricity and Magnetism* (10S11) and *Metal and Not-metals* (10S17). The
  index has no video about magnets (all 13 videos are about heredity), so none is shown. Before this change, the
  e5-base candidate with its box at 0.80 showed the video *Chromosom-es Chroma-tids, tin* for this question.
- **Student questions**: in 8 of 10 the Heredity chapter is not first (rank 3-10) and the first result is a heredity
  video. The videos are on topic; this is what one ranked list does, and Skip may prefer the chapter first (open
  question).
- **Off-topic**: 4 of 8 get "No confident match". The other 4 show 1-4 Grade 10 chapters (for example, "How do I
  calculate the area of a triangle?" shows *Motion and Force*). e5-small's cutoff is a weak filter
  ([comparisons/embedding-models.md](comparisons/embedding-models.md)).
- **Grade**: a grade filter was built and measured, then removed. On this index it changed nothing useful: grade 10
  kept the same results as "any"; it could only drop the ungraded videos or, at another grade, the Grade 10 chapters.
- **Speed**: p50 80 ms, p95 134 ms per search of both kinds (n=49, dev VM under WSL2: not Box numbers; 10 of the 49
  searches had the since-removed grade filter on).

### Data issues the page shows as they are
Curated fields are not changed by this repo (`data-safety` rule). Seen on the cards, for Looma's content team:

| Item | Field | As stored |
|---|---|---|
| *Metal and Not-metals* (10S17) | subject `key3` | `Meterials` |
| *Chemicals used in Daily Life* (10S19) | subject `key1`-`key4` | all empty, so the card shows no subject |
| a Khan video on DNA (Science › Biology › Cells › DNA) | title | `Chromosom-es Chroma-tids, tin` |
| *Classification of  Living Beings* (10S02) | title | two spaces |
| PDF cards | page | the PDF's own page ("PDF page 314") where the printed page is unknown |

## Candidate models

A *candidate* is a model under test: it has a profile in `embedding_profiles.py` but no measured cutoff yet
(`min_score` is `None`). Today these are e5-base, minilm-l12, bge-m3 and, since 2026-12-07, the int8 models
harrier-270m, embeddinggemma-2 and qwen3-0.6b, which have video collections only
([comparisons/embedding-models.md](comparisons/embedding-models.md)). They are hidden unless
`SEARCH_SHOW_CANDIDATES=1`, so a normal deploy offers only measured models. When shown:

- The picker labels them **(candidate)**.
- Their **Minimum score** box starts at **0.00**, so every result is shown, and a yellow note says no cutoff is
  measured. Scores of different models can't be compared, so 0.40 on one model is not 0.40 on another.
- A model is offered only when all its pinned files are in `SEARCH_MODELS_DIR/<name>` and Qdrant has its collection
  for at least one kind (`ready_profiles()` in `appai/common/retrieval.py`).
- Every model has videos in the evaluation Qdrant. The candidates' video collections were made on 2026-12-03 from a
  rebuilt copy of Ashok's video input (below).
- minilm-l12 searches 100-token chunks (its training length); the others search 200-token chunks.

### Candidate videos: rebuilt input
The original captions (Ashok's `*.clean.txt` and `dataset.jsonl`) are not on this machine; only his e5-small and
mpnet video collections are. His chunks were made by this repo's video chunker (`video-v2`), so the input was
rebuilt from his 235 e5-small chunks by joining each chunk to the next at their exact text overlap (a newline where
there was none, 22 of 222 joins). Folder: `data/ingest/2026-12-03_video-rebuilt-from-ashok-snapshot/` (not in Git),
with the two scripts and `rebuild-report.json`; `dataset.jsonl` sha256 `61d1c547…`.

Gate R1, fixed before the run: re-chunking the rebuilt input with `appai.cli.chunk` reproduces every stored payload
exactly (chunk id, text hash, all metadata). Result: **235/235 e5-small and 216/216 mpnet** match. mpnet's tokenizer
splits differently, so it is an independent check. The rebuilt text is therefore proven equal *for this chunker*,
not byte-equal to the original captions. Then each candidate was chunked with its PDF settings, embedded and indexed
into `looma-qdrant-eval` only:

| Collection | Points | Chunks (target/overlap) | Embedding time* |
|---|---|---|---|
| `chunks-video-e5-base-d1287505` | 234 | 200/50 | 34.6 s |
| `chunks-video-minilm-l12-e8f8c211` | 478 | 100/25 | 10.9 s |
| `chunks-video-bge-m3-5617a9f6` | 230 | 200/50 | 126.3 s |

\* 4 threads, dev VM: not Box numbers. As in Ashok's index, the videos have no timestamps and most have no grade.

### Memory: one model at a time

Only **one model** is in memory (`ModelSlot` in the page). Picking another releases the old one first, returns the
freed memory to the system (`malloc_trim`, glibc only), then loads the new one, so every switch reloads: 3-11 s on
the dev VM. Users who pick different models at the same time wait for each other's load.

Measured on 2026-12-03 with the real page, the evaluation Qdrant and a 3 GB container cap (dev VM under WSL2, x86_64:
**not Box numbers**). Command: `tests/integration/test_search_page_eval.py` (see [testing.md](testing.md)).

| Model | Load + first search | Process memory after the search | Videos / PDFs shown (its starting cutoff) |
|---|---|---|---|
| e5-small | 4.1 s | 1,211 MiB | 1 / 1 (0.84) |
| e5-base | 7.0 s | 1,786 MiB | 10 / 10 (0.00) |
| minilm-l12 | 4.6 s | 1,228 MiB | 10 / 10 (0.00) |
| bge-m3 | 7.5 s | 1,880 MiB | 10 / 10 (0.00) |
| mpnet | 10.8 s | 1,299 MiB | 8 / 1 (0.40) |
| e5-small again, after mpnet | 4.0 s | 1,640 MiB | 1 / 1 (0.84) |

Question: "What is heredity?", after the candidate videos were indexed. Every model's first card was the video
"Introduction to Heredity" (the Videos column was drawn first, before the single ranked list). The candidates show
10 of each because their box starts at 0.00; the measured models show only what passes their cutoff. Re-run on
2026-12-03 with the single ranked list (Max results 100, e5-small and mpnet only): e5-small 4.3 s, 1,214 MiB,
1 video / 1 PDF; mpnet 10.5 s, 1,338 MiB, 8 videos / 1 PDF; both put the Heredity chapter first.

**Known limit: mpnet, then a large candidate, can run out of memory.** The gate fixed before the run (all five
models in one process, PROFILES order, under 3 GB) **failed**: the process was OOM-killed loading e5-base after mpnet.
Measured causes:
- Importing torch and sentence-transformers for mpnet costs about 730 MiB that stays for the life of the process
  (174 → 903 MiB). mpnet's own weights are freed.
- An ONNX model peaks at about 1.8-2.3 times its file size while loading (e5-base: 1.1 GB file, about 2.0 GB more at
  the peak), then settles lower.
- So after mpnet, loading e5-base needs about 3.3 GB. bge-m3 and the smaller models fit.

Safe behavior: run the app with a memory cap (`mem_limit: 3g` in a local `docker-compose.override.yml`), so an OOM
kills and restarts only the app container, never `looma-web` or WSL. The browser then shows a lost connection for a
few seconds. **Workaround:** after using mpnet, restart the app (`docker restart looma-streamlit`) before trying
e5-base. The full fix is one model per worker process (follow-up, not built).

### Compare the models by hand

All five models are indexed on the same corpus (Grade 10 Science PDFs, corpus v1, and the 13 heredity videos) only in
a separate evaluation Qdrant, `looma-qdrant-eval` (storage `data/qdrant-eval`). Keep it separate: restoring these
collections into your main `looma-qdrant` would replace collections of the same name (the e5-small and mpnet pilot
PDFs and videos). Set up on a new machine, from the Looma-AI folder, with Looma-II running:

1. **Model files**, one folder per model in `~/models` (the folder mounted at `/models`). e5-small and mpnet as
   before. The three candidates come from Hugging Face at their pinned revisions (3.8 GB; paths and sizes checked
   against the Hub on 2026-12-03):
   ```bash
   get() { mkdir -p ~/models/$1 && curl -fL -o ~/models/$1/$4 "https://huggingface.co/$2/resolve/$3/$5"; }
   E5B=d128750597153bb5987e10b1c3493a34e5a4502a; MINI=e8f8c211226b894fcb81acc59f3b34ba3efd5f42
   BGE=5617a9f61b028005a4858fdac845db406aefb181
   get e5-base intfloat/multilingual-e5-base $E5B model.fp32.onnx onnx/model.onnx
   get e5-base intfloat/multilingual-e5-base $E5B tokenizer.json tokenizer.json
   get minilm-l12 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 $MINI model.fp32.onnx onnx/model.onnx
   get minilm-l12 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 $MINI tokenizer.json tokenizer.json
   for f in model.onnx_data Constant_7_attr__value tokenizer.json; do get bge-m3 BAAI/bge-m3 $BGE $f onnx/$f; done
   get bge-m3 BAAI/bge-m3 $BGE model.fp32.onnx onnx/model.onnx
   ```
   Check every file against its pinned sha256 (the page checks them again when it loads a model):
   ```bash
   docker run --rm --network none -v ~/models:/models:ro -v "$PWD":/work:ro -w /work \
     --entrypoint /app/.venv/bin/python loomaai:latest -c "from appai.common.embedding_profiles import \
   PROFILES, verify_model; [print(n, verify_model(PROFILES[n], '/models/' + n) or 'ok') for n in PROFILES]"
   ```
2. **Evaluation Qdrant**, same image as the main one, reachable from this machine only:
   ```bash
   mkdir -p data/qdrant-eval
   docker run -d --name looma-qdrant-eval --network loomanet -p 127.0.0.1:46334:6333 \
     -e QDRANT__TELEMETRY_DISABLED=true -v "$PWD/data/qdrant-eval":/qdrant/storage qdrant/qdrant:v1.12.6-unprivileged
   ```
   Later sessions only need `docker start looma-qdrant-eval`.
3. **Collections**: restore the 10 snapshots of the package `2026-12-03_ganesh_qdrant-eval_5-models` into it,
   following its `RESTORE.md` (port 46334, point counts to check).
4. In your local `docker-compose.override.yml` (not committed), under `looma-streamlit`: add
   `QDRANT_URL=http://looma-qdrant-eval:6333` and `SEARCH_SHOW_CANDIDATES=1` to `environment`, and cap the memory
   with `mem_limit: 3g` and `memswap_limit: 3g` (see "Memory" above).
5. Re-create the app container from a shell that has your keys, so the container keeps them:
   `docker compose up -d looma-streamlit looma-ai-gateway`.
6. Open <http://localhost:47000/loomaai>, choose **Search**, and ask the same question with each model.

To go back to the main Qdrant, remove those lines and re-create the container.

A field the chunk doesn't have is left out. PDFs show "Not in the search index yet" until PDF chunks are stored.

## Run it

On your machine, from the Looma-AI folder:

```bash
SEARCH_MODELS_DIR=<models folder> PYTHONPATH=appai env/bin/streamlit run appai/pages/02_Search.py --server.port 4701
```

Open <http://localhost:4701>.

In the app (Docker), with one folder per model in `~/models`:

```bash
docker compose up -d looma-streamlit
```

Open <http://localhost:47000/loomaai> and choose **Search**.

| Setting | Default | Meaning |
|---|---|---|
| `SEARCH_PROFILE` | `e5-small` (Docker too) | model selected first, by profile name; its chunks must be stored. The ONNX models (all but `mpnet`) need `onnxruntime` in the image. An existing container keeps the value it was created with: re-create it to change |
| `SEARCH_MODELS_DIR` | none (Docker: `/models`) | folder with one folder per model, named as in `embedding_profiles.py` |
| `SEARCH_SHOW_CANDIDATES` | off (Docker: `0`) | `1`, `true`, `yes` or `on`: also offer the candidate models; any other value is off |
| `SEARCH_MODELS` | `~/models` | Docker only: folder mounted at `/models` |
| `CONTENT_BASE_URL` | `https://looma.website/content` | where the content folder is served |
| `QDRANT_URL` | `http://localhost:46333` | vector database |

## Known limits

- One ranked list mixes videos and PDFs: for student-style questions, videos often come before the chapter (above).
- No thumbnails, and videos start at the beginning (the video chunks have no timestamps).
- mpnet is English only. With e5-small, 4 of 8 off-topic questions still get results (above).
- No grade or subject filter: the index is Grade 10 and almost all Science. Add them when it covers more.
- The admin sidebar (Activities, Chapters, …) is still there, collapsed; the name "main" comes from the app's entry
  script, not this page. The production search for students is Looma-II's search page; whether semantic search
  joins it is an open question for Skip.
- Streamlit 1.41's test harness (AppTest) can't drive single-choice `st.pills` or `st.segmented_control`, so the
  examples are buttons and the type control is a radio.
- Candidate models have no cutoff, so they show results for off-topic questions too. Use them to compare by hand,
  not to judge whether a question has an answer.
- PDF cards were tested with made-up results and, on 2026-12-03, with real results from the evaluation Qdrant (titles
  and counts checked by the integration test; links not opened).
