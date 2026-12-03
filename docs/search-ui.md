# Search page

For developers and testers running or changing the Search page (`appai/pages/02_Search.py`).

Last verified: 2026-12-03: unit and integration tests run on `013b41a6` plus the changes of this branch and the one below it (see [testing.md](testing.md))

Ask a question and open the videos and PDF pages that answer it. It uses [retrieval.md](retrieval.md) to find them and
[content-resolver.md](content-resolver.md) to link to them.

| Card | Place | Shows | Opens |
|---|---|---|---|
| Video | left, grey panel | title, subject, chapter, source | a player in a popup |
| PDF | right, lighter grey panel | title, subject, chapter, page | the PDF at that page, in a new tab |

Each heading shows how many cards are in its column, and the line above them shows the total. A column shows the results above the minimum score,
at most **Max results** (default 10, set in the box next to it; the same for all models).
On a wide screen the page fits the window and each column scrolls by itself; on a phone the page scrolls.

Under the model picker, the **Minimum score** box sets the cutoff: results scoring below it are hidden. Each model starts at
its own measured value (`min_score` in `appai/common/embedding_profiles.py`: mpnet 0.40, e5-small 0.84) and keeps
its own value when you switch models. **Reset** puts it back. A changed value lasts for your browser session
only; to change the default, edit `min_score` in the profile.

## Candidate models

A *candidate* is a model under test: it has a profile in `embedding_profiles.py` but no measured cutoff yet
(`min_score` is `None`). Today these are e5-base, minilm-l12 and bge-m3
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

Question: "What is heredity?", after the candidate videos were indexed. Every model's first card is the video
"Introduction to Heredity" (the Videos column is drawn first). The candidates show 10 of each because their box
starts at 0.00; the measured models show only what passes their cutoff.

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
| `SEARCH_PROFILE` | `mpnet` | model selected first, by profile name; its chunks must be stored. The ONNX models (all but `mpnet`) need `onnxruntime` in the image |
| `SEARCH_MODELS_DIR` | none (Docker: `/models`) | folder with one folder per model, named as in `embedding_profiles.py` |
| `SEARCH_SHOW_CANDIDATES` | off (Docker: `0`) | `1`, `true`, `yes` or `on`: also offer the candidate models; any other value is off |
| `SEARCH_MODELS` | `~/models` | Docker only: folder mounted at `/models` |
| `CONTENT_BASE_URL` | `https://looma.website/content` | where the content folder is served |
| `QDRANT_URL` | `http://localhost:46333` | vector database |

## Known limits

- Videos and PDFs are separate columns; their results are not ranked together.
- No thumbnails, and videos start at the beginning.
- mpnet is English only. With e5-small, some off-topic questions still get results.
- Candidate models have no cutoff, so they show results for off-topic questions too. Use them to compare by hand,
  not to judge whether a question has an answer.
- PDF cards were tested with made-up results and, on 2026-12-03, with real results from the evaluation Qdrant (titles
  and counts checked by the integration test; links not opened).
