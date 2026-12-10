# Public Search demo: publish, deploy, check and undo

For developers who put the Search page online so anyone can try it, or who update or remove it. After reading you can
copy the index to Qdrant Cloud, deploy the web app on Streamlit Community Cloud, check it and take it down again.

Last verified: 2026-12-07 at `11cb3f30` + the changes of branch `feat/p5-17-public-search-demo` (all checks in
[experiments/2026-12-07-public-demo-hosting.md](experiments/2026-12-07-public-demo-hosting.md))

Scope today: the e5-small model, PDFs and videos (21 textbook chapters and PDFs, 13 videos). The other models have no
cloud model and are not offered.

## How it works
```
 Visitor's browser
     │ 1. asks "What is heredity?"
     ▼
 Streamlit Community Cloud ── appai/web/streamlit_app.py → appai/pages/02_Search.py (SEARCH_INFERENCE=cloud)
     │ 2. sends the question as text ("query: What is heredity?"), with a read-only key
     ▼
 Qdrant Cloud (free cluster) ── chunks-pdf-e5-small-614241f6 (1,104 points)
     │                           chunks-video-e5-small-614241f6 (235 points)
     │ 3. Cloud Inference embeds the question with intfloat/multilingual-e5-small
     │ 4. cosine search, best chunk per item; returns titles, passages, file paths
     ▼
 Search page draws the cards
     │ 5. a click opens the file
     ▼
 looma.website/content (Looma's server) plays the video or opens the PDF at its page
```
The passages keep the vectors built locally by `appai/cli/embed_chunks.py`; only the question is embedded in the cloud.
The web app therefore installs no model and no torch or onnxruntime. Check Q1 shows the cloud ranks exactly as the
local model does.

## Where everything lives
| What | Where | Notes |
|---|---|---|
| Code of the web app | this repository: `appai/web/streamlit_app.py`, `appai/web/requirements.txt`, `appai/pages/02_Search.py` | Streamlit Cloud deploys it from a GitHub branch |
| Index (vectors, passages, file paths) | Qdrant Cloud free cluster, the 2 collections above | copied from the local evaluation Qdrant by `appai/cli/publish_index.py` |
| Embedding of the questions | Qdrant Cloud Inference, model `intfloat/multilingual-e5-small` | listed as free on 2026-12-07; the free models are hosted in the US |
| Videos and PDFs | `https://looma.website/content/...` | not copied; the demo links to them |
| Keys and the cluster address | `~/.config/looma/secrets.env` (mode 600) as `QDRANT_CLOUD_URL`, `QDRANT_CLOUD_MANAGE_KEY`, `QDRANT_CLOUD_READ_KEY`; the web app's Streamlit secrets hold only the read-only key | never in the repository, `.env`, logs or chat |

## Before you start
- The local evaluation Qdrant runs and holds the e5-small collections (`docker start looma-qdrant-eval`; see
  [qdrant.md](qdrant.md)).
- A Qdrant Cloud free cluster, and two database API keys for it: one that can write (for publishing only) and one
  read-only (for the web app). Put them and the cluster URL in `~/.config/looma/secrets.env`:
  ```bash
  QDRANT_CLOUD_URL=https://<cluster id>.<region>.cloud.qdrant.io
  QDRANT_CLOUD_MANAGE_KEY=<key that can write>
  QDRANT_CLOUD_READ_KEY=<read-only key>
  ```
  The URL needs no `:6333`: qdrant-client adds the port.
- The `loomaai:latest` image (it runs the commands below).
- Commands that use the keys run in a subshell, so the keys leave no trace in your shell. They are passed to Docker
  with `-e NAME` (no value), so they never appear on a command line.

## 1. Check the source (dry run)
Reads the local Qdrant only. Checks every point: vector size 384, finite, unit length, and the fields search needs.
```bash
docker run --rm --network loomanet -v "$PWD":/src:ro -w /src --entrypoint /app/.venv/bin/python loomaai:latest \
  -m appai.cli.publish_index --source-url http://looma-qdrant-eval:6333
```
Expected: one block per collection, then `dry run: nothing written; ready to copy.` and exit code 0. A `PROBLEM` line
means the source is not copied; fix the index first.

## 2. Copy the index to Qdrant Cloud
Writes to Qdrant Cloud. Ask before running. It needs qdrant-client 1.20.0 (the image has 1.12.1), which it installs
into the throwaway container (a download from PyPI).
```bash
( set -a && . ~/.config/looma/secrets.env && set +a && \
  docker run --rm --network loomanet -v "$PWD":/src:ro -w /src -e QDRANT_CLOUD_URL -e QDRANT_CLOUD_MANAGE_KEY \
    --entrypoint sh loomaai:latest -c 'uv pip install --python /app/.venv/bin/python -q "qdrant-client==1.20.0" && \
    /app/.venv/bin/python -m appai.cli.publish_index --source-url http://looma-qdrant-eval:6333 --write \
      --run-id publish-<YYYY-MM-DD>-e5-small-<n>' )
```
What it does: creates each collection with the source's size, distance and HNSW settings; creates the payload indexes
Qdrant Cloud's strict mode needs (`item_id`, `chunk_no`, `lang`, `ch_id`, `publish_run_id`); copies every point with
its id, vector and payload plus `publish_run_id`; reads every point back and compares. It never writes into a
collection that already has points: undo the old run first (step 6). Expected last line:
`done: every point read back the same. To remove this copy: --undo <run id>`.

A warning that client 1.20.0 is incompatible with server 1.12.6 refers to the local source. Reading it works, and the
read-back check would fail if it didn't.

Run on 2026-12-07: run id `publish-2026-12-07-e5-small-1`, 1,104 + 235 points, read back the same.

## 3. Check the cloud index
Searches Qdrant Cloud with the read-only key and the local e5-small files (for Q1). About 100 searches, about 2 minutes.
`tests/` is kept local for now (see [testing.md](testing.md)).
```bash
( set -a && . ~/.config/looma/secrets.env && set +a && \
  docker run --rm -v "$PWD":/src:ro -v "$HOME/models":/models:ro -w /src -e HF_HUB_OFFLINE=1 -e INTEGRATION=1 \
    -e SEARCH_MODELS_DIR=/models -e QDRANT_CLOUD_URL -e QDRANT_CLOUD_READ_KEY --entrypoint sh loomaai:latest -c \
    'uv pip install --python /app/.venv/bin/python -q "qdrant-client==1.20.0" && \
     /app/.venv/bin/python -m unittest -v tests.integration.test_cloud_search' )
```
| Check | Gate (fixed before the run) | 2026-12-07 |
|---|---|---|
| Q0 grouped search with a cloud-embedded question | "What is heredity?": first PDF from chapter 10S04 | pass |
| Q1 cloud and local question vectors | 38 golden questions × 2 kinds: same top 10 in the same order, scores within 0.002 | pass: 0 differ, largest gap < 0.0000005 |
| Q3 search time | p95 ≤ 2.0 s over 20 searches | pass: p50 0.647 s, p95 0.753 s from the dev machine (not Box numbers) |
| Q4 the web app's key can't write | a write is refused (401 or 403) | pass |

Q2 (memory) and Q5 (links) are in the experiment record.

## 4. Deploy the web app on Streamlit Community Cloud
Button names below follow Streamlit's docs; the screens were not checked by us and may differ.
1. Push the branch to GitHub (Streamlit deploys from GitHub).
2. On share.streamlit.io, choose **Create app**, then deploy from the repository: repository `ganesh-786/loomaai`,
   branch `feat/p5-17-public-search-demo` (or `main` after merge), main file path `appai/web/streamlit_app.py`.
3. Under **Advanced settings**, pick Python 3.12 and paste the secrets (TOML):
   ```toml
   QDRANT_URL = "https://<cluster id>.<region>.cloud.qdrant.io"
   QDRANT_API_KEY = "<read-only key>"
   ```
   Never the manage key. `CONTENT_BASE_URL` is optional (default `https://looma.website/content`).
4. Deploy. Streamlit installs `appai/web/requirements.txt`, the file next to the main file
   ([app dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)).

If a secret is missing, the page says `The search demo is not set up: QDRANT_URL and QDRANT_API_KEY missing from the
app's secrets` and makes no request.

## 5. Check it live
1. Open the app URL. The coverage line reads `Searching 21 textbook chapters and PDFs and 13 videos.`
2. Ask `What is heredity?`. Expected: 2 cards, the first `📄 Heredity`.
3. Ask `Why do children look like their parents?`. Expected: 10 cards, the first `🎬 Introduction to Heredity`.
4. Ask `How do planets cook rice?`. Expected: no cards and `No confident match for this question.`
5. Open a video card: it plays, and you can seek. Open a PDF card: it opens at its page.

Expected results are those of the clean-install run on 2026-12-07 (experiment record, Q2).

## 6. Update or remove the index
Removes data from Qdrant Cloud. Ask before running.
```bash
( set -a && . ~/.config/looma/secrets.env && set +a && \
  docker run --rm -v "$PWD":/src:ro -w /src -e QDRANT_CLOUD_URL -e QDRANT_CLOUD_MANAGE_KEY \
    --entrypoint sh loomaai:latest -c 'uv pip install --python /app/.venv/bin/python -q "qdrant-client==1.20.0" && \
    /app/.venv/bin/python -m appai.cli.publish_index --undo publish-2026-12-07-e5-small-1' )
```
It deletes a collection when all its points are of that run, otherwise only that run's points. To update the index,
undo the old run, then repeat steps 1 to 3. The app shows "No search model is ready" while the collections are gone.
To take the app down, delete it in Streamlit Community Cloud.

## Settings
| Setting | Where | Default | Meaning |
|---|---|---|---|
| `QDRANT_URL` | Streamlit secrets or environment | none (required) | the cluster's URL |
| `QDRANT_API_KEY` | Streamlit secrets or environment | none (required) | a read-only key |
| `CONTENT_BASE_URL` | Streamlit secrets or environment | `https://looma.website/content` | where the files are served |
| `SEARCH_INFERENCE` | set by `streamlit_app.py` | `cloud` there; `local` in the main app | `cloud`: Qdrant embeds the question; no model folder needed |
| `QDRANT_CLOUD_URL`, `QDRANT_CLOUD_MANAGE_KEY`, `QDRANT_CLOUD_READ_KEY` | `~/.config/looma/secrets.env` | none | used by `publish_index` and the checks only |

In cloud mode the question box takes at most 500 characters. The longest 500-character question measured was 505
tokens (emoji), under e5-small's 512.

## Known limits
- **Sleep and suspension.** The app sleeps after 12 hours without visitors; the first visit wakes it, which takes a
  short while ([manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)). The free
  Qdrant cluster is suspended after one week without use and must be reactivated in the Qdrant Cloud console; Qdrant's
  pages disagree on when a suspended cluster is deleted (3 or 4 weeks)
  ([create a cluster](https://qdrant.tech/documentation/cloud/create-cluster/),
  [pricing and payments](https://qdrant.tech/documentation/cloud-pricing-payments/)). Then the page shows "the search
  index can't be reached right now".
- **Questions leave Nepal.** Each question is sent to Qdrant Cloud, whose free inference models run in the US
  ([Cloud Inference](https://qdrant.tech/documentation/inference/cloud-inference/)). Don't ask testers to type personal
  data.
- **Memory limits of Streamlit Community Cloud** are published as 690 MB to 2.7 GB (as of February 2024, may change)
  ([manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)). The page peaked at
  176 MiB in our 1 GB test.
- **Search quality is the local e5-small's.** Its cutoff 0.84 is provisional and its off-topic scores overlap its
  on-topic ones ([search-ui.md](search-ui.md)); the demo shows that as it is.
- **This is a demo, not the Looma Box design.** The Box stays offline with a local model (Skip's directive); nothing here
  runs on a Box.
- **Not reproducible by a teammate yet:** the checks in step 3 live in `tests/`, which is kept local.
- Errors on the public page don't show the cluster address; the app's log (Streamlit Cloud, **Manage app**) has the
  details.

## Troubleshooting
| You see | Cause | Do |
|---|---|---|
| `The search demo is not set up: ...` | a secret is missing or empty | add it in the app's settings, then reboot the app |
| `Search is not working: the search index can't be reached right now` | cluster suspended, wrong URL, or wrong key | reactivate the cluster; check the URL and the key in the app's log |
| `No search model is ready: the index holds no e5-small collection yet` | the collections are gone (an undo, or a new cluster) | repeat steps 1 to 3 |
| `publish_index` says `already has points in the target, from run(s) ...` | an earlier copy is there | undo that run (step 6) or keep it |
| `publish_index` exit code 2, `missing: QDRANT_CLOUD_MANAGE_KEY` | the secrets file wasn't loaded | run inside `( set -a && . ~/.config/looma/secrets.env && set +a && ... )` |
