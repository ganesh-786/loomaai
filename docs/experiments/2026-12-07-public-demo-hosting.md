# Experiment: can the Search page run publicly for free, with Qdrant Cloud embedding the questions, and still rank as the local search does?

For developers and reviewers of the public Search demo. Covers e5-small, PDFs and videos only.

Last verified: 2026-12-07 at `11cb3f30` + the changes of branch `feat/p5-17-public-search-demo` (record written after the runs;
the gates in section 4 were fixed in the plan the user approved before any cloud run)

| | |
|---|---|
| Date | 2026-12-07 |
| Status | done |
| Owner | Ganesh |
| Informs | no decision record; the hosting choice is the user's (2026-12-07). How-to: [deploy-public-demo.md](../deploy-public-demo.md) |
| Code | `feat/p5-17-public-search-demo`, based on `11cb3f30` |

- **What:** the Search page in cloud mode on Streamlit Community Cloud (code), with its index in a Qdrant Cloud free
  cluster that embeds questions with Cloud Inference `intfloat/multilingual-e5-small`.
- **How:** copy the local e5-small collections to the cloud, then compare cloud and local ranking on the 38 English
  golden questions, measure memory in a clean install under 1 GB, time the searches and check the links.
- **Why:** every gate passed. Deciding numbers: Q1 0 of 76 rankings differ (largest score gap < 0.0000005); Q2 peak
  176 MiB (gate 700).

## 1. Question and hypothesis
Can anyone try the Search page (ask, play the videos, open the PDFs) without a Looma device and at no cost? The local
page with e5-small loaded uses 1,179 MiB (measured 2026-12-07), more than a free host gives. Hypothesis: if Qdrant
Cloud embeds the question with the same model, the web app needs no model and fits in about 1 GB, and because the
passages keep their local vectors, the ranking stays the same. Same model name is not proof of same vectors, so Q1
tests it.

Options considered before this experiment (research, not measured): Vercel (no long-running Python server for
Streamlit), Render free (sleeps after 15 minutes and has 512 MB), Hugging Face Spaces (the Docker SDK was marked paid on
2026-12-07), Oracle Cloud Always Free (needs a card). The user chose Qdrant Cloud + Streamlit Community Cloud on
2026-12-07.

## 2. Options under test
| Option | Exact id and version | License | Size | Notes |
|---|---|---|---|---|
| Index host | Qdrant Cloud free cluster, server 1.20.3, 1 GB RAM, 0.5 vCPU, 4 GB disk | service | 1,339 points, about 4 MiB raw | strict mode on |
| Question embedding | Qdrant Cloud Inference `intfloat/multilingual-e5-small` | MIT (model) | n/a | listed "Free"; free models hosted in the US |
| Local reference | e5-small `614241f6`, `model.fp32.onnx` (pinned in `embedding_profiles.py`) | MIT | 470 MB | same weights that built the passage vectors |
| Web app | Streamlit 1.41.1, qdrant-client 1.20.0, Python 3.12 (`appai/web/requirements.txt`) | Apache-2.0 | venv 642 MB | no torch, no onnxruntime |

## 3. Setup
- Hardware: dev machine, WSL2, 12 CPUs, 6.6 GiB RAM. Not Box numbers.
- Software: Docker 29.9.3; `loomaai:latest` (`sha256:c35508e2e64a…`); `python:3.12-slim`
  (`sha256:aa943ce41142…`); qdrant-client 1.20.0 for every cloud step (1.12.1 in the image for the unit tests).
- Data: local evaluation Qdrant 1.12.6, collections `chunks-pdf-e5-small-614241f6` (1,104 points, 21 items) and
  `chunks-video-e5-small-614241f6` (235 points, 13 items); golden set `eval/golden/heredity-10S04-en-v1.csv` (38
  English questions).
- To reproduce: steps 1-3 of [deploy-public-demo.md](../deploy-public-demo.md) (copy, Q0, Q1, Q3, Q4), then Q2 and Q5:
```bash
# Q2: clean install of the web app's requirements only, 1 GB memory cap, no swap; q2_memory.py is below
( set -a && . ~/.config/looma/secrets.env && set +a && export QDRANT_URL="$QDRANT_CLOUD_URL" \
    QDRANT_API_KEY="$QDRANT_CLOUD_READ_KEY" && \
  docker run --rm --memory 1g --memory-swap 1g -v "$PWD":/src:ro -v "$PWD/q2":/q2:ro -w /src \
    -e QDRANT_URL -e QDRANT_API_KEY python:3.12-slim sh -c 'python -m venv /venv && \
    /venv/bin/pip install -q --no-cache-dir -r appai/web/requirements.txt && /venv/bin/python /q2/q2_memory.py' )
# Q5: one HEAD request per distinct file the index links to (16), asking for byte 0 only
while read -r url; do curl -sI -o /dev/null -H "Range: bytes=0-0" -w "%{http_code} %{content_type} $url\n" "$url"
done < files.txt
```
`files.txt` holds every link `resolve_url()` (`appai/common/content_resolver.py`) makes for the points of both
collections, without the `#page=` part (the browser doesn't send it).

Save the script below as `q2/q2_memory.py`: it is the exact script that was run.

<details><summary><code>q2_memory.py</code></summary>

```python
"""Q2: memory of the public web app in a clean Python with only appai/web/requirements.txt, under a 1 GB cap.

Runs the real entry (appai/web/streamlit_app.py) with Streamlit's AppTest against Qdrant Cloud, asks 3 questions,
then prints peak resident memory (VmHWM) of this process. Gate (fixed 2026-12-07): <= 700 MiB, no OOM kill.
Also boots the real Streamlit server and checks /_stcore/health. Not Box numbers.
"""
import importlib.metadata as md
import os
import subprocess
import sys
import time
import urllib.request

ENTRY = "/src/appai/web/streamlit_app.py"


def status(pid="self", field="VmHWM"):
    with open(f"/proc/{pid}/status") as handle:
        for line in handle:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024


installed = {dist.metadata["Name"].lower() for dist in md.distributions()}
print("model runtimes installed:", sorted(installed & {"torch", "onnxruntime", "sentence-transformers",
                                                        "transformers"}) or "none")
print("qdrant-client", md.version("qdrant-client"), "| streamlit", md.version("streamlit"))

# 1. the real server boots and answers its health check
server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", ENTRY, "--server.headless", "true",
                           "--server.port", "8501", "--browser.gatherUsageStats", "false"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
health = "no answer"
for _ in range(60):
    time.sleep(1)
    try:
        health = urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=2).read().decode()
        break
    except OSError:
        pass
print(f"server health: {health!r}, server RSS at idle {status(server.pid, 'VmRSS'):.0f} MiB")
server.terminate()
server.wait(10)

# 2. the page through the entry, with live cloud searches
from streamlit.testing.v1 import AppTest  # noqa: E402

app = AppTest.from_file(ENTRY, default_timeout=120).run()
assert not app.exception, [e.value for e in app.exception]
assert not app.error, [e.value for e in app.error]
print("models offered:", app.radio(key="model").options)
for question in ("What is heredity?", "Why do children look like their parents?", "How do planets cook rice?"):
    start = time.perf_counter()
    app.text_input(key="question").input(question).run()
    took = time.perf_counter() - start
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    cards = [b.value for b in app.markdown if b.value.startswith("**") and b.value[2:3].isdigit()]
    infos = [i.value[:60] for i in app.info]
    print(f"{question!r}: {len(cards)} cards in {took:.2f} s; first: {cards[0] if cards else infos}")
peak = status()
print(f"Q2: peak RSS (VmHWM) of the page process {peak:.0f} MiB; gate <= 700 MiB: {'PASS' if peak <= 700 else 'FAIL'}")
```
</details>

## 4. Metrics and gate (fixed before running)
| Check | Gate |
|---|---|
| Copy | every point read back with the same id, payload (plus `publish_run_id`) and vector (within 1e-6) |
| Q0 | "What is heredity?" through the cloud-mode retriever: first PDF from chapter 10S04 |
| Q1 | 38 questions × 2 kinds, top 10 of the same cloud collection with the question embedded by the cloud and locally: same points in the same order, every score within 0.002 |
| Q2 | web app from `appai/web/requirements.txt` only, 1 GB cap: no model runtime installed, server healthy, peak RSS ≤ 700 MiB after 3 searches, no OOM |
| Q3 | p95 of 20 cloud searches ≤ 2.0 s (from the dev machine) |
| Q4 | the read-only key's write is refused (401 or 403) |
| Q5 | every file the index links to answers 206 with the right content type |
| Unit tests | full suite passes on qdrant-client 1.12.1 and 1.20.0 |

## 5. Results
| Check | Result | Measured |
|---|---|---|
| Copy | pass | run `publish-2026-12-07-e5-small-1`: 1,104 + 235 points, all read back the same |
| Q0 | pass | first PDF from 10S04 |
| Q1 | pass | 76 rankings (n = 38 questions × 2 kinds), 0 differ; largest score gap prints as 0.000000 |
| Q2 | pass | no model runtime; venv 642 MB; server health `ok`, 57 MiB idle; 3 searches: 2 cards (first 📄 Heredity), 10 cards (first 🎬 Introduction to Heredity), 0 cards with "No confident match"; 1.57-1.72 s per page run; **peak 176 MiB** |
| Q3 | pass | p50 0.647 s, p95 0.753 s (not Box numbers; from the dev machine's network, not from Streamlit's servers) |
| Q4 | pass | refused |
| Q5 | pass | all 1,339 points give a link; 16 distinct files (13 `video/mp4`, 3 `application/pdf`), all 206 with the right type |
| Unit tests | pass | 497 run, 0 failed, 41 skipped on both client versions; skips are integration tests without their settings |

## 6. Analysis
- Q1 shows the cloud's e5-small gives the same question vectors as the pinned local file, within float rounding. The
  demo's ranking is the local ranking, with its known weaknesses (provisional cutoff 0.84; off-topic scores overlap).
- Q2's 176 MiB against 1,179 MiB locally is the model and its runtime left out. The page's imports still pull PyMuPDF,
  pymongo and langchain-huggingface through `chunk_sources.py` → `page_metadata.py` → `activity.py`; none connects to
  anything. Trimming that chain would shrink the install, not change memory much.
- Q2 ran the page through AppTest in one process; the real server was only booted and health-checked. A browser session
  on Streamlit Cloud was not measured yet.
- Q3 was timed from the dev machine. Streamlit Community Cloud's servers are elsewhere (not measured).
- The client warned that 1.20.0 is incompatible with the local 1.12.6 server. Reads worked, and the read-back check
  would have failed otherwise.
- Q5's first scripted tally said 13/16: a bug in the shell test (`&&`/`||` grouping tested PDFs against `video/mp4`).
  The raw lines showed 206 and `application/pdf` for the 3 PDFs.
- Threats: one golden set, English only; one cluster; one day; the free tiers can change their terms.

## 7. Conclusion
The free setup works for this scope: the index (4 MiB) fits the free cluster, the web app fits in far less than 1 GB,
and visitors get the same ranking as the local search. Open: a live check from a browser after deployment; Nepali
questions (not in this golden set); keeping the cluster awake (suspended after a week unused); and whether the tests
can be shared so a teammate can rerun the checks.

## 8. Artifacts
| Artifact | Location | sha256 | Size |
|---|---|---|---|
| Q2 script | in this record (section 3) | `6b60e5c4ed31491a…` (file as run) | 3 KB |
| List of the 16 files (Q5) | rebuilt by the command in section 3 | n/a | 16 lines |
| Copy run | Qdrant Cloud, `publish_run_id = publish-2026-12-07-e5-small-1` | n/a | 1,339 points |
| Command output | not kept; the numbers above are as printed | n/a | n/a |
