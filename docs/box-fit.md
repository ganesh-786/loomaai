# Box-fit gates: can an embedding model run on a Looma Box?

For developers and reviewers who pick or change the embedding model. After reading, you can run the Box-fit gates on
a model, read the verdict, and know what the verdict does and doesn't prove.

Last verified: 2026-12-07: unit tests, integration controls and the five model runs below, on branch
`feat/p5-16-box-fit-gates` (based on `65fee2c3`) before its first commit (see [testing.md](testing.md))

A Looma Box is an Odroid C4: four ARM Cortex-A55 cores, 4 GB of RAM shared with MongoDB, Apache/PHP and the OS, and
no internet in class. An embedding model that can't run there is useless for Box search, however well it ranks
results. The Box-fit gates check that first, before anyone spends time on embedding or evaluating the model.

## Verdict (runs of 2026-12-04)

**e5-small and MiniLM-L12 fit the Box. mpnet, e5-base and bge-m3 don't.** Full record, with every number and file
hash: [experiments/2026-12-04-box-fit-gates.md](experiments/2026-12-04-box-fit-gates.md).

| Model | License | Offline | Memory (1 GiB budget) | ARM64 (Cortex-A55) | Nepali (report only) | Verdict |
|---|---|---|---|---|---|---|
| e5-small | pass (MIT) | pass | pass: 980.1 MiB peak | pass: 76 of 76 vectors match | 0% unknown, 1.95 tokens/word | **fits** |
| MiniLM-L12 | pass (Apache-2.0) | pass | pass: 987.7 MiB peak | pass: 76 of 76 vectors match | 0% unknown, 1.95 tokens/word | **fits** |
| mpnet | pass (Apache-2.0) | pass | **fail**: 1,315.9 MiB peak | **fail**: needs torch, not in the Box image | 4.4% unknown, 4.10 tokens/word | **rejected** |
| e5-base | pass (MIT) | pass | **fail**: killed; needs 2,060.3 MiB | pass: 76 of 76 vectors match | 0% unknown, 1.95 tokens/word | **rejected** |
| bge-m3 | pass (MIT) | pass | **fail**: killed; needs 1,791.2 MiB | pass: 10 of 10 vectors match | 0% unknown, 1.95 tokens/word | **rejected** |

What this means in plain words:

- **Both models that fit are tight on memory.** With the full library index (71,000 chunks) in memory, e5-small
  peaks at 980.1 MiB and MiniLM-L12 at 987.7 MiB, against 1,024 MiB. That leaves 36-44 MiB (about 4%). Two earlier
  runs of e5-small the same day peaked at 977.8 and 986.4 MiB, so expect about ±5 MiB between runs.
- **e5-base and bge-m3 would need a budget of about 2 GiB.** They were killed while loading, after the index was
  built. Re-runs with a bigger cap measured what they need: 2,060.3 and 1,791.2 MiB.
- **mpnet (the prototype's model) fails three ways.** It needs PyTorch, which the Box search image doesn't have.
  Its process uses 1,315.9 MiB. Its tokenizer breaks Nepali words into letters.
- **On the Box's CPU, the fp32 models give the same vectors as the x86 machine that built the index**, to float
  rounding (largest difference per value 1.9e-7 to 2.6e-7). So an index built on a laptop works on a Box.
- **Every model is missing its license text.** No model folder has a `LICENSE` or `NOTICE` file, and e5-small and
  mpnet have no model card. MIT and Apache-2.0 both require the notice to ship with every copy, so the Box bundle
  must add it. This doesn't change a verdict (the user's decision, 2026-12-04).

Not proven by these runs: speed on a real Odroid, memory on ARM, and which model ranks best (that needs the
labelled golden set, [golden-eval.md](golden-eval.md)). See [Limits](#limits).

## What each gate checks

```text
 model profile (embedding_profiles.py) ─┐
 model folder (sha256 checked first) ───┼─► appai/cli/box_fit.py (host, Python standard library only)
 question CSVs (English, Nepali) ───────┘        │
                                                 ├─► license check: no container
                                                 │
                                                 ├─► container 1, x86 ─────────────► offline, memory, Nepali,
                                                 │   --network none                  x86 reference vectors
                                                 │   --memory = --memory-swap = budget
                                                 │   71,000-chunk index, then the model
                                                 │
                                                 ├─► container 1b, x86 ────────────► "needs N MiB"
                                                 │   only after a memory failure: same run with a bigger cap
                                                 │
                                                 └─► container 2, arm64 under qemu ─► ARM64 (cosine vs x86)
                                                     QEMU_CPU=cortex-a55, --network none
                                                           │
 run folder: stats, vectors, container records ◄───────────┘
 report.md (the experiment record) ◄── appai/common/box_fit.py (pass/fail rules)
```

Each gate ends as **pass**, **fail** or **not decided**. "Not decided" means the run couldn't show the answer, for
example because the container was killed before the step the gate needs. It blocks a "fits" verdict, just as a
failure does, so a broken test setup is never mistaken for a model that fits.

| Gate | The question | How it is checked | Pass when |
|---|---|---|---|
| License | May we copy the model onto every Box? | The license in the model's profile, and the `license:` line of its model card if there is one | The license is MIT, Apache-2.0, BSD-2-Clause or BSD-3-Clause, and the card doesn't name another one. A missing card or missing license text is listed as an action. |
| Offline | Does it run with no internet? | The x86 container has no network (`--network none`). The probe lists the network interfaces and tries one connection to a test address that no real host answers (192.0.2.1). | The run finishes, the container saw only `lo`, the connection failed, and no error came from a download attempt |
| Memory | Does it fit the AI memory budget? | The same container is capped at the budget with swap off. The probe builds the full-library index first, then loads the model, embeds every question and searches the index. It reads the cap back from the container. | The container is not killed, the run finishes, and the process peak (VmHWM) is within the budget |
| ARM64 | Does the Box's CPU give the same results? | The arm64 image runs under qemu as a Cortex-A55. The probe checks the CPU it sees (part `0xd05`, no SVE, i8mm or bf16) and embeds the questions. | Every question vector has cosine ≥ 0.999 with the x86 vector, and both images hold the same runtime versions |
| Nepali | Does the tokenizer keep Devanagari words whole? | Tokens and unknown tokens on the Nepali questions | Fewer than 1% unknown tokens and at most 2.5 tokens per word. Report-only by default (`--nepali report`); `--nepali gate` makes it count. |

### Why the rules are this strict

Each rule closes a gap that a looser test missed:

- **The ARM gate checks the emulated CPU.** By default, qemu emulates a "max" CPU with features the Cortex-A55
  lacks (SVE2, i8mm, bf16), and onnxruntime picks different int8 kernels on it. On 2026-12-04, MiniLM int8 vectors
  from the two CPU models differed (cosine 0.963). A run on the wrong CPU is "not decided", never "pass".
- **The memory gate checks the process peak as well as the kill.** Under a container cap, a shared file page (a
  library, a model file) is charged to whichever container read it first. mpnet ran beside the Search page
  container, which uses the same image, so 291.9 MiB of its pages were charged to that container: mpnet survived a
  1 GiB cap while holding 1,315.9 MiB. A Box has no such neighbor, so the process peak must fit too.
- **The index is in memory during the test.** On 2026-12-03, model and index were measured apart and added up
  (868 + 74 MiB). Measured together, with the largest library size (71,000 chunks, the top of the 2026-11-25 sizing
  of 30,000 to 71,000), the peak is about 980 MiB.
- **The offline gate proves the network was really gone.** Docker's `--network none` alone is not trusted: the
  probe confirms it from inside the container.

### Controls: proof that each gate can fail

`tests/integration/test_box_fit_controls.py` runs these with real containers and models (results:
[testing.md](testing.md)):

| Control | Expected | Seen |
|---|---|---|
| A model that has to be downloaded, offline switch on and off | offline **fail** | fail both times: `OSError: We couldn't connect to 'https://huggingface.co'` |
| e5-small with the full index at a 512 MiB cap | memory **fail** (killed) | killed; the cap read back was 512 MiB |
| e5-small with the full index at 1 GiB | memory and offline **pass** | pass; cap 1 GiB, swap 0, only `lo` |
| arm64 on qemu's default CPU | ARM64 **not decided** | not decided: "the emulated CPU is not the Box's" |
| arm64 as a Cortex-A55 | ARM64 **pass** | pass |
| Probe vs production embedding (`chunk_embeddings.load_embeddings`) | identical vectors | bit-identical for mean pooling, CLS pooling and sentence-transformers |

## How to run it

### What you need

| Need | Where it comes from | Check |
|---|---|---|
| Docker, with arm64 emulation (qemu) | Usually registered by Docker Desktop. Otherwise: `docker run --privileged --rm tonistiigi/binfmt --install arm64` (a download) | `ls /proc/sys/fs/binfmt_misc/` lists `aarch64` or `qemu-aarch64` |
| `looma-search:dev` (x86) and `looma-search:dev-arm64` | `make search-image` and `make search-image-arm64` on the fork branch `feat/p5-05-passage-page-metadata` (`pipeline/Dockerfile.serve`: base image pinned by digest, packages from `pipeline/requirements-serve.lock`). Downloads the base image and packages. | `docker image inspect looma-search:dev-arm64 --format '{{.Architecture}}'` prints `arm64` |
| `loomaai:latest` (mpnet only, which needs PyTorch) | `make build` in this repository | `docker image inspect loomaai:latest` |
| The model files, one folder per model | Pinned downloads: [search-ui.md, "Compare the models by hand"](search-ui.md#compare-the-models-by-hand), step 1. The run checks every file's sha256 first. | — |
| English questions | `eval/golden/heredity-10S04-en-v1.csv` (in Git) | — |
| Nepali questions (optional) | Not in Git yet: see [Open items](#open-items) | — |
| Free memory on the host | The budget plus 512 MiB for each capped run; for the re-run after a failure, the budget plus 768 MiB | `grep MemAvailable /proc/meminfo` |

The run never pulls an image, makes no network calls and writes nothing to MongoDB or Qdrant. Its containers start
as your user, with a read-only root file system.

### Run one model

From the repository root, on the host (the tool drives Docker, so it doesn't run inside a container):

```bash
python3 -m appai.cli.box_fit --models e5-small --models-dir <models folder> \
  --questions eval/golden/heredity-10S04-en-v1.csv <nepali questions.csv>
```

Expected end of the output (about 1.5 minutes for e5-small; times are from the dev machine):

```text
INFO e5-small: memory  pass    finished under the 1024 MiB cap with no swap; peak process memory 980.1 MiB
INFO e5-small: arm64   pass    all 76 vectors match x86 on an emulated Cortex-A55 (min cosine 1.000000000)
INFO run 2026-12-04_074725_box-fit done in 116 s: 1 of 1 fit; e5-small: fits
```

Useful options:

| Option | Default | Use |
|---|---|---|
| `--budget` | `1g` | The AI memory budget. Provisional: Skip sets the number. |
| `--index-chunks` | `71000` | Chunks in the in-memory index (the largest full-library size). `0` tests the model alone. |
| `--nepali` | `report` | `off`, `report` (measured, not counted) or `gate` |
| `--arm-max-questions` | `0` (all) | Only the first N questions per language on arm64. Needed for bge-m3: emulation is slow. |
| `--measure-cap` | `3g` | Cap of the re-run that measures the need after a memory failure (lowered to what the host can spare; `0` = no re-run) |
| `--timeout` | `1800` | Seconds per container. If it runs out, the gate is "not decided". |
| `--doc` | none | Also write the report to this path, such as `docs/experiments/<date>-box-fit-<model>.md` |

### Several models

Run them one at a time if a single run would take too long (e5-base takes about 6 minutes, mostly ARM emulation).
Then combine the runs into one report. This runs nothing; it refuses runs made with a different commit, version of
the tool, question files, images, budget or index size:

```bash
python3 -m appai.cli.box_fit --from-runs data/eval-runs/<run 1> data/eval-runs/<run 2> \
  --doc docs/experiments/<date>-box-fit-gates.md
```

### Read the result

| Exit code | Meaning |
|---|---|
| 0 | Every model fits |
| 1 | At least one model is rejected or not decided: read the report |
| 2 | Nothing ran: a setting, image, model file or qemu is missing or wrong. The message says which and how to fix it. |

Each run writes `data/eval-runs/<UTC date>_<time>_box-fit/` (not in Git):

| File | Holds |
|---|---|
| `report.md` | The experiment record: verdicts, every measured number, how to reproduce |
| `run.json` | The same as data, with the commit and a fingerprint of the tool's code (`tool_sha256`) |
| `<model>/x86/`, `<model>/x86-measure/`, `<model>/arm64/` | Per container: `stats.json` (memory after each step, network, CPU, versions, errors), `vectors.json`, `container.json` (docker's record and the exact command), `log.txt` |
| `checksums.sha256` | sha256 of every file in the folder |

## Limits

- **Speed on the Box is not measured.** Emulation proves the results are correct, not how fast they are. The
  latencies in the report (13-75 ms at p50) are x86 dev-machine numbers, not Box numbers.
- **Memory is measured on x86 only.** Under qemu the process also holds the emulator's own memory, so the arm64 run
  doesn't report memory. ARM memory needs a real Odroid.
- **The budget caps one process.** On the Box, MongoDB, Apache/PHP and the OS share the 4 GB. MongoDB's default
  cache can grow to 1.5 GB on 4 GB of RAM (50% of RAM minus 1 GB), but Looma's database holds 49.3 MB of data and
  3.4 MB of indexes (`db.stats()` on the local `looma-db`, 2026-12-04), so it can't fill that cache today. The AI
  budget is Skip's number. 1 GiB is the provisional figure used since 2026-12-03.
- **The index is synthetic.** Random unit vectors of the right size measure memory and search time, not search
  quality.
- **Only the pinned fp32 files are tested.** int8 files are not profiles. On a Cortex-A55 their vectors differ from
  x86 (cosine 0.994 for e5-small and MiniLM, measured 2026-12-04), so they would fail the ARM64 gate.
- **The license check covers the model's license, not its training data.**

## Open items

| Item | Why it matters | Proposed next step |
|---|---|---|
| The AI memory budget | Every memory verdict depends on it. At 1 GiB both models that fit have about 4% headroom. | Skip sets the number |
| License text in the Box bundle | MIT and Apache-2.0 require the notice in every copy | Add each model's license text and card to the bundle (a download: ask first) |
| Nepali question file not in Git | The runs used a CSV built from the gitignored 2026-12-03 question file (sha256 `dc5f83d7…`), whose Nepali text comes from [golden-sets.md](golden-sets.md). Ashok can't rebuild it from Git. | Add `eval/golden/heredity-10S04-ne-v1.csv` (needs approval) |
| Runtime images come from another branch | `looma-search` is built on `feat/p5-05-passage-page-metadata`, not on this branch | Bring `Dockerfile.serve` into this line of work, or keep the build steps above |
| Box speed and ARM memory | Not measurable without a board | Odroid access (question for Skip) |

## Troubleshooting

- **`no enabled qemu-aarch64 entry`**: arm64 emulation isn't registered. See [What you need](#what-you-need).
- **`image 'looma-search:dev-arm64' ... is not on this machine`**: the run never pulls. Build the image, or pass
  `--image-arm64 <tag>`.
- **`... is not the pinned e5-small file: sha256 ...`**: the model folder holds other files than the profile pins.
  Download the pinned revision again.
- **Memory "not decided: not run: the host had N MiB available"**: close other containers or apps, then run again.
  The run won't start a capped container without spare memory, because a host short of memory can kill a container
  below its cap and fake a failure.
- **ARM64 "not decided: the arm64 run timed out"**: use `--arm-max-questions 5` or a longer `--timeout`.
- **Exit code 125 in a `log.txt`**: Docker refused to start the container; the log says why.

## Code

| File | Role |
|---|---|
| `appai/cli/box_fit.py` | The command: checks, runs the containers, writes the run folder and report |
| `appai/common/box_fit.py` | The pass/fail rules, verdicts, question loading and the report (no Docker, testable) |
| `appai/common/box_fit_probe.py` | Runs inside each container; mounted alone, so it imports nothing from the repository |
