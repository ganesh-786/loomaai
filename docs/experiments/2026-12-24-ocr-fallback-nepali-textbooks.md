# Experiment: Does OCR, used only where the PDF text layer fails, recover Nepali textbook text without harming the rest?

| | |
|---|---|
| Date | 2026-12-24 |
| Status | done |
| Owner | Ganesh (TEJ) |
| Informs | no decision yet (Phase 2 Requirement 1, ingest of textbook chapters and PDFs) |
| Code | run on `8c116fa1` + uncommitted changes; committed as `f1b2b3a4` (`feat/p5-25-ocr-fallback`), where a rerun of run B gives the same `content_sha256` |

- **What:** A = text layer only (ingest run `2026-12-24_pdf-ingest_phase2-req1`); B = text layer with an OCR fallback
  (Tesseract 5.5.0, `nep` / `nep+eng`, 300 and 150 dpi), used only for failing pages.
- **How:** the same 1,180 pages (Grade 10 Science EN+NP, Grade 5 Social Studies NP, 42 linked PDFs), the same
  content files (sha256 below), one dev machine; known-word counts, empty pages, gates G1-G7 below.
- **Why:** B passes all 7 gates: 23 of 24 emptied Social Studies pages get text, Social Studies known words +13.7%,
  0 of 569 English pages and 0 healthy pages change. But the OCR text of halftone (grey) print is incomplete.

## 1. Question and hypothesis
The first Phase 2 ingest kept the PDF text layer for every page. On the Grade 5 Social Studies Nepali book that
layer is lossy: rules C5/C6 emptied 24 of 143 pages, page 138 stops mid-sentence, and page 24 is halftone text that
the layer misses. A probe that ran Tesseract `nep` on all 143 pages found 16,420 known words against 13,537 in the
layer (+21%). On a 31-page Nepali Science sample it found fewer (0.92x), so OCR must not replace a whole book.

Hypothesis: replacing only the pages whose text layer is empty, garbage or cut off, and only with OCR text that
passes its own gates, fills most of the emptied Social Studies pages, raises known words where the layer was cut
off, and changes no healthy page.

## 2. Options under test
| Option | Exact id and version | License | Size on disk | Notes |
|---|---|---|---|---|
| A: text layer | PyMuPDF 1.24.13 `get_text`, cleaning C1-C6 (`appai/common/text_cleaning.py`) | AGPL-3.0 (PyMuPDF) | in image | baseline run `2026-12-24_pdf-ingest_phase2-req1`, code `8c116fa1` |
| B: A + OCR fallback | Tesseract 5.5.0, Leptonica 1.84.1, `nep.traineddata` sha256 `280ba945...4f1cb8`, page rendered grayscale at 300 and 150 dpi, `--psm 3`, `OMP_THREAD_LIMIT=1` | Apache-2.0 | `nep` model in image `looma-pipeline:dev` | decision rules in `appai/common/ocr_text.py` |

## 3. Setup
- Hardware: dev laptop, WSL2, 12 logical CPUs, 6.6 GiB RAM. Every time and memory number here is **not a Box number**.
  OCR runs on the build plane only; the Looma Box never runs it.
- Software: `looma-pipeline:dev` (image `sha256:26bf37d7d964...`, Python 3.12.16, PyMuPDF 1.24.13, Tesseract 5.5.0)
  for OCR; `loomaai:latest` (image `sha256:c35508e2e64a...`) for the ingest and the tests.
  **Reproducibility gap:** `looma-pipeline:dev` is built from a Dockerfile that is not on `main` (it is in fork PR
  #28's `pipeline/`), so a teammate cannot rebuild it from this branch yet. Follow-up: Tesseract in a pinned,
  rebuildable image.
- Data (content files, sha256):

| File | Pages | sha256 |
|---|---|---|
| `textbooks/Class5/SocialStudies/SocialStudies_5_Nepali_0005.pdf` | 156 | `3dad1884792a763640c4a52965ad63c4425aecd5cbd459b76a157360d7e9f4d4` |
| `textbooks/Class10/Science/Science_10_Nepali_0020.pdf` | 464 | `5360635df6858ed2b8df58720fc1783fb46c129466de92e70cf18005d2ff6490` |
| `pdfs/3_Layers_of_Earth.pdf` | 4 | `b3329c3d8ce9d73a355f1601f7033b8f4e73185b4597c14be0d8c00d6867d09a` |
| `pdfs/ट्राफिक_संकेतहरू.pdf` | 4 | `85d5613788707b9a1abccacbf33597844a6ffa215dceccd299e9a7baa1c960f3` |

  English pages get no OCR in this run: the only empty English page (10S04 EN p93, a concept-map picture) gave 124
  characters of OCR in the probe, which is below the 20-known-word gate anyway.
- To reproduce (from the repository root; `data/` is gitignored):
```bash
P="docker run --rm --network none --user 1000:1000 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -v $PWD:/work:ro -v $PWD/data/content:/content:ro -v $PWD/data/ocr:/out -w /work --entrypoint python \
  looma-pipeline:dev -m appai.cli.ocr_pages --content-dir /content --out /out --write --workers 8 --dpi 300 150"
$P --langs nep     --run-id 2026-12-24_ocr-5ss-np --file textbooks/Class5/SocialStudies/SocialStudies_5_Nepali_0005.pdf
$P --langs nep+eng --run-id 2026-12-24_ocr-10s-np --file textbooks/Class10/Science/Science_10_Nepali_0020.pdf
$P --langs nep+eng --run-id 2026-12-24_ocr-pdfs-np --file pdfs/3_Layers_of_Earth.pdf --file "pdfs/ट्राफिक_संकेतहरू.pdf"
# then the ingest of run A with three more flags:
#   --ocr /ocr/2026-12-24_ocr-5ss-np --ocr /ocr/2026-12-24_ocr-10s-np --ocr /ocr/2026-12-24_ocr-pdfs-np
```

## 4. Metrics and gate (fixed before running, 2026-12-24)
Decision rules (constants in `appai/common/ocr_text.py`, set from the 4-page probe before this run):
- Known word: 2+ letters and found on 2+ text-layer pages of the same language in the same run.
- Trigger, text layer: **empty** (no words), **garbage** (20+ words, known share under 0.60) or **cut off** (known
  words under 0.60x those of the best accepted OCR variant).
- Accept, OCR variant: lines of 3+ words with under 40% known words dropped first; then 20+ known words, known share
  0.70 or more, and it must pass C5 (and C6 for Nepali). Most known words wins.
- Replace: only with a trigger and an accepted variant, and (unless the page is empty) more known words than the layer.

Gates (pass/fail):

| # | Gate | Pass when |
|---|---|---|
| G1 | No English change | every English page text is identical to run A (no English OCR was given) |
| G2 | Fallback only | every page with `text_method` "ocr" has a trigger and an accepted variant; 0 pages with reason `text_layer_ok` changed |
| G3 | No loss | known words do not fall for any chapter section of either Nepali book, nor for either book as a whole |
| G4 | Recovery | Grade 5 Social Studies pages empty in A: at most 6 of 24 are still empty in B |
| G5 | Text is right | every page that was empty in A and has OCR text in B, plus 10 random other OCR pages: at least 90% are the page's own readable text, judged against the page image (a machine-assisted check, not a human review; the human review is the separate sample for problem 7) |
| G6 | Metadata | 0 PDFs whose grade set leaves out a linked chapter grade; 0 records without lang; 0 records without a subject; every duplicate pair listed with a verdict |
| G7 | Repeatable | a second ingest with the same inputs gives the same `content_sha256` |

Cost, reported and not gated: OCR time and peak memory per run (not Box numbers).

## 5. Results
Run B: `2026-12-24_pdf-ingest_phase2-req1-ocr` (and `...-ocr-rerun` for G7), 1,180 pages, 13.5 s. OCR was used on
25 pages (text layer on 1,155). Checks by `recheck_phase2_ocr.py`, its output `recheck_ocr.json` and the page renderer `render_g5.py`, kept in
`data/phase2-req1/checks/` (local, gitignored).

| # | Gate | Measured | Verdict |
|---|---|---|---|
| G1 | No English change | 0 of 569 English page texts differ from A | pass |
| G2 | Fallback only | 25 OCR pages, all with a trigger and an accepted variant; 0 `text_layer_ok` pages changed; 0 other pages changed | pass |
| G3 | No loss | Social Studies: 13,685 → 15,557 known words (+13.7%), 0 of 36 sections lower; Nepali Science 69,637 → 69,637 (no page met a trigger with an accepted OCR text) | pass |
| G4 | Recovery | 23 of 24 emptied Social Studies pages filled; still empty: 5SS02.08 p50 (OCR known share 0.685 and 0.686, under the 0.70 gate) | pass (1 ≤ 6) |
| G5 | Text is right | 25 of 25 sampled OCR pages are the page's own readable text (the 23 filled pages plus the 2 others: only 2 OCR pages were not empty in A) | pass, see the limits below |
| G6 | Metadata | 0 records whose grade set leaves out a linked chapter grade, 0 without lang, 0 without a subject; 3 duplicate pairs, each with a verdict below | pass |
| G7 | Repeatable | `content_sha256` `f2cbc835…` in both runs | pass |

Where the layer failed but stayed, and why:

| Page | Trigger | Reason | Note |
|---|---|---|---|
| 10S04 EN p93 | empty | `no_ocr` | concept-map picture; no English OCR given |
| 10S14 NP p370 | empty | `ocr_rejected` | 300 dpi OCR failed C6 (wrong script), 150 dpi had 8 known words |
| 5SS02.08 p50 | empty | `ocr_rejected` | known share 0.685/0.686 against 0.70: a borderline left as fixed; needs a reviewed transcript |
| 10S06 EN p159, NP p159 | garbage | `no_ocr` / `ocr_rejected` | **false trigger**: a table of protected animal names (rare words). Layer kept, so nothing lost, but flagged `text_layer_garbage` wrongly |

Duplicate pairs (5-word-shingle Jaccard ≥ 0.75 and containment ≥ 0.80, English only):

| Pair | Jaccard / containment | Verdict |
|---|---|---|
| Atomic Isotopes Guide ~ Isotopes & Atomic Mass Guide | 0.976 / 0.988 | true duplicate: the same guide, only the date line differs (April 2019 vs November 2021) |
| Reactants Results Guide ~ Reactants Products & Leftovers Guide | 0.777 / 0.883 | true duplicate: the same guide, different line wraps and a few diagram labels |
| Circuit Construction Kit AC Guide ~ CC Kit AC Virtual Lab Guide | 0.777 / 0.934 | near duplicate: two simulations whose guides share most text, each with its own screen section; grouping for collapse is right, both items stay |

Cost (dev machine, **not Box numbers**; OCR is build-plane only):

| OCR run | Pages × dpi | Workers | Duration | Peak memory of the Python process |
|---|---|---|---|---|
| `2026-12-24_ocr-5ss-np` (`nep`) | 156 × 2 | 8 | 93.7 s | 448.4 MiB |
| `2026-12-24_ocr-10s-np` (`nep+eng`) | 464 × 2 | 10 | 377.4 s | 369.5 MiB |
| `2026-12-24_ocr-pdfs-np` (`nep+eng`) | 8 × 2 | 8 | 6.6 s | 118.5 MiB |

These three reports also hold `peak_rss_mb.largest_tesseract`. It is **not** Tesseract's memory: a child started by
fork/exec inherits the parent's peak in Linux's accounting, so it repeats the parent's number. The field was removed
from `ocr_pages.py` after these runs; Tesseract's own memory was not measured.

## 6. Analysis
- **Halftone print is the remaining loss, in both sources.** On the filled pages the dark print is read and the grey
  halftone (dotted) print is mostly missing. At 150 dpi Tesseract does not see it; at 300 dpi it reads it as noise
  ("हर्‌ थि 222 उ (० पृ"), which the line filter then drops correctly. Pages 12, 24, 25, 26 and 10 are clearly only
  partly recovered (p12: 34 of about 150 words). The kept text layer loses grey print too: the grey exercise heading
  "अभ्यास / प्रश्नको उत्तर" is found in 26 of 36 sections (a proxy, not a measurement of the loss).
- **Residual noise.** Some OCR pages keep short noise lines that the filter can't judge (digits and 1-2 word lines, for
  example the top of p108) and garbled running footers that C2/C2b did not match ("सासपज्जिक अम्ययन ता…" on p55,
  p73, p95). Their effect on retrieval is not measured.
- **Nepali Science needed nothing from OCR** in this run: no page met a trigger with an accepted OCR text, except
  p370, whose OCR failed C6. This agrees with the probe (OCR 0.92x the layer's known words).
- **The `garbage` trigger has false positives** on name tables. It only flags; it never removes text.
- Threats to validity: one book per subject; the lexicon comes from the same run; G5 was judged against page images
  by a machine-assisted check, not by a person; thresholds come from a 4-page probe.

## 7. Conclusion
The fallback does what it was built to do and nothing more: it fills pages the text layer lost (23 of 24) and repairs
cut-off pages (p138: 42 → 94 known words) without touching any healthy page or any English page, and it is
repeatable. It does **not** recover grey halftone print. Open: (1) an image-preprocessing experiment (descreening:
blur and threshold at 300-400 dpi) or reviewed transcripts for halftone pages; (2) a human review sample of OCR and
text-layer pages (problem 7); (3) whether the `garbage` trigger should skip table pages. No ADR: this is an ingest
fallback, not a production technology choice.

## 8. Artifacts
| Artifact | Location | sha256 | Size |
|---|---|---|---|
| Run A pages | `data/ingest/2026-12-24_pdf-ingest_phase2-req1/pages.jsonl` (local, gitignored) | `e3a94c96b847794d5cbdd89a7574f3838ee213529ab86033646609acc5323c71` | 3.8 MB |
| Run B pages | `data/ingest/2026-12-24_pdf-ingest_phase2-req1-ocr/pages.jsonl` | `ec9c6233c0347f4a6ef2b7a11ba7a235e4235fde1584722026d3501b09c0dab2` | 4.6 MB folder |
| OCR Social Studies | `data/ocr/2026-12-24_ocr-5ss-np/pages.jsonl` | `994f10db95736022b6300e88bd557d782456290cd5f8d0adefe65adb2ceb6d5c` | 868 KB folder |
| OCR Science | `data/ocr/2026-12-24_ocr-10s-np/pages.jsonl` | `f3e1832c020985207d71bbfabab0eacde326bb8ed26df3a585fd1906d45be4ab` | 3.1 MB folder |
| OCR PDFs | `data/ocr/2026-12-24_ocr-pdfs-np/pages.jsonl` | `c7adb306dbc1b75715eabf89f29a5d3370655ddabfaa9414aea110c32f96119b` | 20 KB folder |
