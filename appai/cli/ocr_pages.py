"""OCR chosen PDF pages with Tesseract and save the raw text as an OCR run (Phase 2 Requirement 1, problem 6).

What: renders each chosen page in grayscale at one or more resolutions, runs Tesseract on it and writes one JSON
line per page and resolution ("variant"), plus a report with the engine version and model hashes.
Why: the ingest (appai/cli/ingest_pdfs.py --ocr) uses OCR text only for pages whose text layer fails, and only
after the OCR text passes its own gates (appai/common/ocr_text.py). This command produces the candidates; it decides
nothing. Two resolutions by default because the halftone (dotted grey) text of Grade 5 Social Studies reads better
at 150 dpi (p24: known share 0.82 at 150 dpi, 0.49 at 300 dpi) and most pages read better at 300 dpi.
How (build plane only; needs the tesseract binary with the requested traineddata, e.g. in looma-pipeline:dev):
    python -m appai.cli.ocr_pages --content-dir data/content --file textbooks/Class5/.../book.pdf --langs nep
        # dry run: checks the request and prints the plan; nothing is OCR'd or written
    python -m appai.cli.ocr_pages --content-dir data/content --file <path>[@1-20,25] --langs nep+eng \\
        --dpi 300 150 --workers 6 --write --run-id 2026-12-24_ocr-5ss-np
Inputs: PDF files under the content folder (--file is relative to it; paths outside it are refused), Tesseract.
Outputs: with --write, <out>/<run_id>/pages.jsonl ({file, file_sha256, page, variant, dpi, langs, text}: the raw
    Tesseract text, cleaned later by the ingest) and report.json (schema looma.ocr_page/1, engine, inputs with
    sha256, failures, duration, this process's peak memory). Default out: data/ocr (gitignored with data/).
    Never overwrites a run.
Side effects: reads files, runs the local tesseract binary. No network, no database, no downloads.
Exit codes: 0 done; 1 done but some pages failed (listed in the report); 2 bad request or Tesseract missing.
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

import fitz

from ..common.ocr_text import OCR_SCHEMA

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = os.path.join("data", "ocr")
DEFAULT_DPIS = (300, 150)
DEFAULT_LANGS = "nep"
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 1)
PSM = 3                 # Tesseract page segmentation: fully automatic, no OSD (the probe setting)
PAGE_TIMEOUT_S = 300    # one page took 1.4-2.7 s median on the dev machine; a hung process must not block the run
IN_FLIGHT_PER_WORKER = 2  # rendered pages waiting per worker: bounds memory (a 300 dpi A4 PNG is a few MB)


class ConfigError(Exception):
    """A setting or argument is wrong; the message says how to fix it (exit code 2)."""


class OcrError(Exception):
    """Tesseract failed on one page; the run continues and lists the page (exit code 1)."""


@dataclass
class InputFile:
    """A PDF to OCR: its path relative to the content folder, bytes, sha256 and chosen pages."""

    file: str
    data: bytes
    sha256: str
    pages: list[int]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments; environment variables give the defaults."""
    parser = argparse.ArgumentParser(description="OCR chosen PDF pages with Tesseract (dry run unless --write).")
    parser.add_argument("--content-dir", default=os.environ.get("CONTENT_DIR"), help="Looma content folder")
    parser.add_argument("--file", action="append", default=[],
                        help="PDF path relative to the content folder, optionally @pages such as @1-20,25 (repeatable)")
    parser.add_argument("--langs", default=DEFAULT_LANGS, help="Tesseract languages, e.g. nep or nep+eng")
    parser.add_argument("--dpi", nargs="+", type=int, default=list(DEFAULT_DPIS), help="render resolutions")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel Tesseract processes")
    parser.add_argument("--write", action="store_true", help="OCR and write pages.jsonl and report.json")
    parser.add_argument("--out", default=os.environ.get("OCR_OUT_DIR", DEFAULT_OUT_DIR), help="output root")
    parser.add_argument("--run-id", help="override the generated run id")
    return parser.parse_args(argv)


def parse_pages(spec: str, page_count: int) -> list[int]:
    """Turns "1-3,5" into [1, 2, 3, 5] (sorted, no repeats); raises ConfigError outside 1..page_count."""
    pages = set()
    for part in spec.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not match:
            raise ConfigError(f"bad page list {spec!r}: use numbers and ranges such as 1-20,25")
        low, high = int(match.group(1)), int(match.group(2) or match.group(1))
        if not 1 <= low <= high <= page_count:
            raise ConfigError(f"pages {part.strip()!r} are outside 1-{page_count}")
        pages.update(range(low, high + 1))
    return sorted(pages)


def load_input(content_dir: str, spec: str) -> InputFile:
    """Reads one --file request; refuses paths outside the content folder, missing files and unreadable PDFs."""
    relative, _, pages = spec.partition("@")
    root = os.path.realpath(content_dir)
    path = os.path.realpath(os.path.join(root, relative))
    if os.path.commonpath([root, path]) != root:
        raise ConfigError(f"{relative!r} is outside the content folder")
    if not os.path.isfile(path):
        raise ConfigError(f"{relative!r} is not a file in the content folder")
    with open(path, "rb") as handle:
        data = handle.read()
    try:
        with fitz.open(stream=data, filetype="pdf") as document:
            page_count = document.page_count
    except (fitz.FileDataError, RuntimeError, ValueError) as error:
        raise ConfigError(f"{relative!r} cannot be opened as a PDF: {error}") from error
    chosen = parse_pages(pages, page_count) if pages else list(range(1, page_count + 1))
    return InputFile(file=os.path.relpath(path, root).replace(os.sep, "/"), data=data,
                     sha256=hashlib.sha256(data).hexdigest(), pages=chosen)


def engine_info(langs: str) -> dict:
    """Tesseract and Leptonica versions and the sha256 of each requested traineddata file.

    Raises:
        ConfigError: a requested language is not installed.
    """
    version = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, timeout=30, check=False)
    lines = (version.stdout + version.stderr).splitlines()
    tesseract = lines[0].split()[-1] if lines else "unknown"
    leptonica = next((line.strip().split("-", 1)[-1] for line in lines if "leptonica" in line.lower()), "unknown")
    listed = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30, check=False)
    listing = (listed.stdout or listed.stderr).splitlines()
    folder = re.search(r'"(.+?)"', listing[0]) if listing else None
    available = {line.strip() for line in listing[1:]}
    tessdata = {}
    for lang in langs.split("+"):
        if lang not in available or not folder:
            raise ConfigError(f"Tesseract language {lang!r} is not installed (have: {sorted(available)})")
        with open(os.path.join(folder.group(1), f"{lang}.traineddata"), "rb") as handle:
            tessdata[lang] = hashlib.sha256(handle.read()).hexdigest()
    return {"name": "tesseract", "version": tesseract, "leptonica": leptonica, "tessdata": tessdata, "psm": PSM}


def render_png(document, page: int, dpi: int) -> bytes:
    """One page as a grayscale PNG at the given resolution (grayscale: the probe setting; colour adds nothing)."""
    return document[page - 1].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY).tobytes("png")


def ocr_image(png: bytes, langs: str) -> str:
    """Runs Tesseract on one PNG and returns its raw text.

    Raises:
        OcrError: Tesseract exited with an error or ran past PAGE_TIMEOUT_S.
    """
    env = dict(os.environ, OMP_THREAD_LIMIT="1")  # one thread per process; the parallelism comes from --workers
    try:
        done = subprocess.run(["tesseract", "stdin", "stdout", "-l", langs, "--psm", str(PSM)], input=png,
                              capture_output=True, timeout=PAGE_TIMEOUT_S, env=env, check=False)
    except subprocess.TimeoutExpired as error:
        raise OcrError(f"timed out after {PAGE_TIMEOUT_S} s") from error
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise OcrError(f"tesseract exit {done.returncode}: {detail[-1] if detail else 'no message'}")
    return done.stdout.decode("utf-8", errors="replace")


def _run_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return args.run_id
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config = json.dumps({"file": args.file, "langs": args.langs, "dpi": args.dpi}, sort_keys=True)
    return f"ocr-{stamp}-{hashlib.sha256(config.encode()).hexdigest()[:8]}"


def ocr_inputs(inputs: list[InputFile], langs: str, dpis: list[int], workers: int) -> tuple[list[dict], list[dict]]:
    """OCRs every chosen page at every resolution. Pages render in this thread (PyMuPDF is not thread-safe);
    Tesseract processes run in parallel.

    Returns:
        (rows sorted by file, page and dpi, failures [{"file", "page", "dpi", "error"}]).
    """
    rows, failures = [], []
    pending: dict[Future, tuple] = {}

    def collect(done) -> None:
        for future in done:
            file, sha256, page, dpi = pending.pop(future)
            try:
                text = future.result()
            except OcrError as error:
                failures.append({"file": file, "page": page, "dpi": dpi, "error": str(error)})
                continue
            rows.append({"file": file, "file_sha256": sha256, "page": page, "variant": f"{dpi}dpi", "dpi": dpi,
                         "langs": langs, "text": text})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in inputs:
            with fitz.open(stream=item.data, filetype="pdf") as document:
                for page in item.pages:
                    for dpi in sorted(set(dpis)):
                        try:
                            png = render_png(document, page, dpi)
                        except (RuntimeError, ValueError) as error:  # a damaged page; the others go on
                            failures.append({"file": item.file, "page": page, "dpi": dpi, "error": f"render: {error}"})
                            continue
                        pending[pool.submit(ocr_image, png, langs)] = (item.file, item.sha256, page, dpi)
                        if len(pending) >= workers * IN_FLIGHT_PER_WORKER:
                            collect(wait(pending, return_when=FIRST_COMPLETED).done)
        collect(wait(pending).done)
    rows.sort(key=lambda row: (row["file"], row["page"], row["dpi"]))
    failures.sort(key=lambda failure: (failure["file"], failure["page"], failure["dpi"]))
    return rows, failures


def write_run(final: str, rows: list[dict], report: dict) -> str:
    """Writes pages.jsonl and report.json into `final` atomically (via a .partial folder); never overwrites."""
    partial = final + ".partial"
    if os.path.exists(final) or os.path.exists(partial):
        raise ConfigError(f"{final} already exists; choose another --run-id or remove it yourself")
    os.makedirs(partial)
    with open(os.path.join(partial, "pages.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with open(os.path.join(partial, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.write("\n")
    os.rename(partial, final)
    return final


def run(args: argparse.Namespace) -> int:
    """Checks the request, then (with --write) OCRs the pages and writes the run; returns the exit code."""
    started = time.monotonic()
    run_id = _run_id(args)
    final = os.path.join(args.out, run_id)
    try:
        if not args.content_dir or not os.path.isdir(args.content_dir):
            raise ConfigError("set CONTENT_DIR or --content-dir to a copy of Looma's content folder")
        if not args.file:
            raise ConfigError("choose PDFs with --file (repeatable)")
        if args.workers < 1 or any(dpi < 72 or dpi > 600 for dpi in args.dpi):
            raise ConfigError("--workers must be 1 or more and --dpi between 72 and 600")
        inputs = [load_input(args.content_dir, spec) for spec in args.file]
        jobs = sum(len(item.pages) for item in inputs) * len(set(args.dpi))
        if not args.write:
            found = "found" if shutil.which("tesseract") else "MISSING"
            for item in inputs:
                print(f"plan: {item.file} sha256={item.sha256[:12]} pages={len(item.pages)}")
            print(f"run_id={run_id} jobs={jobs} langs={args.langs} dpi={sorted(set(args.dpi))} tesseract={found} "
                  "dry-run (nothing OCR'd or written)")
            return 0
        if os.path.exists(final) or os.path.exists(final + ".partial"):
            raise ConfigError(f"{final} already exists; choose another --run-id or remove it yourself")
        if not shutil.which("tesseract"):
            raise ConfigError("tesseract is not installed here; run this in looma-pipeline:dev")
        engine = engine_info(args.langs)
    except ConfigError as error:
        logger.error("%s", error)
        return 2

    rows, failures = ocr_inputs(inputs, args.langs, args.dpi, args.workers)
    report = {
        "schema": OCR_SCHEMA, "run_id": run_id,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": os.environ.get("CODE_COMMIT", "unknown"), "engine": engine,
        "render": {"library": "pymupdf", "version": fitz.VersionBind, "colorspace": "gray", "format": "png"},
        "versions": {"python": platform.python_version()},
        "config": {"langs": args.langs, "dpi": sorted(set(args.dpi)), "workers": args.workers, "psm": PSM,
                   "omp_thread_limit": 1},
        "inputs": [{"file": item.file, "sha256": item.sha256, "pages": item.pages} for item in inputs],
        "counts": {"files": len(inputs), "jobs": jobs, "pages_ocred": len(rows), "failed": len(failures)},
        "failures": failures,
        "duration_s": round(time.monotonic() - started, 2),
        # This process only. Tesseract's own peak is not measured: a child started by fork/exec inherits the parent's
        # peak in Linux's accounting, so RUSAGE_CHILDREN would just repeat this number (seen in the first 3 runs).
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "cost_note": "dev-machine numbers, not Box numbers",
    }
    try:
        written = write_run(final, rows, report)
    except ConfigError as error:
        logger.error("%s", error)
        return 2
    print(f"run_id={run_id} files={len(inputs)} jobs={jobs} ocred={len(rows)} failed={len(failures)} "
          f"duration_s={report['duration_s']} output={written}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
