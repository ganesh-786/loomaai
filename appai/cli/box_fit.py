"""Run the Box-fit gates for embedding models and write their experiment record.

What: for each model, checks its license, then runs the probe (appai/common/box_fit_probe.py) in containers:
  x86   --network none, --memory = --memory-swap = the AI budget, a full-library synthetic index in memory
        -> offline and memory gates, the reference vectors, the Nepali token counts, x86 cost
  x86-measure (only after an out-of-memory kill) the same run with a bigger cap, to measure how much it needs
  arm64 the Box image under qemu as a Cortex-A55, --network none -> ARM64 gate (vectors compared with x86)
and judges them with appai/common/box_fit.py. Writes a run folder with every raw result, run.json, report.md (the
experiment record) and checksums.sha256; --doc copies report.md into docs/.
Why: a model that cannot run offline, in the Box's memory, on its ARM CPU, or under a license that allows copying it
onto every Box, must be rejected before any embedding or evaluation work is spent on it. See docs/box-fit.md.
How (from the repository root, on the host: it drives Docker, so it does not run inside a container):
    python3 -m appai.cli.box_fit --models e5-small minilm-l12 --models-dir <models folder> \\
        --questions eval/golden/heredity-10S04-en-v1.csv [<nepali.csv>] [--budget 1g] [--doc <docs/experiments/...md>]
Combine finished runs (one per model, when one run would take too long) into one report, running nothing:
    python3 -m appai.cli.box_fit --from-runs <run folder> [<run folder> ...] --doc <docs/experiments/...md>
Inputs: local model folders (pinned by embedding_profiles.py, checked by sha256 first), question CSVs (id, lang,
query), local Docker images (never pulled).
Outputs: <out>/<UTC date>_<time>_box-fit/ and, with --doc, the report at that path.
Side effects: starts and removes containers named boxfit-<run id>-*; reads /proc/meminfo, the binfmt_misc entry and
the git commit. No network (every container has --network none; images are used only if already present), no
MongoDB, no Qdrant. Standard library only, so it runs with the host's python3.
Exit codes: 0 every model fits; 1 a model is rejected or not decided; 2 a setting, image, model file or qemu is
missing or wrong.
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from ..common import box_fit as bf
from ..common.embedding_profiles import CLS, ONNX, PROFILES, Profile, verify_model

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBE_FILE = os.path.join(REPO_ROOT, "appai", "common", "box_fit_probe.py")
BINFMT_DIR = "/proc/sys/fs/binfmt_misc"  # entries name the qemu-aarch64 interpreter under any name
# Images built from the pipeline worktree's Dockerfile.serve (onnxruntime, tokenizers, numpy; no torch), one per
# architecture from the same lock file. Tags as found locally; the run records their ids.
DEFAULT_IMAGES = {"x86": "looma-search:dev", "arm64": "looma-search:dev-arm64", "torch": "loomaai:latest"}
DEFAULT_TORCH_PYTHON = "/app/.venv/bin/python"  # the app image's virtualenv (sentence-transformers models only)
DEFAULT_BUDGET = "1g"  # provisional: Skip sets the AI budget (looma-rag-context, constraints.md)
DEFAULT_BUDGET_SOURCE = "provisional: Skip sets the AI budget; 1 GiB is the figure used since 2026-12-03"
# Full-library chunk count, upper end of the 2026-11-25 sizing (30k-71k chunks of 200 tokens; mid 47,942).
# The upper end, so a model that passes here still fits when the library is indexed in full.
DEFAULT_INDEX_CHUNKS = 71_000
MIN_INDEX_CHUNKS = 100  # the probe keeps a top 10; a smaller index is a typo
DEFAULT_MEASURE_CAP = "3g"  # cap of the re-run that measures what an out-of-memory model needs
HOST_MARGIN_MIB = 512  # host memory left free beside a capped container, so the host's own OOM killer stays out
MIN_MEASURE_STEP_MIB = 256  # a re-run with less extra room than this tells us almost nothing
DEFAULT_TIMEOUT_S = 1800  # per container; arm64 emulation of a large model is slow
DOCKER_TIMEOUT_S = 120  # docker inspect, kill, rm and friends
TMPFS = "/tmp:rw,size=256m"  # HOME for libraries that want one; counts toward the memory cap like any RAM


class SetupError(Exception):
    """A setting, image, model file or qemu is missing or wrong: nothing can be measured."""


@dataclass(frozen=True)
class Images:
    """Docker images per role, by local tag."""

    x86: str
    arm64: str
    torch: str
    torch_python: str


@dataclass(frozen=True)
class Settings:
    """What every model in one run is tested with."""

    budget_mib: int
    budget_source: str
    nepali: str
    index_chunks: int
    cpus: int
    threads: int
    timeout_s: int
    arm_max_questions: int
    measure_cap_mib: int
    qemu_cpu: str


@dataclass(frozen=True)
class RunSpec:
    """One probe container."""

    name: str
    image: str
    platform: str
    python: str
    model_dir: str
    probe_file: str
    questions_file: str
    out_dir: str
    probe_args: tuple[str, ...]
    cpus: int
    memory_mib: int | None = None
    qemu_cpu: str | None = None
    user: str = ""
    # Extra environment, set after the defaults so it wins. Only the integration tests use it, to turn the library's
    # own offline switch off and show that the network block alone stops a download.
    env: tuple[tuple[str, str], ...] = ()


def docker_command(spec: RunSpec) -> list[str]:
    """The `docker run` command for one probe container.

    The container has no network, cannot pull, cannot write outside /out and /tmp, and, under a cap, cannot swap
    (--memory-swap equal to --memory), so running out of memory ends in a kill rather than a slow pass.

    Raises:
        ValueError: a mounted path is relative (docker would read it as a volume name and refuse to start).
    """
    for path in (spec.model_dir, spec.probe_file, spec.questions_file, spec.out_dir):
        if not os.path.isabs(path):
            raise ValueError(f"mount path {path!r} must be absolute")
    command = ["docker", "run", "--name", spec.name, "--pull", "never", "--platform", spec.platform,
               "--network", "none", "--read-only", "--tmpfs", TMPFS, "--cpus", str(spec.cpus)]
    if spec.user:
        command += ["--user", spec.user]
    if spec.memory_mib is not None:
        command += ["--memory", f"{spec.memory_mib}m", "--memory-swap", f"{spec.memory_mib}m"]
    for name, value in (("HOME", "/tmp"), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
                        ("HF_HUB_DISABLE_TELEMETRY", "1"), ("PYTHONDONTWRITEBYTECODE", "1"),
                        # numpy's BLAS threads fight onnxruntime's over 4 CPUs (MiniLM p95 92.9 -> 12.6 ms, 2026-12-03)
                        ("OPENBLAS_NUM_THREADS", "1")):
        command += ["-e", f"{name}={value}"]
    if spec.qemu_cpu:
        command += ["-e", f"QEMU_CPU={spec.qemu_cpu}"]  # read by qemu-user, which runs the arm64 binaries
    for name, value in spec.env:
        command += ["-e", f"{name}={value}"]
    command += ["-v", f"{spec.model_dir}:/model:ro", "-v", f"{spec.probe_file}:/probe/box_fit_probe.py:ro",
                "-v", f"{spec.questions_file}:/work/questions.json:ro", "-v", f"{spec.out_dir}:/out",
                "--entrypoint", spec.python, spec.image, "/probe/box_fit_probe.py", *spec.probe_args]
    return command


def probe_args_for(profile: Profile, mode: str, index_chunks: int, threads: int) -> list[str]:
    """The probe's arguments for one model. arm64 runs build no index: memory under emulation is not the Box's."""
    return ["--mode", mode, "--runtime", "onnx" if profile.runtime == ONNX else "sentence-transformers",
            "--model-dir", "/model", "--pooling", "cls" if profile.pooling == CLS else "mean",
            "--query-prefix", profile.query_prefix, "--max-tokens", str(profile.max_tokens),
            "--questions", "/work/questions.json", "--index-chunks", str(index_chunks if mode == "x86" else 0),
            "--dims", str(profile.dims), "--threads", str(threads), "--out", "/out"]


def container_record(inspect: list | None, returncode: int | None, timed_out: bool, wall_s: float) -> dict:
    """What docker says about a finished container (or that it was never created)."""
    if not inspect:
        return {"exit_code": returncode, "oom_killed": False, "timed_out": timed_out, "network_mode": None,
                "memory_bytes": None, "memory_swap_bytes": None, "image_id": None, "wall_s": wall_s, "created": False}
    entry = inspect[0]
    state, host = entry.get("State") or {}, entry.get("HostConfig") or {}
    return {"exit_code": state.get("ExitCode", returncode), "oom_killed": bool(state.get("OOMKilled")),
            "timed_out": timed_out, "network_mode": host.get("NetworkMode"), "memory_bytes": host.get("Memory"),
            "memory_swap_bytes": host.get("MemorySwap"), "image_id": entry.get("Image"), "wall_s": wall_s,
            "created": True}


def run_container(spec: RunSpec, timeout_s: int, runner=subprocess.run) -> dict:
    """Runs one probe container in the foreground, records docker's view of it, and removes it.

    Args:
        spec: the container.
        timeout_s: seconds before the container is killed; the record then says timed_out (not out of memory).
        runner: subprocess.run, or a fake in tests.

    Returns:
        container_record(); also written to <out_dir>/container.json. The probe's output goes to <out_dir>/log.txt.
    """
    os.makedirs(spec.out_dir, exist_ok=True)
    runner(["docker", "rm", "-f", spec.name], capture_output=True, timeout=DOCKER_TIMEOUT_S)
    started, timed_out, returncode = time.monotonic(), False, None
    with open(os.path.join(spec.out_dir, "log.txt"), "wb") as log:
        try:
            returncode = runner(docker_command(spec), stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            logger.warning("%s: timed out after %d s; killing it", spec.name, timeout_s)
            runner(["docker", "kill", spec.name], capture_output=True, timeout=DOCKER_TIMEOUT_S)
            runner(["docker", "wait", spec.name], capture_output=True, timeout=DOCKER_TIMEOUT_S)
    wall_s = round(time.monotonic() - started, 1)
    inspected = runner(["docker", "inspect", spec.name], capture_output=True, timeout=DOCKER_TIMEOUT_S)
    try:
        inspect = json.loads(inspected.stdout) if inspected.returncode == 0 else None
    except ValueError:
        inspect = None
    record = container_record(inspect, returncode, timed_out, wall_s)
    runner(["docker", "rm", "-f", spec.name], capture_output=True, timeout=DOCKER_TIMEOUT_S)
    _write_json(os.path.join(spec.out_dir, "container.json"), {"command": docker_command(spec), **record})
    return record


def mem_available_mib(meminfo_text: str) -> int:
    """MemAvailable from /proc/meminfo, in MiB.

    Raises:
        ValueError: the line is missing.
    """
    for line in meminfo_text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise ValueError("no MemAvailable line in /proc/meminfo")


def host_available_mib() -> int:
    """The host's available memory now, in MiB."""
    with open("/proc/meminfo", encoding="ascii") as handle:
        return mem_available_mib(handle.read())


def plan_measure_cap(budget_mib: int, requested_mib: int, available_mib: int,
                     margin_mib: int = HOST_MARGIN_MIB) -> tuple[int | None, str]:
    """The cap of the re-run that measures an out-of-memory model's need, or None and why not.

    The cap is the requested one, lowered to what the host can spare, and must exceed the budget by
    MIN_MEASURE_STEP_MIB to be worth running.
    """
    if requested_mib <= 0:
        return None, "re-run disabled (--measure-cap 0)"
    cap = min(requested_mib, available_mib - margin_mib)
    if cap < budget_mib + MIN_MEASURE_STEP_MIB:
        return None, (f"the host had {available_mib} MiB available; a re-run needs at least "
                      f"{budget_mib + MIN_MEASURE_STEP_MIB + margin_mib} MiB to add {MIN_MEASURE_STEP_MIB} MiB")
    return cap, ""


def license_inputs(model_dir: str) -> tuple[str | None, bool]:
    """The model card's text (README.md) or None, and whether a LICENSE or NOTICE file is in the folder."""
    card = None
    card_path = os.path.join(model_dir, "README.md")
    if os.path.isfile(card_path):
        with open(card_path, encoding="utf-8", errors="replace") as handle:
            card = handle.read()
    notice = any(name.split(".")[0].upper() in ("LICENSE", "LICENCE", "NOTICE") for name in os.listdir(model_dir))
    return card, notice


def model_disk_mb(profile: Profile, model_dir: str) -> float:
    """Size of the model's pinned files, in MB (what a Box bundle must hold)."""
    return round(sum(os.path.getsize(os.path.join(model_dir, name)) for name in profile.files) / 1e6, 1)


def read_probe(out_dir: str) -> tuple[dict | None, dict | None]:
    """The probe's stats.json and vectors.json from one run folder; None for a file that is missing or unreadable."""
    found = []
    for name in ("stats.json", "vectors.json"):
        try:
            with open(os.path.join(out_dir, name), encoding="utf-8") as handle:
                found.append(json.load(handle))
        except (OSError, ValueError):
            found.append(None)
    return found[0], found[1]


def _finished(container: dict, probe: dict | None) -> bool:
    return bool(probe and probe.get("completed")) and container.get("exit_code") == 0 \
        and not container.get("oom_killed") and not container.get("timed_out")


def evaluate_model(profile: Profile, model_dir: str, run_id: str, run_dir: str, settings: Settings, images: Images,
                   run_fn, available_fn, probe_file: str, user: str) -> dict:
    """Runs and judges every gate for one model.

    Args:
        profile: the model's pinned profile.
        model_dir: its local folder (already checked against the profile's hashes).
        run_id: the run's id, used in container names.
        run_dir: the run folder; holds questions.json and questions-arm64.json.
        settings: the run's settings.
        images: the images per role.
        run_fn: run_container, or a fake in tests: (RunSpec, timeout_s) -> container record.
        available_fn: () -> the host's available memory in MiB.
        probe_file: the probe script to mount.
        user: "uid:gid" the containers run as.

    Returns:
        The model's entry of the run record: profile facts, gate results, verdict, cost and the re-run's result.
    """
    model_out = os.path.join(run_dir, profile.name)
    gates: dict[str, bf.GateResult] = {}
    gates[bf.LICENSE] = bf.check_license(profile.license, *license_inputs(model_dir))

    torch = profile.runtime != ONNX
    x86 = RunSpec(name=f"boxfit-{run_id}-{profile.name}-x86", image=images.torch if torch else images.x86,
                  platform="linux/amd64", python=images.torch_python if torch else "python", model_dir=model_dir,
                  probe_file=probe_file, questions_file=os.path.join(run_dir, "questions.json"),
                  out_dir=os.path.join(model_out, "x86"),
                  probe_args=tuple(probe_args_for(profile, "x86", settings.index_chunks, settings.threads)),
                  cpus=settings.cpus, memory_mib=settings.budget_mib, user=user)
    x86_stats = x86_vectors = None
    available = available_fn()
    if available < settings.budget_mib + HOST_MARGIN_MIB:
        reason = (f"not run: the host had {available} MiB available, under the {settings.budget_mib} MiB cap plus "
                  f"{HOST_MARGIN_MIB} MiB margin; a host short of memory could kill the container below its cap")
        gates[bf.MEMORY] = bf.GateResult(bf.MEMORY, bf.ERROR, reason, {"host_available_mib": available})
        gates[bf.OFFLINE] = bf.GateResult(bf.OFFLINE, bf.ERROR, reason, {"host_available_mib": available})
    else:
        logger.info("%s: x86 run, %d MiB cap, %s chunks in memory", profile.name, settings.budget_mib,
                    f"{settings.index_chunks:,}")
        container = run_fn(x86, settings.timeout_s)
        x86_stats, x86_vectors = read_probe(x86.out_dir)
        gates[bf.MEMORY] = bf.judge_memory(container, x86_stats, settings.budget_mib)
        gates[bf.OFFLINE] = bf.judge_offline(container, x86_stats)
        if not _finished(container, x86_stats):
            x86_vectors = None  # an unfinished run's vectors are never a reference
    reference, reference_vectors = (x86_stats, x86_vectors) if x86_vectors else (None, None)
    measure = None

    if gates[bf.MEMORY].status == bf.FAIL:
        cap, why = plan_measure_cap(settings.budget_mib, settings.measure_cap_mib, available_fn())
        if cap is None:
            measure = {"status": "skipped", "reason": why}
        else:
            logger.info("%s: memory gate failed at %d MiB; re-run at %d MiB to measure its need", profile.name,
                        settings.budget_mib, cap)
            spec = replace(x86, name=f"{x86.name}-measure", out_dir=os.path.join(model_out, "x86-measure"),
                           memory_mib=cap)
            container = run_fn(spec, settings.timeout_s)
            stats, vectors = read_probe(spec.out_dir)
            judged = bf.judge_memory(container, stats, cap)
            if judged.status == bf.PASS:
                measure = {"status": "completed", "cap_mib": cap, "peak_rss_mib": judged.evidence["peak_rss_mib"]}
                if _finished(container, stats) and vectors:
                    reference, reference_vectors = stats, vectors
            elif judged.status == bf.FAIL:
                measure = {"status": "out of memory", "cap_mib": cap, "reason": f"needs more than {cap} MiB"}
            else:
                measure = {"status": "error", "cap_mib": cap, "reason": judged.reason}
            if gates[bf.OFFLINE].status == bf.ERROR:
                offline = bf.judge_offline(container, stats)
                if offline.status != bf.ERROR:
                    offline.reason += f" (decided by the re-run at {cap} MiB; the capped run was killed)"
                    offline.evidence["run"] = "x86-measure"
                    gates[bf.OFFLINE] = offline

    arm = RunSpec(name=f"boxfit-{run_id}-{profile.name}-arm64", image=images.arm64, platform="linux/arm64",
                  python="python", model_dir=model_dir, probe_file=probe_file,
                  questions_file=os.path.join(run_dir, "questions-arm64.json"), out_dir=os.path.join(model_out, "arm64"),
                  probe_args=tuple(probe_args_for(profile, "arm64", 0, settings.threads)), cpus=settings.cpus,
                  qemu_cpu=settings.qemu_cpu, user=user)
    logger.info("%s: arm64 run under qemu as %s", profile.name, settings.qemu_cpu)
    container = run_fn(arm, settings.timeout_s)
    arm_stats, arm_vectors = read_probe(arm.out_dir)
    gates[bf.ARM64] = bf.judge_arm(container, arm_stats, arm_vectors, reference, reference_vectors)
    token_source = next((stats for stats in (x86_stats, reference) if stats and stats.get("tokens")), None)
    gates[bf.NEPALI] = bf.judge_nepali(settings.nepali, token_source)

    ordered = [gates[name] for name in bf.GATES]
    cost_source = reference or {}
    for gate in ordered:
        logger.info("%s: %-7s %-7s %s", profile.name, gate.gate, gate.status, gate.reason)
    return {"name": profile.name, "repo": profile.repo, "revision": profile.revision, "license": profile.license,
            "runtime": profile.runtime, "dims": profile.dims,
            "disk_mb": model_disk_mb(profile, model_dir) if all(
                os.path.exists(os.path.join(model_dir, name)) for name in profile.files) else None,
            "gates": [gate.to_dict() for gate in ordered], "verdict": bf.verdict(ordered),
            "cost": {"load_s": cost_source.get("load_s"), "latency_ms": cost_source.get("latency_ms"),
                     "from": "x86" if reference is x86_stats else "x86-measure"} if reference else None,
            "measure": measure}


def find_qemu_aarch64(binfmt_dir: str = BINFMT_DIR) -> str | None:
    """The interpreter of an enabled binfmt_misc entry for qemu-aarch64, or None.

    The entry's name depends on who registered it (Docker's binfmt installer: "aarch64"; Debian's
    qemu-user-static: "qemu-aarch64"), so every entry is read and matched by its interpreter.
    """
    try:
        names = sorted(os.listdir(binfmt_dir))
    except OSError:
        return None
    for name in names:
        if name in ("register", "status"):
            continue
        try:
            with open(os.path.join(binfmt_dir, name), encoding="ascii", errors="replace") as handle:
                lines = handle.read().splitlines()
        except OSError:
            continue
        interpreter = next((line.split(None, 1)[1] for line in lines if line.startswith("interpreter ")), "")
        if lines and lines[0].strip() == "enabled" and "qemu-aarch64" in os.path.basename(interpreter):
            return interpreter
    return None


def preflight(images: Images, needs_torch: bool, runner=subprocess.run, binfmt_dir: str = BINFMT_DIR) -> dict:
    """Checks Docker, the images (present locally, right architecture) and qemu before anything runs.

    Returns:
        {"docker": server version, "images": {role: {"tag", "id", "arch", "size_mb"}}, "qemu": interpreter}.

    Raises:
        SetupError: with what is wrong and how to fix it.
    """
    try:
        version = runner(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True,
                         timeout=DOCKER_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SetupError(f"Docker is not usable: {error}") from error
    if version.returncode != 0:
        raise SetupError("the Docker daemon is not reachable (is Docker running?)")
    wanted = {"x86": (images.x86, "amd64"), "arm64": (images.arm64, "arm64")}
    if needs_torch:
        wanted["torch"] = (images.torch, "amd64")
    found = {}
    for role, (tag, arch) in wanted.items():
        result = runner(["docker", "image", "inspect", tag], capture_output=True, timeout=DOCKER_TIMEOUT_S)
        if result.returncode != 0:
            raise SetupError(f"image {tag!r} ({role}) is not on this machine. The run never pulls; build or load it "
                             f"first, or pass --image-{role}")
        entry = json.loads(result.stdout)[0]
        if entry.get("Architecture") != arch:
            raise SetupError(f"image {tag!r} ({role}) is {entry.get('Architecture')}, not {arch}")
        found[role] = {"tag": tag, "id": entry["Id"], "arch": arch, "size_mb": round(entry.get("Size", 0) / 1e6)}
    qemu = find_qemu_aarch64(binfmt_dir)
    if qemu is None:
        raise SetupError(f"no enabled qemu-aarch64 entry in {binfmt_dir}; register qemu user emulation (such as "
                         "docker run --privileged --rm tonistiigi/binfmt --install arm64, a download: ask first)")
    return {"docker": version.stdout.decode().strip(), "images": found, "qemu": qemu}


def _refuse(message: str):
    print(f"box_fit: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the Box-fit gates (license, offline, memory, ARM64, Nepali) "
                                                 "for embedding models. See docs/box-fit.md.")
    parser.add_argument("--models", nargs="+", choices=sorted(PROFILES), help="models to test")
    parser.add_argument("--models-dir", default=os.getenv("SEARCH_MODELS_DIR"),
                        help="folder with one folder per model (default: SEARCH_MODELS_DIR)")
    parser.add_argument("--questions", nargs="+",
                        help="question CSVs with columns id, lang (en/ne), query, such as the golden set")
    parser.add_argument("--out", default=os.path.join("data", "eval-runs"),
                        help="folder for results; a new folder is made inside it per run (default data/eval-runs)")
    parser.add_argument("--budget", default=DEFAULT_BUDGET, help=f"AI memory budget (default {DEFAULT_BUDGET})")
    parser.add_argument("--budget-source", default=DEFAULT_BUDGET_SOURCE, help="where the budget comes from")
    parser.add_argument("--nepali", choices=(bf.OFF, bf.REPORT, bf.GATE), default=bf.REPORT,
                        help="Nepali tokenizer check: off, report (measured, not counted; default) or gate")
    parser.add_argument("--index-chunks", type=int, default=DEFAULT_INDEX_CHUNKS,
                        help=f"chunks in the synthetic index (default {DEFAULT_INDEX_CHUNKS:,}; 0 for none)")
    parser.add_argument("--cpus", type=int, default=4, help="CPUs per container (default 4, as the Box)")
    parser.add_argument("--threads", type=int, default=4, help="model runtime threads (default 4, as search)")
    parser.add_argument("--arm-max-questions", type=int, default=0,
                        help="arm64: the first N questions per language only (default 0: all)")
    parser.add_argument("--measure-cap", default=DEFAULT_MEASURE_CAP,
                        help=f"cap of the re-run after an out-of-memory kill (default {DEFAULT_MEASURE_CAP}; 0: none)")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="seconds per container")
    parser.add_argument("--image-x86", default=DEFAULT_IMAGES["x86"])
    parser.add_argument("--image-arm64", default=DEFAULT_IMAGES["arm64"])
    parser.add_argument("--image-torch", default=DEFAULT_IMAGES["torch"])
    parser.add_argument("--torch-python", default=DEFAULT_TORCH_PYTHON)
    parser.add_argument("--doc", help="also write the report to this path (such as docs/experiments/<date>-...md)")
    parser.add_argument("--owner", default="", help="owner named in the report")
    parser.add_argument("--from-runs", nargs="+", metavar="RUN_DIR",
                        help="run nothing: combine these finished runs (their run.json) into one report at --doc")
    return parser.parse_args(argv)


def settings_from(args: argparse.Namespace) -> Settings:
    """Checks the arguments and returns the run's settings. Exits with code 2 on a bad value."""
    try:
        budget = bf.parse_mib(args.budget)
        measure = 0 if args.measure_cap.strip() == "0" else bf.parse_mib(args.measure_cap)
    except ValueError as error:
        _refuse(str(error))
    if args.index_chunks != 0 and args.index_chunks < MIN_INDEX_CHUNKS:
        _refuse(f"--index-chunks must be 0 or at least {MIN_INDEX_CHUNKS}")
    if args.cpus < 1 or args.threads < 1 or args.timeout < 1:
        _refuse("--cpus, --threads and --timeout must be at least 1")
    if args.arm_max_questions < 0:
        _refuse("--arm-max-questions must be 0 (all) or more")
    if measure and measure <= budget:
        _refuse(f"--measure-cap {measure} MiB must be above the budget {budget} MiB (or 0)")
    return Settings(budget_mib=budget, budget_source=args.budget_source, nepali=args.nepali,
                    index_chunks=args.index_chunks, cpus=args.cpus, threads=args.threads, timeout_s=args.timeout,
                    arm_max_questions=args.arm_max_questions, measure_cap_mib=measure, qemu_cpu=bf.QEMU_CPU)


# The files whose code decides a result. Their combined hash identifies the tool's version even when the run was
# made from uncommitted code, so runs from different versions are never combined into one report.
TOOL_FILES = tuple(os.path.join(REPO_ROOT, "appai", *parts) for parts in (
    ("cli", "box_fit.py"), ("common", "box_fit.py"), ("common", "box_fit_probe.py"),
    ("common", "embedding_profiles.py")))


def tool_fingerprint(paths: tuple[str, ...] | list[str] = TOOL_FILES) -> str:
    """SHA-256 over the tool's files, in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as handle:
            digest.update(hashlib.sha256(handle.read()).digest())
    return digest.hexdigest()


PER_MODEL = bf.PER_MODEL
# Settings that must be equal for runs to share one report. arm_max_questions and timeout_s may differ: emulated
# arm64 runs of large models need a subset and more time, and the ARM64 table shows each model's question count.
COMPARABLE_SETTINGS = ("budget_mib", "budget_source", "nepali", "index_chunks", "cpus", "threads", "measure_cap_mib",
                       "qemu_cpu")


def merge_records(records: list[dict]) -> dict:
    """Combines run records (one per model, say) into one record for one report.

    Runs are combined only if they are comparable: same commit, same comparable settings, same question files and
    the same image for each role. Each model keeps its run id; artifact paths are prefixed with it.

    Raises:
        ValueError: no records, a model in two runs, or runs that differ in any of the above.
    """
    if not records:
        raise ValueError("no run records to combine")
    first = records[0]
    seen = set()
    for current in records:
        where = f"run {current['run_id']} vs {first['run_id']}"
        if current["code"]["commit"] != first["code"]["commit"]:
            raise ValueError(f"{where}: different commits ({current['code']['commit'][:12]})")
        if current["code"].get("tool_sha256") != first["code"].get("tool_sha256"):
            raise ValueError(f"{where}: made with different versions of the Box-fit code (tool_sha256)")
        for key in COMPARABLE_SETTINGS:
            if current["settings"][key] != first["settings"][key]:
                raise ValueError(f"{where}: {key} differs ({current['settings'][key]} vs {first['settings'][key]})")
        if [item["sha256"] for item in current["questions"]["files"]] != \
                [item["sha256"] for item in first["questions"]["files"]]:
            raise ValueError(f"{where}: different question files")
        for role, image in current["images"].items():
            other = next((run["images"][role] for run in records if role in run["images"]), image)
            if image["id"] != other["id"]:
                raise ValueError(f"{where}: different {role} images ({image['id'][:19]} vs {other['id'][:19]})")
        for model in current["models"]:
            if model["name"] in seen:
                raise ValueError(f"{where}: model {model['name']} is in two runs")
            seen.add(model["name"])
    merged = json.loads(json.dumps(first))  # a deep copy
    settings = merged["settings"]
    for key in ("arm_max_questions", "timeout_s"):
        if len({run["settings"][key] for run in records}) > 1:
            settings[key] = PER_MODEL
    merged.update({"run_id": " + ".join(run["run_id"] for run in records),
                   "run_dir": ", ".join(run.get("run_dir") or run["run_id"] for run in records),
                   "date": " to ".join(sorted({run["date"] for run in records})),
                   "command": "\n".join(run["command"] for run in records),
                   "images": {role: image for run in records for role, image in run["images"].items()},
                   "models": [{**model, "run_id": run["run_id"]} for run in records for model in run["models"]],
                   "artifacts": [{**item, "path": f"{run['run_id']}/{item['path']}"} for run in records
                                 for item in run.get("artifacts", [])]})
    merged["code"]["dirty"] = any(run["code"].get("dirty") for run in records)
    return merged


def _write_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)


def _sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _git(*args: str) -> str:
    result = subprocess.run(["git", "-C", REPO_ROOT, *args], capture_output=True, text=True, timeout=30)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _host() -> dict:
    cpu = "unknown"
    with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    with open("/proc/meminfo", encoding="ascii") as handle:
        total = next(int(line.split()[1]) // 1024 for line in handle if line.startswith("MemTotal:"))
    return {"cpu": cpu, "cpus": os.cpu_count(), "mem_total_mib": total, "kernel": platform.release()}


def _shown_path(path: str) -> str:
    """A path for the report: relative to the repository if inside it, else only its file name."""
    absolute = os.path.abspath(path)
    if absolute.startswith(REPO_ROOT + os.sep):
        return os.path.relpath(absolute, REPO_ROOT)
    return f"<{os.path.basename(absolute)}>"


def reproduce_command(args: argparse.Namespace, settings: Settings) -> str:
    """The command that repeats this run, with local folders named by role (no personal paths)."""
    parts = ["python3", "-m", "appai.cli.box_fit", "--models", *args.models, "--models-dir", "<models folder>",
             "--questions", *(_shown_path(path) for path in args.questions), "--budget", f"{settings.budget_mib}m",
             "--nepali", settings.nepali, "--index-chunks", str(settings.index_chunks), "--cpus", str(settings.cpus),
             "--arm-max-questions", str(settings.arm_max_questions), "--image-x86", args.image_x86,
             "--image-arm64", args.image_arm64]
    if any(PROFILES[name].runtime != ONNX for name in args.models):
        parts += ["--image-torch", args.image_torch]
    return " ".join(part if part.startswith("<") else shlex.quote(part) for part in parts)


def report_from_runs(args: argparse.Namespace) -> int:
    """Writes one report at --doc from finished runs (no container runs). Returns the exit code."""
    if not args.doc or args.models or args.questions:
        _refuse("--from-runs needs --doc and takes no --models or --questions")
    records = []
    try:
        for folder in args.from_runs:
            with open(os.path.join(folder, "run.json"), encoding="utf-8") as handle:
                records.append(json.load(handle))
        merged = merge_records(records)
    except (OSError, ValueError, KeyError) as error:
        _refuse(f"cannot combine the runs: {error!r}")
    if args.owner:
        merged["owner"] = args.owner
    os.makedirs(os.path.dirname(os.path.abspath(args.doc)), exist_ok=True)
    with open(args.doc, "w", encoding="utf-8") as handle:
        handle.write(bf.render_report(merged))
    models = merged["models"]
    fits = sum(model["verdict"] == "fits" for model in models)
    logger.info("report from %d runs written to %s: %d of %d fit", len(records), args.doc, fits, len(models))
    return 0 if fits == len(models) else 1


def main(argv: list[str] | None = None) -> int:
    """Runs the gates for every model. Returns the exit code (see the module docstring)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.from_runs:
        return report_from_runs(args)
    if not args.models or not args.questions:
        _refuse("--models and --questions are required (or --from-runs to combine finished runs)")
    settings = settings_from(args)
    started = time.monotonic()
    if not args.models_dir or not os.path.isdir(args.models_dir):
        _refuse("--models-dir (or SEARCH_MODELS_DIR) must name the folder with one folder per model")
    try:
        questions = bf.load_questions(args.questions)
        for name in args.models:
            logger.info("%s: checking the pinned files (sha256)", name)
            verify_model(PROFILES[name], os.path.join(args.models_dir, name))
        images = Images(args.image_x86, args.image_arm64, args.image_torch, args.torch_python)
        found = preflight(images, any(PROFILES[name].runtime != ONNX for name in args.models))
    except (ValueError, OSError, SetupError) as error:
        _refuse(str(error))

    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y-%m-%d_%H%M%S}_box-fit"
    run_dir = os.path.abspath(os.path.join(args.out, run_id))  # bind mounts need absolute paths
    os.makedirs(run_dir)
    arm_questions = bf.select_questions(questions, settings.arm_max_questions)
    _write_json(os.path.join(run_dir, "questions.json"), questions)
    _write_json(os.path.join(run_dir, "questions-arm64.json"), arm_questions)
    user = f"{os.getuid()}:{os.getgid()}"
    logger.info("run %s: %d models, %d questions (%d on arm64), budget %d MiB", run_id, len(args.models),
                len(questions), len(arm_questions), settings.budget_mib)

    models_dir = os.path.abspath(args.models_dir)
    models = [evaluate_model(PROFILES[name], os.path.join(models_dir, name), run_id, run_dir, settings, images,
                             run_container, host_available_mib, PROBE_FILE, user) for name in args.models]

    counts = {lang: sum(question["lang"] == lang for question in questions) for lang in bf.LANGS}
    record = {"run_id": run_id, "run_dir": _shown_path(run_dir), "date": f"{now:%Y-%m-%d}", "owner": args.owner,
              "code": {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                       # Any change under appai/, new files included: the tool and the code it tests live there.
                       "dirty": bool(_git("status", "--porcelain", "--", "appai")),
                       "tool_sha256": tool_fingerprint()},
              "host": _host(), "docker": found["docker"], "images": found["images"],
              "settings": {**settings.__dict__}, "command": reproduce_command(args, settings),
              "questions": {"files": [{"name": _shown_path(path), "sha256": _sha256(path),
                                       "rows": len(bf.load_questions([path]))}
                                      for path in args.questions], "counts": counts},
              "models": models}
    artifacts = []
    for folder, _, files in sorted(os.walk(run_dir)):
        for name in sorted(files):
            path = os.path.join(folder, name)
            artifacts.append({"path": os.path.relpath(path, run_dir), "sha256": _sha256(path),
                              "bytes": os.path.getsize(path)})
    record["artifacts"] = artifacts
    _write_json(os.path.join(run_dir, "run.json"), record)
    report = bf.render_report(record)
    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as handle:
        handle.write(report)
    if args.doc:
        os.makedirs(os.path.dirname(os.path.abspath(args.doc)), exist_ok=True)
        with open(args.doc, "w", encoding="utf-8") as handle:
            handle.write(report)
    with open(os.path.join(run_dir, "checksums.sha256"), "w", encoding="utf-8") as handle:
        for folder, _, files in sorted(os.walk(run_dir)):
            for name in sorted(files):
                if name != "checksums.sha256":
                    path = os.path.join(folder, name)
                    handle.write(f"{_sha256(path)}  {os.path.relpath(path, run_dir)}\n")

    fits = sum(model["verdict"] == "fits" for model in models)
    logger.info("run %s done in %.0f s: %d of %d fit; %s", run_id, time.monotonic() - started, fits, len(models),
                "; ".join(f"{model['name']}: {model['verdict']}" for model in models))
    return 0 if fits == len(models) else 1


if __name__ == "__main__":
    sys.exit(main())
