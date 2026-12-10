"""Box-fit gates: decide from measured runs whether an embedding model can run on a Looma Box.

What: the pass/fail rules of the five Box-fit gates (license, offline, memory, arm64, Nepali), the verdict, the
question loader, and the Markdown report the run writes. Every judge takes what a run measured (the probe's result
and docker's record of the container) and returns a GateResult: pass, fail, or error. Error means "could not
decide" and never counts as a pass.
Why: the Looma Box (Odroid C4: 4x Cortex-A55, 4 GB RAM shared with MongoDB, Apache and the OS, no internet) can only
take a model that fits all of these. A weighted score could hide a model that is good in English but cannot run on
the Box, so a gate failure rejects the model outright (.claude/rules/test-records-and-comparisons.md).
How: imported by appai/cli/box_fit.py, which runs the containers. The probe (appai/common/box_fit_probe.py) writes
the results these judges read. No command of its own. Docs: docs/box-fit.md.
Inputs: probe results (dicts, PROBE_SCHEMA), container states (dicts), question CSV files.
Outputs: GateResult objects, a verdict string, the report text.
Side effects: load_questions() reads files. Nothing else touches files, Docker or the network. Standard library only,
so it runs on a host with no numpy.
"""

import csv
import math
from dataclasses import asdict, dataclass, field

PROBE_SCHEMA = "looma.box-fit-probe/1"

# Gate outcomes. ERROR is "the run could not decide": it blocks a "fits" verdict, like a failure, but is named apart
# so a broken harness is never mistaken for a model that does not fit.
PASS, FAIL, ERROR, SKIPPED = "pass", "fail", "error", "skipped"
LICENSE, OFFLINE, MEMORY, ARM64, NEPALI = "license", "offline", "memory", "arm64", "nepali"
GATES = (LICENSE, OFFLINE, MEMORY, ARM64, NEPALI)
OFF, REPORT, GATE = "off", "report", "gate"  # Nepali modes: not run, measured only, or a real gate
PER_MODEL = "per model"  # a setting that differs between the runs one report combines
LANGS = ("en", "ne")
MIB = 2**20

# Licenses that allow copying the model onto every Box. Each needs its notice shipped with the copies; that is
# reported as an action, not a failure (the user's call, 2026-12-04).
REDISTRIBUTABLE_LICENSES = frozenset({"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"})
# ARM64: a query vector on the Box must equal the x86 one that built the index. fp32 differs only by float rounding
# (min cosine 1.000000000, 2026-12-04); int8 drops to 0.994 and changes results, which is what this threshold catches.
ARM_MIN_COSINE = 0.999
# The emulated CPU must be the Box's. qemu's default "max" CPU has SVE2/i8mm/bf16, which the Cortex-A55 lacks, and
# onnxruntime picks different int8 kernels on it (cosine 0.963 between the two, measured 2026-12-04).
BOX_CPU_PART = "0xd05"  # Cortex-A55 (Amlogic S905X3 in the Odroid C4)
BOX_CPU_REQUIRED = frozenset({"asimd", "asimddp"})
BOX_CPU_ABSENT = frozenset({"sve", "sve2", "i8mm", "bf16"})
QEMU_CPU = "cortex-a55"
# Memory: less headroom than this is reported as an action. The cap already includes the full-library index.
THIN_HEADROOM = 0.10  # share of the budget
SIGKILL_EXIT = 137  # 128 + 9: what docker reports for a container killed by SIGKILL
MIN_BUDGET_MIB = 256  # below this no embedding model loads; a smaller number is a typo
# Nepali (gate mode only). The unknown-token rate alone is weak: byte-level tokenizers never emit an unknown token.
# Tokens per word catches a tokenizer that shreds Devanagari (mpnet 4.10, the XLM-R family 1.95; 2026-12-04).
NEPALI_MAX_UNKNOWN_RATE = 0.01
NEPALI_MAX_TOKENS_PER_WORD = 2.5
# Errors that mean "the model tried to reach the network". Matched against the exception's type and message.
NETWORK_ERROR_MARKERS = ("LocalEntryNotFoundError", "OfflineModeIsEnabled", "ConnectionError", "NameResolutionError",
                         "MaxRetryError", "Network is unreachable", "Temporary failure in name resolution",
                         "couldn't connect", "cannot find the requested files", "Failed to resolve")
IMPORT_ERRORS = ("ModuleNotFoundError", "ImportError")


@dataclass
class GateResult:
    """The outcome of one gate for one model.

    Attributes:
        gate: one of GATES.
        status: PASS, FAIL, ERROR or SKIPPED.
        reason: one sentence a reviewer can check against the evidence.
        evidence: the measured values behind the status.
        actions: follow-ups that do not change the status (such as "ship the license text").
        counts: False when the gate is measured but does not decide the verdict (Nepali in report mode).
    """

    gate: str
    status: str
    reason: str
    evidence: dict = field(default_factory=dict)
    actions: list[str] = field(default_factory=list)
    counts: bool = True

    def to_dict(self) -> dict:
        """The result as plain JSON-safe values."""
        return asdict(self)


def parse_mib(text: str) -> int:
    """Reads a memory size such as "1g", "1.5g", "768m" or "1536" (MiB).

    Raises:
        ValueError: not a size, or under MIN_BUDGET_MIB.
    """
    value = text.strip().lower()
    scale = 1
    if value.endswith("g"):
        value, scale = value[:-1], 1024
    elif value.endswith("m"):
        value = value[:-1]
    try:
        mib = float(value) * scale
    except ValueError:
        raise ValueError(f"{text!r} is not a memory size (use 1g, 1536m or 1536)") from None
    if not math.isfinite(mib) or mib < MIN_BUDGET_MIB:
        raise ValueError(f"{text!r} is under {MIN_BUDGET_MIB} MiB; no embedding model fits in that")
    return int(mib)


def card_license(card_text: str | None) -> str | None:
    """The `license:` value of a model card's YAML front matter, lower-cased, or None."""
    if not card_text:
        return None
    lines = card_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            return None
        key, _, value = line.partition(":")
        if key.strip() == "license" and value.strip():
            return value.strip().strip("'\"").lower()
    return None


def check_license(profile_license: str, card_text: str | None, notice_found: bool) -> GateResult:
    """License gate: the model may be copied onto every Box.

    Args:
        profile_license: the license pinned in the model's Profile.
        card_text: the model folder's README.md (model card), or None when the folder has none.
        notice_found: whether the folder holds the license text (a LICENSE or NOTICE file).

    Returns:
        FAIL for a license not in REDISTRIBUTABLE_LICENSES or a card that names another license; PASS otherwise, with
        actions for a missing card or missing license text.
    """
    license_id = profile_license.strip().lower()
    card = card_license(card_text)
    evidence = {"profile_license": license_id, "card_license": card, "card_found": card_text is not None,
                "notice_found": notice_found}
    if license_id not in REDISTRIBUTABLE_LICENSES:
        return GateResult(LICENSE, FAIL, f"license {license_id!r} is not on the redistribution list "
                                         f"({', '.join(sorted(REDISTRIBUTABLE_LICENSES))})", evidence)
    if card is not None and card != license_id:
        return GateResult(LICENSE, FAIL, f"the profile says {license_id} but the model card says {card}", evidence)
    actions = []
    if card_text is None:
        actions.append("bundle the model card (README.md): the folder has none, so the license is only in the profile")
    if not notice_found:
        actions.append(f"ship the {license_id} license text with the model: {license_id} requires the notice in "
                       "every copy, and the folder has no LICENSE or NOTICE file")
    source = "model card and profile agree" if card else "profile only (no license in a model card)"
    return GateResult(LICENSE, PASS, f"{license_id} allows redistribution; {source}", evidence, actions)


def _last_phase(probe: dict | None) -> str:
    phases = (probe or {}).get("phases") or []
    return phases[-1]["phase"] if phases else "none"


def _error_text(probe: dict | None) -> str:
    error = (probe or {}).get("error") or {}
    return f"{error.get('type', '')}: {error.get('message', '')}".strip(": ")


def _is_network_error(probe: dict | None) -> bool:
    text = _error_text(probe)
    return bool(text) and any(marker in text for marker in NETWORK_ERROR_MARKERS)


def _killed(container: dict) -> bool:
    return bool(container.get("oom_killed")) or container.get("exit_code") == SIGKILL_EXIT


def _finished(container: dict, probe: dict | None) -> bool:
    return bool(probe and probe.get("completed")) and container.get("exit_code") == 0 and not _killed(container)


def judge_offline(container: dict, probe: dict | None) -> GateResult:
    """Offline gate: the model loads and answers queries with no network at all.

    The run counts only if it was really isolated: docker says network "none", the container saw only the loopback
    interface, and a connection attempt failed. Without that proof the result is ERROR, never PASS.

    Args:
        container: docker's record of the run (network_mode, exit_code, oom_killed, timed_out).
        probe: the probe's result, or None when it wrote none.
    """
    network = (probe or {}).get("network") or {}
    evidence = {"network_mode": container.get("network_mode"), "interfaces": network.get("interfaces"),
                "connect": network.get("connect"), "exit_code": container.get("exit_code")}
    if container.get("network_mode") != "none":
        return GateResult(OFFLINE, ERROR, f"the container's network was {container.get('network_mode')!r}, not "
                                          "'none', so the run proves nothing about offline use", evidence)
    if probe is None:
        return GateResult(OFFLINE, ERROR, f"the probe wrote no result (exit code {container.get('exit_code')}); "
                                          "see log.txt", evidence)
    if network.get("interfaces") != ["lo"] or network.get("connect") is None:
        return GateResult(OFFLINE, ERROR, "the container could reach a network (interfaces "
                                          f"{network.get('interfaces')}, connect {network.get('connect')!r})", evidence)
    if _is_network_error(probe):
        return GateResult(OFFLINE, FAIL, f"the model tried to use the network: {_error_text(probe)[:200]}", evidence)
    if container.get("timed_out"):
        return GateResult(OFFLINE, ERROR, "the run timed out before it finished", evidence)
    if _killed(container):
        return GateResult(OFFLINE, ERROR, f"the run was killed after step '{_last_phase(probe)}' before it "
                                          "finished, so offline use is not proven by this run", evidence)
    if not _finished(container, probe):
        return GateResult(OFFLINE, ERROR, f"the run stopped with an error that is not a network error: "
                                          f"{_error_text(probe)[:200] or 'exit code ' + str(container.get('exit_code'))}",
                          evidence)
    return GateResult(OFFLINE, PASS, "loaded the model and answered every question with no network "
                                     "(only the loopback interface; a connection attempt failed)", evidence)


def _cap_applied(probe: dict, budget_mib: int) -> tuple[bool, str]:
    cgroup = probe.get("cgroup") or {}
    limit, swap = cgroup.get("memory.max"), cgroup.get("memory.swap.max")
    if limit != budget_mib * MIB:
        return False, f"the container's memory.max was {limit!r}, not {budget_mib} MiB"
    if swap != 0:
        return False, f"the container's memory.swap.max was {swap!r}, not 0, so it could swap instead of failing"
    return True, ""


def judge_memory(container: dict, probe: dict | None, budget_mib: int) -> GateResult:
    """Memory gate: the model and a full-library index run inside the AI budget without being killed.

    The container runs with --memory = --memory-swap = the budget, so it cannot swap. The kernel then kills it if
    what it needs exceeds the budget (page cache is reclaimed first, so only real need counts). The probe reads the
    container's own limits back; a cap that was not applied makes the result ERROR, not PASS.

    Args:
        container: docker's record of the run.
        probe: the probe's result, or None when it wrote none.
        budget_mib: the AI memory budget the run was capped at.
    """
    if probe is None:
        return GateResult(MEMORY, ERROR, f"the probe wrote no result (exit code {container.get('exit_code')}); "
                                         "see log.txt", {"budget_mib": budget_mib})
    phases = probe.get("phases") or []
    peaks = [phase["hwm_mib"] for phase in phases if isinstance(phase.get("hwm_mib"), (int, float))]
    cgroup_peaks = [phase["cgroup_peak_mib"] for phase in phases
                    if isinstance(phase.get("cgroup_peak_mib"), (int, float))]
    evidence = {"budget_mib": budget_mib, "peak_rss_mib": max(peaks, default=None),
                "cgroup_peak_mib": max(cgroup_peaks, default=None), "last_phase": _last_phase(probe),
                "oom_killed": container.get("oom_killed"), "exit_code": container.get("exit_code")}
    applied, problem = _cap_applied(probe, budget_mib)
    if not applied:
        return GateResult(MEMORY, ERROR, problem, evidence)
    if container.get("timed_out"):
        return GateResult(MEMORY, ERROR, "the run timed out before it finished", evidence)
    if container.get("oom_killed"):
        return GateResult(MEMORY, FAIL, f"killed for lack of memory under the {budget_mib} MiB cap; last finished "
                                        f"step: '{evidence['last_phase']}'", evidence)
    if container.get("exit_code") == SIGKILL_EXIT:
        return GateResult(MEMORY, FAIL, f"killed by SIGKILL (exit {SIGKILL_EXIT}) after step "
                                        f"'{evidence['last_phase']}' although docker's OOM flag is false; under a "
                                        "memory cap that is treated as out of memory", evidence)
    if "MemoryError" in ((probe.get("error") or {}).get("type") or ""):
        return GateResult(MEMORY, FAIL, f"Python ran out of memory under the {budget_mib} MiB cap during the step "
                                        f"after '{evidence['last_phase']}'", evidence)
    if not _finished(container, probe):
        return GateResult(MEMORY, ERROR, "the run stopped with an error that is not about memory: "
                                         f"{_error_text(probe)[:200] or 'exit code ' + str(container.get('exit_code'))}",
                          evidence)
    peak = evidence["peak_rss_mib"]
    evidence["steady_rss_mib"] = phases[-1].get("rss_mib") if phases else None
    anon = [phase["rss_anon_mib"] for phase in phases if isinstance(phase.get("rss_anon_mib"), (int, float))]
    evidence["peak_anon_mib"] = max(anon, default=None)
    evidence["headroom_mib"] = round(budget_mib - peak, 1) if peak is not None else None
    if peak is not None and peak > budget_mib:
        # The cap only counts pages charged to this container. Pages of shared files (libraries, model files) that
        # another container read first are charged to that one, so a process can hold more than its cap. On a Box
        # nothing else pays for them, so the process's own peak must fit too.
        elsewhere = round(peak - (evidence["cgroup_peak_mib"] or 0), 1)
        return GateResult(MEMORY, FAIL, f"the process peaked at {peak} MiB, over the {budget_mib} MiB budget; it "
                                        f"was not killed only because {elsewhere} MiB of its pages were charged to "
                                        "another container (shared files)", evidence)
    actions = []
    if peak is not None and budget_mib - peak < THIN_HEADROOM * budget_mib:
        actions.append(f"headroom is thin: {evidence['headroom_mib']} MiB, under {THIN_HEADROOM:.0%} of the "
                       f"{budget_mib} MiB budget")
    return GateResult(MEMORY, PASS, f"finished under the {budget_mib} MiB cap with no swap; peak process memory "
                                    f"{peak} MiB", evidence, actions)


def cpu_matches_box(cpu: dict) -> tuple[bool, str]:
    """Whether an emulated CPU is the Box's Cortex-A55: its part number and feature set.

    Returns:
        (True, "") or (False, the reason).
    """
    features = set(cpu.get("features") or [])
    extra = sorted(features & BOX_CPU_ABSENT)
    missing = sorted(BOX_CPU_REQUIRED - features)
    problems = []
    if cpu.get("part") != BOX_CPU_PART:
        problems.append(f"CPU part {cpu.get('part')!r} is not the Cortex-A55's {BOX_CPU_PART}")
    if extra:
        problems.append(f"the CPU has {', '.join(extra)}, which the Cortex-A55 lacks")
    if missing:
        problems.append(f"the CPU lacks {', '.join(missing)}, which the Cortex-A55 has")
    return not problems, "; ".join(problems)


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors, computed with exact float sums.

    Raises:
        ValueError: the lengths differ or a vector has zero length.
    """
    if len(a) != len(b):
        raise ValueError(f"vector sizes differ: {len(a)} and {len(b)}")
    norm_a, norm_b = math.sqrt(math.fsum(x * x for x in a)), math.sqrt(math.fsum(y * y for y in b))
    if norm_a == 0 or norm_b == 0 or not (math.isfinite(norm_a) and math.isfinite(norm_b)):
        raise ValueError("a vector has zero or non-finite length")
    return math.fsum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def judge_arm(container: dict, arm_probe: dict | None, arm_vectors: dict | None, x86_probe: dict | None,
              x86_vectors: dict | None) -> GateResult:
    """ARM64 gate: the Box's CPU turns each question into the same vector as the x86 machine that built the index.

    Args:
        container: docker's record of the arm64 run.
        arm_probe: the arm64 probe's result, or None.
        arm_vectors: "lang:id" -> vector from the arm64 run, or None.
        x86_probe: the x86 probe's result (the reference), or None.
        x86_vectors: "lang:id" -> vector from the x86 run, or None.

    Returns:
        FAIL when the runtime is missing from the Box image or a vector drifts below ARM_MIN_COSINE; ERROR when the
        run cannot be trusted (wrong CPU, different runtime versions, no reference); PASS otherwise.
    """
    evidence = {"exit_code": container.get("exit_code")}
    if arm_probe is None:
        return GateResult(ARM64, ERROR, f"the arm64 probe wrote no result (exit code {container.get('exit_code')}); "
                                        "see log.txt", evidence)
    cpu = arm_probe.get("cpu") or {}
    evidence.update({"arch": arm_probe.get("arch"), "cpu_part": cpu.get("part"),
                     "cpu_features": " ".join(cpu.get("features") or [])})
    error_type = (arm_probe.get("error") or {}).get("type") or ""
    if not container.get("timed_out") and any(name in error_type for name in IMPORT_ERRORS):
        return GateResult(ARM64, FAIL, f"the model's runtime is not in the Box image: {_error_text(arm_probe)[:200]}",
                          evidence)
    if container.get("timed_out"):
        return GateResult(ARM64, ERROR, "the arm64 run timed out (emulation is slow; use --arm-max-questions)",
                          evidence)
    if _killed(container):
        return GateResult(ARM64, ERROR, f"the arm64 run was killed after step '{_last_phase(arm_probe)}'", evidence)
    if arm_probe.get("arch") != "aarch64":
        return GateResult(ARM64, ERROR, f"the run's machine was {arm_probe.get('arch')!r}, not aarch64", evidence)
    matches, why = cpu_matches_box(cpu)
    if not matches:
        return GateResult(ARM64, ERROR, f"the emulated CPU is not the Box's: {why}. Run qemu with "
                                        f"QEMU_CPU={QEMU_CPU}", evidence)
    if not _finished(container, arm_probe):
        return GateResult(ARM64, ERROR, f"the arm64 run stopped with an error: {_error_text(arm_probe)[:200] or 'exit code ' + str(container.get('exit_code'))}",
                          evidence)
    if x86_probe is None or not x86_vectors:
        return GateResult(ARM64, ERROR, "no x86 vectors to compare with (the x86 run did not finish)", evidence)
    arm_versions, x86_versions = arm_probe.get("versions") or {}, x86_probe.get("versions") or {}
    differ = sorted(name for name in set(arm_versions) | set(x86_versions)
                    if arm_versions.get(name) != x86_versions.get(name))
    if differ:
        return GateResult(ARM64, ERROR, "the two images have different runtime versions ("
                                        + ", ".join(f"{n} {x86_versions.get(n)} vs {arm_versions.get(n)}" for n in differ)
                                        + "), so a difference could come from the versions, not the CPU", evidence)
    if not arm_vectors:
        return GateResult(ARM64, ERROR, "the arm64 run returned no vectors", evidence)
    unknown = sorted(set(arm_vectors) - set(x86_vectors))
    if unknown:
        return GateResult(ARM64, ERROR, f"questions missing from the x86 run: {', '.join(unknown[:5])}", evidence)
    try:
        cosines = {key: cosine(arm_vectors[key], x86_vectors[key]) for key in sorted(arm_vectors)}
    except ValueError as error:
        return GateResult(ARM64, FAIL, f"an arm64 vector is unusable: {error}", evidence)
    worst = min(cosines, key=cosines.get)
    diff = max(abs(x - y) for key in cosines for x, y in zip(arm_vectors[key], x86_vectors[key]))
    identical = sum(arm_vectors[key] == x86_vectors[key] for key in cosines)
    evidence.update({"n": len(cosines), "min_cosine": round(cosines[worst], 9), "worst_question": worst,
                     "mean_cosine": round(math.fsum(cosines.values()) / len(cosines), 9),
                     "max_abs_diff": float(f"{diff:.3g}"), "bit_identical": f"{identical}/{len(cosines)}"})
    if cosines[worst] < ARM_MIN_COSINE:
        return GateResult(ARM64, FAIL, f"vectors differ from x86: min cosine {cosines[worst]:.6f} < "
                                       f"{ARM_MIN_COSINE} ({worst})", evidence)
    return GateResult(ARM64, PASS, f"all {len(cosines)} vectors match x86 on an emulated Cortex-A55 (min cosine "
                                   f"{cosines[worst]:.9f})", evidence)


def judge_nepali(mode: str, probe: dict | None) -> GateResult:
    """Nepali gate: the tokenizer keeps Devanagari words whole enough to be understood.

    Args:
        mode: OFF (not run), REPORT (measured, does not count) or GATE (counts toward the verdict).
        probe: the x86 probe's result, with token counts per language.
    """
    counts = mode == GATE
    if mode == OFF:
        return GateResult(NEPALI, SKIPPED, "not run (--nepali off)", counts=False)
    if probe is None:
        return GateResult(NEPALI, ERROR if counts else SKIPPED, "no tokens counted: the x86 run did not finish "
                                                                 "loading the model", counts=counts)
    tokens = probe.get("tokens") or {}
    nepali = tokens.get("ne") or {}
    if not nepali.get("tokens") or not nepali.get("words"):
        status = ERROR if counts else SKIPPED
        return GateResult(NEPALI, status, "no Nepali questions were tokenized (give a CSV with lang=ne rows)",
                          counts=counts)
    english = tokens.get("en") or {}
    evidence = {"ne_unknown": nepali.get("unknown", 0), "ne_tokens": nepali["tokens"],
                "ne_unknown_rate": round(nepali.get("unknown", 0) / nepali["tokens"], 4),
                "ne_tokens_per_word": round(nepali["tokens"] / nepali["words"], 3),
                "en_tokens_per_word": round(english["tokens"] / english["words"], 3) if english.get("words") else None}
    problems = []
    if evidence["ne_unknown_rate"] >= NEPALI_MAX_UNKNOWN_RATE:
        problems.append(f"unknown tokens {evidence['ne_unknown_rate']:.1%} >= {NEPALI_MAX_UNKNOWN_RATE:.0%}")
    if evidence["ne_tokens_per_word"] > NEPALI_MAX_TOKENS_PER_WORD:
        problems.append(f"{evidence['ne_tokens_per_word']} tokens per Nepali word > {NEPALI_MAX_TOKENS_PER_WORD}")
    if problems:
        return GateResult(NEPALI, FAIL, "; ".join(problems), evidence, counts=counts)
    return GateResult(NEPALI, PASS, f"{evidence['ne_unknown_rate']:.1%} unknown tokens, "
                                    f"{evidence['ne_tokens_per_word']} tokens per Nepali word", evidence, counts=counts)


def verdict(results: list[GateResult]) -> str:
    """"fits", "rejected: <gates>", "not decided: <gates>", or both, from the gates that count."""
    counted = [result for result in results if result.counts]
    failed = [result.gate for result in counted if result.status == FAIL]
    undecided = [result.gate for result in counted if result.status == ERROR]
    if failed and undecided:
        return f"rejected: {', '.join(failed)} (not decided: {', '.join(undecided)})"
    if failed:
        return f"rejected: {', '.join(failed)}"
    if undecided:
        return f"not decided: {', '.join(undecided)}"
    return "fits"


def load_questions(paths: list[str]) -> list[dict]:
    """Reads questions from golden-set CSV files (columns id, lang, query; others are ignored).

    Returns:
        [{"id", "lang", "query"}] in file order.

    Raises:
        ValueError: a missing column, a language other than en/ne, a blank query, a repeated (lang, id), or no rows,
            naming the file and line.
    """
    questions, seen = [], set()
    for path in paths:
        with open(path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = {"id", "lang", "query"} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: needs columns id, lang, query; missing {', '.join(sorted(missing))}")
            for row in reader:
                where = f"{path} line {reader.line_num}"
                lang, query_id, query = (row.get("lang") or "").strip(), (row.get("id") or "").strip(), \
                    (row.get("query") or "").strip()
                if lang not in LANGS:
                    raise ValueError(f"{where}: lang {lang!r} is not one of {', '.join(LANGS)}")
                if not query_id or not query:
                    raise ValueError(f"{where}: blank id or query")
                if (lang, query_id) in seen:
                    raise ValueError(f"{where}: question {lang}:{query_id} appears twice")
                seen.add((lang, query_id))
                questions.append({"id": query_id, "lang": lang, "query": query})
    if not questions:
        raise ValueError(f"no questions in {', '.join(paths)}")
    return questions


def select_questions(questions: list[dict], per_language: int) -> list[dict]:
    """The first `per_language` questions of each language, in file order (0 keeps all).

    Emulated arm64 runs of large models are slow; a subset that keeps both languages still compares like with like.
    """
    if per_language <= 0:
        return list(questions)
    kept, counts = [], {}
    for question in questions:
        if counts.get(question["lang"], 0) < per_language:
            counts[question["lang"]] = counts.get(question["lang"], 0) + 1
            kept.append(question)
    return kept


# ---------------------------------------------------------------------------------------------------------------------
# Report: the experiment record the run writes (report.md). It holds only what this run measured.

def _number(value, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _mib(value) -> str:
    """A size in MiB, or "n/a" (without a unit) when it was not measured."""
    return "n/a" if value is None else f"{_number(value)} MiB"


def _gate(model: dict, name: str) -> dict:
    return next((gate for gate in model["gates"] if gate["gate"] == name),
                {"gate": name, "status": SKIPPED, "reason": "not run", "evidence": {}, "actions": [], "counts": False})


def _cell(gate: dict) -> str:
    status, evidence = gate["status"], gate.get("evidence") or {}
    label = {PASS: "pass", FAIL: "**FAIL**", ERROR: "not decided", SKIPPED: "skipped"}[status]
    detail = ""
    if gate["gate"] == MEMORY and evidence.get("peak_rss_mib") is not None and status == PASS:
        detail = f" {_number(evidence['peak_rss_mib'])} MiB"
    elif gate["gate"] == MEMORY and status == FAIL:
        detail = " (OOM)" if evidence.get("oom_killed") else ""
    elif gate["gate"] == ARM64 and evidence.get("min_cosine") is not None:
        detail = f" cos {evidence['min_cosine']:.6f}"
    elif gate["gate"] == NEPALI and evidence.get("ne_tokens_per_word") is not None:
        detail = f" {evidence['ne_unknown_rate']:.1%} unk, {evidence['ne_tokens_per_word']} tok/word"
    elif gate["gate"] == LICENSE:
        detail = f" {evidence.get('profile_license', '')}"
    suffix = " (not counted)" if not gate.get("counts", True) and status != SKIPPED else ""
    return f"{label}{detail}{suffix}"


def render_report(run: dict) -> str:
    """The experiment record of one Box-fit run, in Markdown (docs/experiments format).

    Args:
        run: the run record the CLI writes to run.json (see appai/cli/box_fit.py, build_record()).

    Returns:
        The report text. It contains no local absolute paths: folders are named by role.
    """
    settings, code, host = run["settings"], run["code"], run["host"]
    models = run["models"]
    commit = code["commit"][:12]
    dirty = " (with uncommitted changes: rerun from a commit before relying on it)" if code.get("dirty") else ""
    if settings["arm_max_questions"] == PER_MODEL:
        arm_scope = "ARM questions per model: see the Questions column of the ARM64 table"
    elif not settings["arm_max_questions"]:
        arm_scope = "all questions"
    else:
        arm_scope = f"the first {settings['arm_max_questions']} questions per language"
    out = [
        "# Experiment: Can these embedding models run on a Looma Box? (Box-fit gates)",
        "",
        "For: developers and reviewers choosing an embedding model for the Looma Box. Covers the Box-fit gates "
        "(license, offline, memory, ARM64, Nepali) for the models below. Generated by `python -m appai.cli.box_fit` "
        "from this run's results only; to change it, change the tool or rerun it. How the gates work: "
        "[box-fit.md](../box-fit.md).",
        "",
        f"Last verified: {run['date']} at {commit}",
        "",
        "| | |", "|---|---|",
        f"| Date | {run['date']} |",
        "| Status | done |",
        f"| Owner | {run.get('owner') or 'not recorded'} |",
        "| Informs | no decision yet (a production choice needs an ADR) |",
        f"| Code | `{commit}` on `{code['branch']}`{dirty} |",
        f"| Run | `{run['run_id']}` |",
        "",
        f"- **What:** {', '.join(model['name'] for model in models)}, each pinned by revision and file hashes.",
        f"- **How:** each model in containers on the dev machine: x86 capped at {settings['budget_mib']} MiB with no "
        f"swap and no network, with a {settings['index_chunks']:,}-chunk index in memory; arm64 under qemu as a "
        f"{settings['qemu_cpu']}, compared vector by vector with x86.",
        "- **Why:** " + "; ".join(f"{model['name']}: {model['verdict']}" for model in models) + ".",
        "",
        "## 1. Question and hypothesis",
        "Can each model run on a Looma Box (Odroid C4: 4x Cortex-A55, 4 GB RAM shared with MongoDB, Apache and the "
        "OS, no internet in class)? A model that fails a gate is rejected for the Box whatever its search quality; "
        "quality is judged separately by the golden-set evaluation ([golden-eval.md](../golden-eval.md)).",
        "",
        "## 2. Options under test",
        "| Model | Exact id | License (profile) | Runtime | Dims | Model files on disk |",
        "|---|---|---|---|---|---|",
    ]
    for model in models:
        out.append(f"| {model['name']} | `{model['repo']}` @ `{model['revision'][:12]}` | {model['license']} | "
                   f"{model['runtime']} | {model['dims']} | {_number(model['disk_mb'])} MB |")
    out += [
        "",
        "## 3. Setup",
        f"- Hardware: {host['cpu']}, {host['cpus']} threads, {_number(host['mem_total_mib'])} MiB RAM, kernel "
        f"{host['kernel']}, Docker {run['docker']}. **This is the dev machine: its speed and memory are not Box "
        "numbers.** Memory was measured on x86; on the Box's ARM CPU it is not yet measured.",
        "- Images (never pulled; used as found locally):",
        "",
        "| Role | Tag | Image id | Arch | Size |", "|---|---|---|---|---|",
    ]
    for role, image in run["images"].items():
        out.append(f"| {role} | `{image['tag']}` | `{image['id'][:19]}` | {image['arch']} | "
                   f"{_number(image['size_mb'], 0)} MB |")
    counts = run["questions"]["counts"]
    out += [
        "",
        f"- Questions: {counts.get('en', 0)} English and {counts.get('ne', 0)} Nepali, from "
        + ", ".join(f"`{item['name']}` (sha256 `{item['sha256'][:12]}`, {item['rows']} rows)"
                    for item in run["questions"]["files"]) + ".",
        f"- Memory budget: {settings['budget_mib']} MiB ({settings['budget_source']}). The probe builds a synthetic "
        f"index of {settings['index_chunks']:,} unit vectors of the model's size *before* loading the model, so the "
        "peak includes both (the Box search service holds both).",
        f"- CPUs: {settings['cpus']} (the Box has 4). ARM64: qemu user emulation with QEMU_CPU={settings['qemu_cpu']}, "
        f"{arm_scope}. Timeout per container: {settings['timeout_s']}"
        f"{'' if settings['timeout_s'] == PER_MODEL else ' s'}.",
        "- To reproduce (from the repository root):",
        "```bash", run["command"], "```",
        "",
        "## 4. Gates (fixed before running)",
        "| Gate | How it is checked | Pass when | Counts |", "|---|---|---|---|",
        "| License | the profile's license, the model card's `license:` | license is one of "
        f"{', '.join(sorted(REDISTRIBUTABLE_LICENSES))} and the card does not disagree | yes |",
        "| Offline | x86 run with `--network none`; the probe lists interfaces and tries a connection | finished, "
        "only `lo`, connection failed, no network error | yes |",
        "| Memory | same run, `--memory` = `--memory-swap` = budget; index loaded before the model | not killed, "
        "finished, process peak (VmHWM) within the budget; cap read back from the cgroup | yes |",
        f"| ARM64 | arm64 image under qemu as {QEMU_CPU} (CPU part and features checked) | every query vector has "
        f"cosine >= {ARM_MIN_COSINE} with x86, same runtime versions | yes |",
        f"| Nepali | tokenizer on the Nepali questions | unknown tokens < {NEPALI_MAX_UNKNOWN_RATE:.0%} and "
        f"<= {NEPALI_MAX_TOKENS_PER_WORD} tokens per word | "
        f"{'yes' if settings['nepali'] == GATE else 'no (' + settings['nepali'] + ' mode)'} |",
        "",
        "\"Not decided\" means the run could not show the answer (for example the run was killed before the step "
        "the gate needs). It blocks a \"fits\" verdict like a failure does.",
        "",
        "## 5. Results",
        "### Scorecard",
        "| Model | License | Offline | Memory | ARM64 | Nepali | Verdict |", "|---|---|---|---|---|---|---|",
    ]
    for model in models:
        out.append(f"| {model['name']} | " + " | ".join(_cell(_gate(model, name)) for name in GATES)
                   + f" | **{model['verdict']}** |")
    out += ["", f"### Memory (x86, capped at {settings['budget_mib']} MiB, no swap)",
            "Peak process memory is the probe's high-water mark (VmHWM): anonymous memory plus resident pages of "
            "files (libraries, model files). The container peak counts what is charged to this container, page "
            "cache included; the kernel reclaims page cache before it kills anything, so it can touch the cap without "
            "a failure. A file page that another container read first is charged to that container, so the process "
            "peak can exceed the container peak; the gate therefore checks both.", "",
            "| Model | Result | Peak process | Of which anonymous | Container peak | Headroom | Last finished step | "
            "Need if over (uncapped re-run) |", "|---|---|---|---|---|---|---|---|"]
    for model in models:
        gate, measure = _gate(model, MEMORY), model.get("measure") or {}
        evidence = gate.get("evidence") or {}
        need = "n/a"
        if measure:
            need = (f"{_number(measure.get('peak_rss_mib'))} MiB (cap {measure['cap_mib']} MiB)"
                    if measure.get("status") == "completed"
                    else f"{measure.get('status')}: {measure.get('reason', '')}")
        sizes = " | ".join(_mib(evidence.get(key)) for key in ("peak_rss_mib", "peak_anon_mib", "cgroup_peak_mib",
                                                                 "headroom_mib"))
        out.append(f"| {model['name']} | {_cell(gate)} | {sizes} | {evidence.get('last_phase', 'n/a')} | {need} |")
    out += ["", f"### ARM64 (qemu, {settings['qemu_cpu']})",
            "| Model | Result | Questions | Min cosine | Max difference per value | Bit-identical | CPU part |",
            "|---|---|---|---|---|---|---|"]
    for model in models:
        gate = _gate(model, ARM64)
        evidence = gate.get("evidence") or {}
        min_cos = f"{evidence['min_cosine']:.9f}" if evidence.get("min_cosine") is not None else "n/a"
        out.append(f"| {model['name']} | {_cell(gate)} | {evidence.get('n', 'n/a')} | {min_cos} | "
                   f"{evidence.get('max_abs_diff', 'n/a')} | {evidence.get('bit_identical', 'n/a')} | "
                   f"{evidence.get('cpu_part', 'n/a')} |")
    out += ["", "### Offline", "| Model | Result | Docker network | Interfaces seen | Connection attempt |",
            "|---|---|---|---|---|"]
    for model in models:
        gate = _gate(model, OFFLINE)
        evidence = gate.get("evidence") or {}
        out.append(f"| {model['name']} | {_cell(gate)} | {evidence.get('network_mode')} | "
                   f"{', '.join(evidence.get('interfaces') or []) or 'n/a'} | {evidence.get('connect') or 'n/a'} |")
    out += ["", f"### Nepali tokens ({settings['nepali']} mode)",
            "| Model | Result | Unknown tokens | Tokens per Nepali word | Tokens per English word |",
            "|---|---|---|---|---|"]
    for model in models:
        gate = _gate(model, NEPALI)
        evidence = gate.get("evidence") or {}
        unknown = (f"{evidence['ne_unknown']}/{evidence['ne_tokens']}" if "ne_tokens" in evidence else "n/a")
        out.append(f"| {model['name']} | {_cell(gate)} | {unknown} | {evidence.get('ne_tokens_per_word', 'n/a')} | "
                   f"{evidence.get('en_tokens_per_word', 'n/a')} |")
    out += ["", "### Cost (dev machine, x86: not Box numbers)",
            f"Latency is one question at a time: embed, then exact search over the {settings['index_chunks']:,}-chunk "
            "index. ARM speed is not measured: emulation timing means nothing for a real Cortex-A55.", "",
            "| Model | Load time | Latency p50 / p95 | Model files on disk |", "|---|---|---|---|"]
    for model in models:
        cost = model.get("cost") or {}
        latency = cost.get("latency_ms") or {}
        load = f"{cost['load_s']:.1f} s" if cost.get("load_s") is not None else "n/a"
        timing = (f"{latency['total_p50']:.1f} / {latency['total_p95']:.1f} ms" if latency.get("total_p50") is not None
                  else "n/a")
        out.append(f"| {model['name']} | {load} | {timing} | {_number(model['disk_mb'])} MB |")
    out += ["", "## 6. Analysis", "### Why each gate that did not pass", ""]
    reasons = [f"- **{model['name']}, {gate['gate']}** ({gate['status']}): {gate['reason']}"
               for model in models for gate in model["gates"] if gate["status"] in (FAIL, ERROR)]
    out += reasons or ["- Every counted gate passed."]
    out += ["", "### Actions (do not change a verdict)", ""]
    actions = [f"- **{model['name']}:** {action}" for model in models for gate in model["gates"]
               for action in gate.get("actions") or []]
    out += actions or ["- None."]
    out += ["", "### Limits of this test",
            "- Emulation proves the ARM results are *correct*, not how *fast* they are. Speed on the Box needs a "
            "real Odroid C4.",
            "- The index is synthetic (random unit vectors of the real size). It measures memory and search time, "
            "not search quality.",
            "- The budget caps one process. The Box also runs MongoDB, Apache/PHP and the OS; the budget is the share "
            "left for AI, which Skip sets.",
            "- The x86 and arm64 images must hold the same runtime versions; the ARM gate checks that and refuses "
            "to compare otherwise.",
            "- Memory is gated on x86 only. Under qemu the process also holds the emulator's own memory, so the "
            "arm64 run's memory is not reported; ARM memory needs a real Box.",
            "", "## 7. Conclusion", ""]
    out += [f"- **{model['name']}: {model['verdict']}.**" for model in models]
    out += ["", "This record is evidence for a decision; the decision itself belongs in an ADR.", "",
            "## 8. Artifacts",
            f"Raw results are in `{run.get('run_dir') or run['run_id']}/` (not in Git). Per model: `x86/`, `arm64/` and, "
            "after an out-of-memory kill, `x86-measure/`, each with `stats.json`, `vectors.json`, `container.json` "
            "and `log.txt`.", "", "| File | sha256 | Bytes |", "|---|---|---|"]
    out += [f"| `{item['path']}` | `{item['sha256'][:16]}` | {item['bytes']:,} |" for item in run.get("artifacts", [])]
    return "\n".join(out) + "\n"
