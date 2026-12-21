"""Unit tests for appai/cli/box_fit.py: the docker command, container records, preflight and one model's gate run.

What: checks that every test container is isolated (no network, no pull, read-only, no swap under a cap, Cortex-A55
for arm64), that timeouts and failed starts are recorded rather than mistaken for results, that preflight refuses a
missing image, a wrong architecture or a missing qemu, and that evaluate_model() turns runs into the right verdicts,
including the out-of-memory path with its uncapped re-run and a host too short of memory to test.
Why: the CLI decides which results the gates see. A command without --network none or with swap would let a model
pass a gate it should fail.
How: python -m unittest tests.cli.test_box_fit   (stdlib only: runs on the host or in the app image)
Inputs: fakes written here (a fake docker runner writes probe results the way the real probe does).
Side effects: temporary folders only. No Docker, model files or network.
"""

import argparse
import json
import os
import subprocess
import unittest
from tempfile import TemporaryDirectory as temp_dir

from appai.cli import box_fit as cli
from appai.common import box_fit as bf
from appai.common.embedding_profiles import PROFILES

MIB = 2**20
A55 = {"features": "fp asimd asimdrdm lrcpc dcpop asimddp".split(), "part": "0xd05", "model": None}
VERSIONS = {"numpy": "2.5.4", "onnxruntime": "1.31.1", "tokenizers": "0.23.3"}
QUESTIONS = [{"id": "K01", "lang": "en", "query": "Heredity"}, {"id": "K01", "lang": "ne", "query": "वंशानुक्रम"}]
VECTORS = {"en:K01": [0.6, 0.8], "ne:K01": [1.0, 0.0]}


def settings(**overrides) -> cli.Settings:
    values = dict(budget_mib=1024, budget_source="test", nepali=bf.REPORT, index_chunks=1000, cpus=4, threads=4,
                  timeout_s=60, arm_max_questions=0, measure_cap_mib=3072, qemu_cpu=bf.QEMU_CPU)
    values.update(overrides)
    return cli.Settings(**values)


def stats(mode: str, cap_mib, completed=True, phases=("start", "index_built", "model_loaded", "done"), error=None,
          peak=900.0):
    return {"schema": bf.PROBE_SCHEMA, "mode": mode, "runtime": "onnx",
            "arch": "aarch64" if mode == "arm64" else "x86_64",
            "cpu": A55 if mode == "arm64" else {"features": [], "part": None},
            "cgroup": {"memory.max": cap_mib * MIB if cap_mib else "max", "memory.swap.max": 0 if cap_mib else "max"},
            "network": {"interfaces": ["lo"], "connect": "OSError: ENETUNREACH Network is unreachable"},
            "versions": VERSIONS, "completed": completed, "error": error, "load_s": 1.0,
            "phases": [{"phase": name, "hwm_mib": peak, "rss_mib": peak - 50, "cgroup_peak_mib": peak + 50}
                       for name in phases],
            "tokens": {"en": {"tokens": 3, "words": 1, "unknown": 0}, "ne": {"tokens": 4, "words": 1, "unknown": 0}},
            "latency_ms": {"total_p50": 5.0, "total_p95": 7.0}}


class FakeDocker:
    """Plays docker for evaluate_model(): records each spec and writes the probe's files for it."""

    def __init__(self, outcomes):
        self.outcomes, self.specs = outcomes, []  # outcomes: role -> (container record, stats or None, vectors)

    def __call__(self, spec, timeout_s):
        self.specs.append(spec)
        role = os.path.basename(spec.out_dir)
        container, probe, vectors = self.outcomes[role](spec)
        os.makedirs(spec.out_dir, exist_ok=True)
        if probe is not None:
            with open(os.path.join(spec.out_dir, "stats.json"), "w", encoding="utf-8") as handle:
                json.dump(probe, handle)
        if vectors is not None:
            with open(os.path.join(spec.out_dir, "vectors.json"), "w", encoding="utf-8") as handle:
                json.dump(vectors, handle)
        return {"network_mode": "none", "timed_out": False, **container}


def finished(mode):
    return lambda spec: ({"exit_code": 0, "oom_killed": False}, stats(mode, spec.memory_mib), VECTORS)


def oom_killed(spec):
    return ({"exit_code": 137, "oom_killed": True}, stats("x86", spec.memory_mib, completed=False,
                                                          phases=("start", "index_built")), None)


class ToolFingerprintTest(unittest.TestCase):
    def test_changes_when_a_tool_file_changes(self):
        with temp_dir() as directory:
            paths = []
            for name in ("a.py", "b.py"):
                paths.append(os.path.join(directory, name))
                with open(paths[-1], "w", encoding="utf-8") as handle:
                    handle.write(name)
            before = cli.tool_fingerprint(paths)
            with open(paths[1], "a", encoding="utf-8") as handle:
                handle.write("#")
            self.assertNotEqual(cli.tool_fingerprint(paths), before)
        self.assertEqual(len(cli.tool_fingerprint()), 64)


class DockerCommandTest(unittest.TestCase):
    def spec(self, **overrides):
        values = dict(name="boxfit-x", image="img", platform="linux/amd64", python="python", model_dir="/m",
                      probe_file="/p/box_fit_probe.py", questions_file="/q.json", out_dir="/o",
                      probe_args=("--mode", "x86"), cpus=4, memory_mib=1024, qemu_cpu=None, user="1000:1000")
        values.update(overrides)
        return cli.RunSpec(**values)

    def test_capped_x86_run_is_isolated_and_cannot_swap(self):
        command = cli.docker_command(self.spec())
        joined = " ".join(command)
        for part in ("--network none", "--pull never", "--read-only", "--memory 1024m", "--memory-swap 1024m",
                     "--platform linux/amd64", "-e HF_HUB_OFFLINE=1", "-e OPENBLAS_NUM_THREADS=1",
                     "/m:/model:ro", "/p/box_fit_probe.py:/probe/box_fit_probe.py:ro", "/q.json:/work/questions.json:ro"):
            self.assertIn(part, joined)
        self.assertNotIn("QEMU_CPU", joined)
        self.assertEqual(command[-3:], ["/probe/box_fit_probe.py", "--mode", "x86"])

    def test_refuses_relative_mount_paths(self):
        # docker reads a relative path as a volume name and refuses to start (exit 125, 2026-12-04).
        for field in ("model_dir", "probe_file", "questions_file", "out_dir"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cli.docker_command(self.spec(**{field: "data/eval-runs/x"}))

    def test_extra_env_comes_after_the_defaults_so_it_wins(self):
        command = cli.docker_command(self.spec(env=(("HF_HUB_OFFLINE", "0"),)))
        settings = [command[i + 1] for i, part in enumerate(command) if part == "-e"]
        self.assertLess(settings.index("HF_HUB_OFFLINE=1"), settings.index("HF_HUB_OFFLINE=0"))
        self.assertLess(command.index("HF_HUB_OFFLINE=0"), command.index("--entrypoint"))

    def test_arm_run_sets_the_box_cpu_and_no_cap(self):
        joined = " ".join(cli.docker_command(self.spec(platform="linux/arm64", memory_mib=None,
                                                       qemu_cpu="cortex-a55")))
        self.assertIn("-e QEMU_CPU=cortex-a55", joined)
        self.assertNotIn("--memory", joined)
        self.assertIn("--network none", joined)


class ProbeArgsTest(unittest.TestCase):
    def test_x86_args_follow_the_profile(self):
        args = cli.probe_args_for(PROFILES["e5-small"], "x86", 71000, 4)
        joined = " ".join(args)
        for part in ("--mode x86", "--runtime onnx", "--model-dir /model", "--pooling mean", "--max-tokens 512",
                     "--index-chunks 71000", "--dims 384", "--threads 4"):
            self.assertIn(part, joined)
        self.assertEqual(args[args.index("--query-prefix") + 1], "query: ")

    def test_cls_model_and_arm_mode(self):
        args = cli.probe_args_for(PROFILES["bge-m3"], "arm64", 71000, 4)
        self.assertEqual(args[args.index("--pooling") + 1], "cls")
        self.assertEqual(args[args.index("--index-chunks") + 1], "0")  # emulated memory means nothing; no index

    def test_sentence_transformers_runtime(self):
        args = cli.probe_args_for(PROFILES["mpnet"], "x86", 10, 4)
        self.assertEqual(args[args.index("--runtime") + 1], "sentence-transformers")


class ContainerRecordTest(unittest.TestCase):
    INSPECT = [{"Image": "sha256:abc", "State": {"ExitCode": 137, "OOMKilled": True},
                "HostConfig": {"NetworkMode": "none", "Memory": 1024 * MIB, "MemorySwap": 1024 * MIB}}]

    def test_record_from_inspect(self):
        record = cli.container_record(self.INSPECT, returncode=137, timed_out=False, wall_s=3.2)
        self.assertEqual(record, {"exit_code": 137, "oom_killed": True, "timed_out": False, "network_mode": "none",
                                  "memory_bytes": 1024 * MIB, "memory_swap_bytes": 1024 * MIB,
                                  "image_id": "sha256:abc", "wall_s": 3.2, "created": True})

    def test_container_never_created(self):
        record = cli.container_record(None, returncode=125, timed_out=False, wall_s=0.1)
        self.assertEqual(record["exit_code"], 125)
        self.assertFalse(record["created"])
        self.assertIsNone(record["network_mode"])

    def test_run_container_records_a_timeout_and_kills_the_container(self):
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            if command[:2] == ["docker", "run"]:
                raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
            if command[:2] == ["docker", "inspect"]:
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(self.INSPECT).encode())
            return subprocess.CompletedProcess(command, 0, stdout=b"")

        with temp_dir() as directory:
            spec = DockerCommandTest().spec(out_dir=os.path.join(directory, "x86"))
            record = cli.run_container(spec, 5, runner=runner)
            self.assertTrue(os.path.exists(os.path.join(directory, "x86", "container.json")))
        self.assertTrue(record["timed_out"])
        self.assertIn(["docker", "kill", "boxfit-x"], calls)
        self.assertEqual(calls[-1][:3], ["docker", "rm", "-f"])  # never left behind


class HostMemoryTest(unittest.TestCase):
    def test_mem_available(self):
        self.assertEqual(cli.mem_available_mib("MemTotal: 6941460 kB\nMemAvailable:    2293760 kB\n"), 2240)
        with self.assertRaises(ValueError):
            cli.mem_available_mib("MemTotal: 1 kB\n")

    def test_measure_cap_fits_what_the_host_can_spare(self):
        self.assertEqual(cli.plan_measure_cap(1024, 3072, 6000)[0], 3072)
        self.assertEqual(cli.plan_measure_cap(1024, 3072, 2200)[0], 2200 - cli.HOST_MARGIN_MIB)
        cap, reason = cli.plan_measure_cap(1024, 3072, 1400)
        self.assertIsNone(cap)
        self.assertIn("1400", reason)
        self.assertIsNone(cli.plan_measure_cap(1024, 0, 9000)[0])


class LicenseInputsTest(unittest.TestCase):
    def test_reads_card_and_notice(self):
        with temp_dir() as directory:
            self.assertEqual(cli.license_inputs(directory), (None, False))
            with open(os.path.join(directory, "README.md"), "w", encoding="utf-8") as handle:
                handle.write("---\nlicense: mit\n---\n")
            open(os.path.join(directory, "LICENSE"), "w").close()
            self.assertEqual(cli.license_inputs(directory), ("---\nlicense: mit\n---\n", True))


class EvaluateModelTest(unittest.TestCase):
    def evaluate(self, outcomes, available=8000, **setting_overrides):
        docker = FakeDocker(outcomes)
        with temp_dir() as run_dir:
            for name in ("questions.json", "questions-arm64.json"):
                with open(os.path.join(run_dir, name), "w", encoding="utf-8") as handle:
                    json.dump(QUESTIONS, handle)
            result = cli.evaluate_model(PROFILES["e5-small"], run_dir, "run1", run_dir, settings(**setting_overrides),
                                        cli.Images("x86img", "armimg", "torchimg", "/venv/python"), docker,
                                        lambda: available, "/p/box_fit_probe.py", "1000:1000")
        return result, docker

    def statuses(self, result):
        return {gate["gate"]: gate["status"] for gate in result["gates"]}

    def test_all_gates_pass(self):
        result, docker = self.evaluate({"x86": finished("x86"), "arm64": finished("arm64")})
        self.assertEqual(result["verdict"], "fits", result["gates"])
        self.assertEqual([spec.image for spec in docker.specs], ["x86img", "armimg"])
        self.assertEqual(docker.specs[0].memory_mib, 1024)
        self.assertEqual(docker.specs[1].qemu_cpu, "cortex-a55")
        self.assertIsNone(docker.specs[1].memory_mib)
        self.assertEqual(result["cost"]["latency_ms"]["total_p95"], 7.0)

    def test_oom_fails_memory_and_reruns_uncapped_to_measure_need(self):
        result, docker = self.evaluate({"x86": oom_killed, "x86-measure": finished("x86"),
                                        "arm64": finished("arm64")})
        statuses = self.statuses(result)
        self.assertEqual(statuses["memory"], bf.FAIL)
        self.assertEqual(statuses["offline"], bf.PASS)  # decided by the uncapped re-run
        self.assertEqual(statuses["arm64"], bf.PASS)    # compared with the re-run's vectors
        self.assertEqual(result["verdict"], "rejected: memory")
        self.assertEqual(result["measure"]["status"], "completed")
        self.assertEqual([spec.memory_mib for spec in docker.specs], [1024, 3072, None])

    def test_oom_without_room_to_remeasure_leaves_offline_undecided(self):
        result, docker = self.evaluate({"x86": oom_killed, "arm64": finished("arm64")}, available=1600)
        statuses = self.statuses(result)
        self.assertEqual(statuses["memory"], bf.FAIL)
        self.assertEqual(statuses["offline"], bf.ERROR)
        self.assertEqual(statuses["arm64"], bf.ERROR)  # no x86 reference vectors
        self.assertEqual(result["measure"]["status"], "skipped")
        self.assertEqual(result["verdict"], "rejected: memory (not decided: offline, arm64)")

    def test_host_short_of_memory_does_not_run_the_capped_test(self):
        result, docker = self.evaluate({"arm64": finished("arm64")}, available=1200)
        statuses = self.statuses(result)
        self.assertEqual(statuses["memory"], bf.ERROR)
        self.assertIn("available", next(g for g in result["gates"] if g["gate"] == "memory")["reason"])
        self.assertEqual([spec.platform for spec in docker.specs], ["linux/arm64"])

    def test_runtime_missing_on_arm_fails(self):
        error = {"type": "builtins.ModuleNotFoundError", "message": "No module named 'torch'", "phase": "index_built"}
        arm = lambda spec: ({"exit_code": 3, "oom_killed": False},
                            stats("arm64", None, completed=False, phases=("start", "index_built"), error=error), None)
        result, _ = self.evaluate({"x86": finished("x86"), "arm64": arm})
        self.assertEqual(self.statuses(result)["arm64"], bf.FAIL)


class PreflightTest(unittest.TestCase):
    def runner(self, images):
        def run(command, **kwargs):
            if command[:3] == ["docker", "version", "--format"]:
                return subprocess.CompletedProcess(command, 0, stdout=b"29.9.3\n")
            if command[:3] == ["docker", "image", "inspect"]:
                tag = command[-1]
                if tag not in images:
                    return subprocess.CompletedProcess(command, 1, stdout=b"", stderr=b"No such image")
                arch, size = images[tag]
                body = [{"Id": "sha256:" + "a" * 64, "Architecture": arch, "Size": size}]
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(body).encode())
            raise AssertionError(command)
        return run

    def check(self, images, binfmt="enabled\ninterpreter /usr/bin/qemu-aarch64\n", needs_torch=False,
              entry="aarch64"):
        # Docker's binfmt installer names the entry "aarch64", Debian's qemu-user-static "qemu-aarch64".
        with temp_dir() as directory:
            for name, text in (("status", "enabled\n"), ("register", ""), ("python3.12", "enabled\ninterpreter x\n")):
                with open(os.path.join(directory, name), "w", encoding="ascii") as handle:
                    handle.write(text)
            if binfmt is not None:
                with open(os.path.join(directory, entry), "w", encoding="ascii") as handle:
                    handle.write(binfmt)
            return cli.preflight(cli.Images("x", "a", "t", "/venv/python"), needs_torch, self.runner(images),
                                 directory)

    def test_finds_qemu_under_either_entry_name(self):
        images = {"x": ("amd64", 1), "a": ("arm64", 1)}
        for entry in ("aarch64", "qemu-aarch64"):
            with self.subTest(entry=entry):
                self.assertEqual(self.check(images, entry=entry)["qemu"], "/usr/bin/qemu-aarch64")

    def test_good_setup(self):
        found = self.check({"x": ("amd64", 457_000_000), "a": ("arm64", 468_000_000)})
        self.assertEqual(found["docker"], "29.9.3")
        self.assertEqual(found["images"]["arm64"]["arch"], "arm64")
        self.assertNotIn("torch", found["images"])

    def test_refuses_missing_image_wrong_arch_and_missing_qemu(self):
        cases = {"missing": ({"x": ("amd64", 1)}, "enabled\ninterpreter /usr/bin/qemu-aarch64\n", False),
                 "arch": ({"x": ("amd64", 1), "a": ("amd64", 1)}, "enabled\ninterpreter /usr/bin/qemu-aarch64\n", False),
                 "qemu": ({"x": ("amd64", 1), "a": ("arm64", 1)}, None, False),
                 "qemu disabled": ({"x": ("amd64", 1), "a": ("arm64", 1)},
                                   "disabled\ninterpreter /usr/bin/qemu-aarch64\n", False),
                 "torch": ({"x": ("amd64", 1), "a": ("arm64", 1)}, "enabled\ninterpreter /usr/bin/qemu-aarch64\n", True)}
        for name, (images, binfmt, torch) in cases.items():
            with self.subTest(case=name), self.assertRaises(cli.SetupError):
                self.check(images, binfmt, torch)


def record(run_id: str, models: list[str], **settings_overrides) -> dict:
    values = dict(budget_mib=1024, budget_source="test", nepali=bf.REPORT, index_chunks=71000, cpus=4, threads=4,
                  timeout_s=500, arm_max_questions=0, measure_cap_mib=3072, qemu_cpu=bf.QEMU_CPU)
    values.update(settings_overrides)
    return {"run_id": run_id, "run_dir": f"data/eval-runs/{run_id}", "date": "2026-12-04", "owner": "",
            "code": {"commit": "abc", "branch": "b", "dirty": True, "tool_sha256": "t" * 64},
            "host": {"cpu": "c", "cpus": 4, "mem_total_mib": 1, "kernel": "k"}, "docker": "29",
            "images": {"x86": {"tag": "x", "id": "sha256:1", "arch": "amd64", "size_mb": 1},
                       "arm64": {"tag": "a", "id": "sha256:2", "arch": "arm64", "size_mb": 1}},
            "settings": values, "command": f"cmd {run_id}",
            "questions": {"files": [{"name": "q.csv", "sha256": "f" * 64, "rows": 38}], "counts": {"en": 38, "ne": 0}},
            "models": [{"name": name, "verdict": "fits"} for name in models],
            "artifacts": [{"path": "run.json", "sha256": "e" * 64, "bytes": 1}]}


class MergeRecordsTest(unittest.TestCase):
    def test_merges_models_images_and_artifacts(self):
        merged = cli.merge_records([record("r1", ["e5-small"]),
                                    record("r2", ["bge-m3"], arm_max_questions=3, timeout_s=560)])
        self.assertEqual([model["name"] for model in merged["models"]], ["e5-small", "bge-m3"])
        self.assertEqual([model["run_id"] for model in merged["models"]], ["r1", "r2"])
        self.assertEqual(merged["settings"]["arm_max_questions"], cli.PER_MODEL)
        self.assertEqual(merged["run_id"], "r1 + r2")
        self.assertEqual([item["path"] for item in merged["artifacts"]], ["r1/run.json", "r2/run.json"])
        self.assertEqual(merged["command"], "cmd r1\ncmd r2")
        self.assertIn("arm questions per model", bf.render_report({**merged, "models": []}).lower())

    def test_refuses_runs_that_are_not_comparable(self):
        cases = {"budget": record("r2", ["b"], budget_mib=2048), "index": record("r2", ["b"], index_chunks=1000),
                 "duplicate model": record("r2", ["a"])}
        commit = record("r2", ["b"])
        commit["code"]["commit"] = "def"
        questions = record("r2", ["b"])
        questions["questions"]["files"][0]["sha256"] = "0" * 64
        image = record("r2", ["b"])
        image["images"]["arm64"]["id"] = "sha256:9"
        tool = record("r2", ["b"])
        tool["code"]["tool_sha256"] = "changed"
        cases.update({"commit": commit, "questions": questions, "image": image, "tool code": tool})
        for name, other in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                cli.merge_records([record("r1", ["a"]), other])
        with self.assertRaises(ValueError):
            cli.merge_records([])


class FromRunsTest(unittest.TestCase):
    def test_writes_one_report_from_saved_runs_without_running_anything(self):
        with temp_dir() as directory:
            folders = []
            for run_id, model in (("r1", "e5-small"), ("r2", "minilm-l12")):
                folder = os.path.join(directory, run_id)
                os.makedirs(folder)
                entry = record(run_id, [])
                entry["models"] = [{"name": model, "repo": "r", "revision": "v" * 12, "license": "mit",
                                    "runtime": "onnx", "dims": 384, "disk_mb": 1.0, "gates": [], "verdict": "fits",
                                    "cost": None, "measure": None}]
                with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as handle:
                    json.dump(entry, handle)
                folders.append(folder)
            doc = os.path.join(directory, "docs", "report.md")
            self.assertEqual(cli.main(["--from-runs", *folders, "--doc", doc]), 0)
            with open(doc, encoding="utf-8") as handle:
                text = handle.read()
        self.assertIn("e5-small: fits", text)
        self.assertIn("minilm-l12: fits", text)
        self.assertIn("r1 + r2", text)

    def test_from_runs_needs_a_doc_and_no_models(self):
        for argv in (["--from-runs", "x"], ["--from-runs", "x", "--doc", "d.md", "--models", "e5-small"],
                     ["--models", "e5-small"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                cli.main(argv)


class ArgsTest(unittest.TestCase):
    def test_refuses_bad_settings(self):
        base = ["--models", "e5-small", "--models-dir", "/m", "--questions", "q.csv"]
        for extra in (["--budget", "abc"], ["--index-chunks", "-1"], ["--index-chunks", "5"], ["--cpus", "0"],
                      ["--measure-cap", "512m"], ["--arm-max-questions", "-2"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.settings_from(cli.parse_args(base + extra))

    def test_defaults(self):
        args = cli.parse_args(["--models", "e5-small", "--models-dir", "/m", "--questions", "q.csv"])
        values = cli.settings_from(args)
        self.assertEqual((values.budget_mib, values.index_chunks, values.nepali, values.qemu_cpu, values.cpus),
                         (1024, 71000, bf.REPORT, "cortex-a55", 4))
        self.assertIsInstance(args, argparse.Namespace)


if __name__ == "__main__":
    unittest.main()
