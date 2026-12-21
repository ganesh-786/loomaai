"""Unit tests for appai/common/box_fit.py: the Box-fit gate rules, verdicts, question loading and the report.

What: feeds hand-made probe results and container states to each judge, and checks pass, fail and "could not decide"
(error) for every gate, including the failure paths: a cap that was not applied, a network that was reachable, a
SIGKILL without docker's OOM flag, the wrong emulated CPU, a runtime missing from the Box image, and bad input files.
Why: a gate that passes when it should have failed would put a model on the Boxes that does not fit. Each judge is pure,
so every rule can be checked here without Docker.
How: python -m unittest tests.common.test_box_fit   (stdlib only: runs on the host or in the app image)
Inputs: fakes written here.
Side effects: temporary folders only. No Docker, model files or network.
"""

import json
import os
import unittest
from tempfile import TemporaryDirectory as temp_dir

from appai.common import box_fit as bf

MIB = 2**20
A55_FEATURES = "fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp".split()
QEMU_MAX_FEATURES = A55_FEATURES + ["sve", "sve2", "i8mm", "bf16"]


def probe(**overrides) -> dict:
    """A probe result of a finished, isolated, capped x86 run (1 GiB, no swap)."""
    result = {
        "schema": bf.PROBE_SCHEMA, "mode": "x86", "runtime": "onnx", "arch": "x86_64",
        "cpu": {"features": [], "part": None},
        "cgroup": {"memory.max": 1024 * MIB, "memory.swap.max": 0},
        "network": {"interfaces": ["lo"], "connect": "OSError: [Errno 101] Network is unreachable"},
        "versions": {"onnxruntime": "1.31.1", "tokenizers": "0.23.3", "numpy": "2.5.4"},
        "phases": [{"phase": "start", "hwm_mib": 20.0, "rss_mib": 20.0, "cgroup_peak_mib": 21.0},
                   {"phase": "index_built", "hwm_mib": 130.0, "rss_mib": 130.0, "cgroup_peak_mib": 140.0},
                   {"phase": "model_loaded", "hwm_mib": 980.0, "rss_mib": 900.0, "cgroup_peak_mib": 1020.0},
                   {"phase": "done", "hwm_mib": 985.0, "rss_mib": 905.0, "cgroup_peak_mib": 1024.0}],
        "completed": True, "error": None,
        "tokens": {"en": {"tokens": 307, "words": 218, "unknown": 0}, "ne": {"tokens": 333, "words": 171, "unknown": 0}},
    }
    result.update(overrides)
    return result


def container(**overrides) -> dict:
    state = {"exit_code": 0, "oom_killed": False, "timed_out": False, "network_mode": "none"}
    state.update(overrides)
    return state


class ParseMibTest(unittest.TestCase):
    def test_units(self):
        self.assertEqual(bf.parse_mib("1g"), 1024)
        self.assertEqual(bf.parse_mib("1536"), 1536)
        self.assertEqual(bf.parse_mib("768m"), 768)
        self.assertEqual(bf.parse_mib("1.5g"), 1536)

    def test_refuses_nonsense_and_too_small(self):
        for text in ("", "abc", "-1g", "0", "100m"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                bf.parse_mib(text)


class LicenseTest(unittest.TestCase):
    CARD = "---\nlanguage: en\nlicense: mit\ntags:\n- x\n---\n# Model\n"

    def test_card_license_read_from_front_matter_only(self):
        self.assertEqual(bf.card_license(self.CARD), "mit")
        self.assertEqual(bf.card_license("---\nlicense: 'Apache-2.0'\n---\n"), "apache-2.0")
        self.assertIsNone(bf.card_license("# no front matter\nlicense: mit\n"))
        self.assertIsNone(bf.card_license("---\ntags: [a]\n---\n"))

    def test_redistributable_license_with_matching_card_passes(self):
        result = bf.check_license("mit", self.CARD, notice_found=True)
        self.assertEqual(result.status, bf.PASS)
        self.assertEqual(result.actions, [])

    def test_non_redistributable_license_fails(self):
        result = bf.check_license("cc-by-nc-4.0", None, notice_found=False)
        self.assertEqual(result.status, bf.FAIL)
        self.assertIn("cc-by-nc-4.0", result.reason)

    def test_card_that_disagrees_with_profile_fails(self):
        result = bf.check_license("apache-2.0", self.CARD, notice_found=False)
        self.assertEqual(result.status, bf.FAIL)
        self.assertIn("mit", result.reason)

    def test_missing_card_and_notice_pass_with_actions(self):
        result = bf.check_license("mit", None, notice_found=False)
        self.assertEqual(result.status, bf.PASS)
        self.assertEqual(len(result.actions), 2)
        self.assertFalse(result.evidence["notice_found"])


class OfflineTest(unittest.TestCase):
    def test_isolated_finished_run_passes(self):
        result = bf.judge_offline(container(), probe())
        self.assertEqual(result.status, bf.PASS, result.reason)

    def test_run_not_isolated_by_docker_is_error(self):
        result = bf.judge_offline(container(network_mode="bridge"), probe())
        self.assertEqual(result.status, bf.ERROR)

    def test_extra_interface_or_successful_connect_is_error(self):
        for network in ({"interfaces": ["eth0", "lo"], "connect": "OSError: unreachable"},
                        {"interfaces": ["lo"], "connect": None}):
            with self.subTest(network=network):
                self.assertEqual(bf.judge_offline(container(), probe(network=network)).status, bf.ERROR)

    def test_network_error_fails(self):
        error = {"type": "huggingface_hub.errors.LocalEntryNotFoundError", "message": "cannot find the requested files",
                 "phase": "model_loaded"}
        result = bf.judge_offline(container(exit_code=3), probe(completed=False, error=error))
        self.assertEqual(result.status, bf.FAIL)
        self.assertIn("network", result.reason)

    def test_killed_or_other_error_is_not_decided(self):
        self.assertEqual(bf.judge_offline(container(exit_code=137, oom_killed=True), probe(completed=False)).status,
                         bf.ERROR)
        error = {"type": "builtins.ValueError", "message": "bad shape", "phase": "queried"}
        self.assertEqual(bf.judge_offline(container(exit_code=3), probe(completed=False, error=error)).status,
                         bf.ERROR)
        self.assertEqual(bf.judge_offline(container(exit_code=1), None).status, bf.ERROR)


class MemoryTest(unittest.TestCase):
    def test_finished_under_cap_passes_with_headroom(self):
        result = bf.judge_memory(container(), probe(), 1024)
        self.assertEqual(result.status, bf.PASS, result.reason)
        self.assertEqual(result.evidence["peak_rss_mib"], 985.0)
        self.assertEqual(result.evidence["headroom_mib"], 39.0)
        self.assertTrue(any("headroom" in action for action in result.actions))  # 39 MiB < 10 % of 1024

    def test_process_over_budget_fails_even_if_not_killed(self):
        # mpnet, 2026-12-04: 1,321.7 MiB resident under a 1 GiB cap, because ~298 MiB of shared library pages were
        # charged to another container using the same image. On a Box nothing else pays for them.
        phases = [{"phase": "done", "hwm_mib": 1321.7, "rss_mib": 1321.7, "cgroup_peak_mib": 1024.0}]
        result = bf.judge_memory(container(), probe(phases=phases), 1024)
        self.assertEqual(result.status, bf.FAIL)
        self.assertIn("297.7 MiB", result.reason)
        exact = [{"phase": "done", "hwm_mib": 1024.0, "rss_mib": 1000.0, "cgroup_peak_mib": 1024.0}]
        self.assertEqual(bf.judge_memory(container(), probe(phases=exact), 1024).status, bf.PASS)

    def test_cap_or_swap_not_applied_is_error(self):
        for cgroup in ({"memory.max": "max", "memory.swap.max": 0}, {"memory.max": 1024 * MIB, "memory.swap.max": "max"},
                       {"memory.max": 2048 * MIB, "memory.swap.max": 0}):
            with self.subTest(cgroup=cgroup):
                self.assertEqual(bf.judge_memory(container(), probe(cgroup=cgroup), 1024).status, bf.ERROR)

    def test_oom_kill_fails_and_names_the_phase(self):
        killed = probe(completed=False, phases=probe()["phases"][:2])
        result = bf.judge_memory(container(exit_code=137, oom_killed=True), killed, 1024)
        self.assertEqual(result.status, bf.FAIL)
        self.assertIn("index_built", result.reason)

    def test_sigkill_without_oom_flag_fails(self):
        result = bf.judge_memory(container(exit_code=137), probe(completed=False), 1024)
        self.assertEqual(result.status, bf.FAIL)

    def test_python_memory_error_fails(self):
        error = {"type": "builtins.MemoryError", "message": "", "phase": "model_loaded"}
        result = bf.judge_memory(container(exit_code=3), probe(completed=False, error=error), 1024)
        self.assertEqual(result.status, bf.FAIL)

    def test_timeout_or_other_error_is_not_decided(self):
        self.assertEqual(bf.judge_memory(container(exit_code=137, timed_out=True), probe(completed=False), 1024).status,
                         bf.ERROR)
        error = {"type": "builtins.ValueError", "message": "x", "phase": "queried"}
        self.assertEqual(bf.judge_memory(container(exit_code=3), probe(completed=False, error=error), 1024).status,
                         bf.ERROR)
        self.assertEqual(bf.judge_memory(container(exit_code=125), None, 1024).status, bf.ERROR)


class ArmTest(unittest.TestCase):
    X86 = {"en:K01": [0.6, 0.8], "ne:K01": [1.0, 0.0]}

    def arm_probe(self, vectors=None, **overrides):
        result = probe(mode="arm64", arch="aarch64", cpu={"features": A55_FEATURES, "part": "0xd05"},
                       cgroup={"memory.max": "max", "memory.swap.max": "max"})
        result.update(overrides)
        return result, (self.X86 if vectors is None else vectors)

    def test_cpu_must_be_cortex_a55(self):
        self.assertTrue(bf.cpu_matches_box({"features": A55_FEATURES, "part": "0xd05"})[0])
        ok, reason = bf.cpu_matches_box({"features": QEMU_MAX_FEATURES, "part": "0x000"})
        self.assertFalse(ok)
        self.assertIn("sve", reason)

    def test_cosine(self):
        self.assertAlmostEqual(bf.cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(bf.cosine([1.0, 0.0], [0.0, 2.0]), 0.0)
        with self.assertRaises(ValueError):
            bf.cosine([0.0, 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            bf.cosine([1.0], [1.0, 0.0])

    def test_identical_vectors_pass(self):
        arm, vectors = self.arm_probe()
        result = bf.judge_arm(container(), arm, vectors, probe(), self.X86)
        self.assertEqual(result.status, bf.PASS, result.reason)
        self.assertEqual(result.evidence["bit_identical"], "2/2")

    def test_drift_below_threshold_fails(self):
        arm, vectors = self.arm_probe({"en:K01": [0.6, 0.8], "ne:K01": [0.99, 0.141]})  # cos 0.990
        result = bf.judge_arm(container(), arm, vectors, probe(), self.X86)
        self.assertEqual(result.status, bf.FAIL)
        self.assertLess(result.evidence["min_cosine"], bf.ARM_MIN_COSINE)

    def test_runtime_missing_from_box_image_fails(self):
        error = {"type": "builtins.ModuleNotFoundError", "message": "No module named 'torch'", "phase": "start"}
        arm, _ = self.arm_probe(completed=False, error=error)
        result = bf.judge_arm(container(exit_code=3), arm, None, probe(), self.X86)
        self.assertEqual(result.status, bf.FAIL)
        self.assertIn("torch", result.reason)

    def test_wrong_cpu_wrong_arch_or_versions_are_not_decided(self):
        cases = {"cpu": {"cpu": {"features": QEMU_MAX_FEATURES, "part": "0x000"}},
                 "arch": {"arch": "x86_64"},
                 "versions": {"versions": {"onnxruntime": "1.20.0", "tokenizers": "0.23.3", "numpy": "2.5.4"}}}
        for name, override in cases.items():
            with self.subTest(case=name):
                arm, vectors = self.arm_probe(**override)
                self.assertEqual(bf.judge_arm(container(), arm, vectors, probe(), self.X86).status, bf.ERROR)

    def test_missing_reference_or_extra_keys_are_not_decided(self):
        arm, vectors = self.arm_probe()
        self.assertEqual(bf.judge_arm(container(), arm, vectors, None, None).status, bf.ERROR)
        arm, vectors = self.arm_probe({"en:K99": [1.0, 0.0]})
        self.assertEqual(bf.judge_arm(container(), arm, vectors, probe(), self.X86).status, bf.ERROR)
        arm, vectors = self.arm_probe({})
        self.assertEqual(bf.judge_arm(container(), arm, vectors, probe(), self.X86).status, bf.ERROR)

    def test_killed_or_timed_out_is_not_decided(self):
        arm, _ = self.arm_probe(completed=False)
        self.assertEqual(bf.judge_arm(container(timed_out=True, exit_code=137), arm, None, probe(), self.X86).status,
                         bf.ERROR)


class NepaliTest(unittest.TestCase):
    def test_off_is_skipped_and_never_counts(self):
        result = bf.judge_nepali(bf.OFF, probe())
        self.assertEqual(result.status, bf.SKIPPED)
        self.assertFalse(result.counts)

    def test_report_mode_measures_but_does_not_count(self):
        result = bf.judge_nepali(bf.REPORT, probe())
        self.assertEqual(result.status, bf.PASS)
        self.assertFalse(result.counts)
        self.assertAlmostEqual(result.evidence["ne_tokens_per_word"], 333 / 171, places=3)

    def test_gate_mode_fails_on_unknown_tokens_or_fragmentation(self):
        for ne in ({"tokens": 701, "words": 171, "unknown": 31}, {"tokens": 600, "words": 171, "unknown": 0}):
            with self.subTest(ne=ne):
                tokens = {"en": {"tokens": 264, "words": 218, "unknown": 0}, "ne": ne}
                result = bf.judge_nepali(bf.GATE, probe(tokens=tokens))
                self.assertEqual(result.status, bf.FAIL)
                self.assertTrue(result.counts)

    def test_no_nepali_questions(self):
        tokens = {"en": {"tokens": 307, "words": 218, "unknown": 0}}
        self.assertEqual(bf.judge_nepali(bf.REPORT, probe(tokens=tokens)).status, bf.SKIPPED)
        self.assertEqual(bf.judge_nepali(bf.GATE, probe(tokens=tokens)).status, bf.ERROR)
        self.assertEqual(bf.judge_nepali(bf.GATE, None).status, bf.ERROR)
        self.assertIn("did not finish", bf.judge_nepali(bf.REPORT, None).reason)


class VerdictTest(unittest.TestCase):
    def gate(self, name, status, counts=True):
        return bf.GateResult(name, status, "r", counts=counts)

    def test_all_pass_fits(self):
        self.assertEqual(bf.verdict([self.gate("license", bf.PASS), self.gate("nepali", bf.FAIL, counts=False)]),
                         "fits")

    def test_fail_rejects_and_error_is_named(self):
        self.assertEqual(bf.verdict([self.gate("memory", bf.FAIL), self.gate("arm64", bf.FAIL)]),
                         "rejected: memory, arm64")
        self.assertEqual(bf.verdict([self.gate("offline", bf.ERROR)]), "not decided: offline")
        self.assertEqual(bf.verdict([self.gate("memory", bf.FAIL), self.gate("offline", bf.ERROR)]),
                         "rejected: memory (not decided: offline)")


class QuestionsTest(unittest.TestCase):
    def write(self, directory, text, name="q.csv"):
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_reads_golden_csv(self):
        with temp_dir() as directory:
            path = self.write(directory, "id,type,lang,query,expect_ch\nK01,keyword,en,Heredity,10S04\n"
                                         "K01,keyword,ne,वंशानुक्रम,10S04\n")
            self.assertEqual(bf.load_questions([path]), [{"id": "K01", "lang": "en", "query": "Heredity"},
                                                         {"id": "K01", "lang": "ne", "query": "वंशानुक्रम"}])

    def test_refuses_bad_files_naming_the_line(self):
        cases = {"missing column": "id,lang\nK01,en\n", "bad lang": "id,lang,query\nK01,fr,x\n",
                 "blank query": "id,lang,query\nK01,en,  \n", "duplicate": "id,lang,query\nK01,en,a\nK01,en,b\n",
                 "empty": "id,lang,query\n"}
        with temp_dir() as directory:
            for name, text in cases.items():
                with self.subTest(case=name), self.assertRaises(ValueError) as caught:
                    bf.load_questions([self.write(directory, text)])
                if name not in ("missing column", "empty"):
                    self.assertIn("line", str(caught.exception))

    def test_arm_subset_keeps_both_languages(self):
        questions = [{"id": f"K0{n}", "lang": lang, "query": "q"} for lang in ("en", "ne") for n in range(1, 5)]
        subset = bf.select_questions(questions, 2)
        self.assertEqual([(q["lang"], q["id"]) for q in subset],
                         [("en", "K01"), ("en", "K02"), ("ne", "K01"), ("ne", "K02")])
        self.assertEqual(bf.select_questions(questions, 0), questions)


class ReportTest(unittest.TestCase):
    def run_record(self):
        gates = [bf.check_license("mit", None, notice_found=False),
                 bf.judge_offline(container(), probe()),
                 bf.judge_memory(container(), probe(), 1024),
                 bf.GateResult("arm64", bf.FAIL, "min cosine 0.9945 < 0.999",
                               {"n": 76, "min_cosine": 0.9945, "max_abs_diff": 0.01, "bit_identical": "0/76",
                                "cpu_part": "0xd05"}),
                 bf.judge_nepali(bf.REPORT, probe())]
        return {"run_id": "2026-12-04_120000_box-fit", "date": "2026-12-04",
                "code": {"commit": "abc1234", "branch": "feat/x", "dirty": False},
                "host": {"cpu": "Test CPU", "cpus": 12, "mem_total_mib": 6778, "kernel": "6.x"}, "docker": "29.9.3",
                "images": {"x86": {"tag": "looma-search:dev", "id": "sha256:aaa", "arch": "amd64", "size_mb": 457}},
                "settings": {"budget_mib": 1024, "budget_source": "provisional", "index_chunks": 71000,
                             "nepali": bf.REPORT, "cpus": 4, "qemu_cpu": "cortex-a55", "arm_max_questions": 0,
                             "timeout_s": 900, "measure_cap_mib": 3072},
                "questions": {"files": [{"name": "q.csv", "sha256": "f" * 64, "rows": 76}], "counts": {"en": 38, "ne": 38}},
                "command": "python -m appai.cli.box_fit --models e5-small --models-dir <models folder> ...",
                "models": [{"name": "e5-small", "repo": "intfloat/multilingual-e5-small", "revision": "614241f6",
                            "license": "mit", "runtime": "onnx", "dims": 384, "disk_mb": 471.2,
                            "gates": [gate.to_dict() for gate in gates], "verdict": bf.verdict(gates),
                            "cost": {"load_s": 5.1, "latency_ms": {"total_p50": 6.9, "total_p95": 9.5}},
                            "measure": None}],
                "artifacts": [{"path": "run.json", "sha256": "e" * 64, "bytes": 100}]}

    def test_report_has_scorecard_verdict_and_labels(self):
        text = bf.render_report(self.run_record())
        self.assertIn("rejected: arm64", text)
        self.assertIn("| e5-small |", text)
        self.assertIn("not Box numbers", text)
        self.assertIn("Last verified: 2026-12-04 at abc1234", text)
        self.assertIn("0.9945", text)
        self.assertIn("license text", text)  # the license action is listed

    def test_missing_values_read_n_a_without_a_unit(self):
        record = self.run_record()
        memory = next(gate for gate in record["models"][0]["gates"] if gate["gate"] == "memory")
        memory["evidence"] = {"peak_rss_mib": 270.7, "cgroup_peak_mib": 275.2, "last_phase": "index_built"}
        self.assertNotIn("n/a MiB", bf.render_report(record))

    def test_report_marks_uncommitted_code(self):
        record = self.run_record()
        record["code"]["dirty"] = True
        self.assertIn("uncommitted", bf.render_report(record))

    def test_report_is_json_safe_input(self):
        # The CLI writes the same record to run.json; it must survive a JSON round trip unchanged.
        record = self.run_record()
        self.assertEqual(bf.render_report(json.loads(json.dumps(record))), bf.render_report(record))


if __name__ == "__main__":
    unittest.main()
