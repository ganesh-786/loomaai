"""Integration test: the Box-fit gates fail when they should, with real containers, models and qemu. Offline.

What: control runs for each deep gate, each judged by appai/common/box_fit.py exactly as a real run is:
  offline   a model that must be downloaded FAILS, with the library's offline switch on and with it off (so the
            network block alone stops it); every container sees only the loopback interface
  memory    e5-small with the full-library index FAILS at a 512 MiB cap (OOM kill) and PASSES at 1 GiB, and the cap
            the probe reads back from the cgroup is the one asked for, with swap 0
  arm64     on qemu's default "max" CPU the gate refuses to decide (wrong CPU); as a Cortex-A55 it PASSES
  probe     the probe's embedding equals production's (chunk_embeddings.load_embeddings) bit for bit, for mean and
            CLS pooling (ONNX) and for the sentence-transformers runtime
Why: a gate that has never been seen to fail proves nothing. These are the negative and positive controls of
docs/box-fit.md.
How (on the host, from the repository root; needs Docker, qemu-aarch64 and the local images):
    INTEGRATION=1 BOX_FIT_MODELS_DIR=<models folder> python3 -m unittest -v tests.integration.test_box_fit_controls
Optional: BOX_FIT_IMAGE_X86 / _ARM64 / _TORCH (defaults: the CLI's). Takes about 3 minutes.
Inputs: e5-small, minilm-l12 and mpnet model folders; the images (never pulled).
Side effects: starts and removes containers named boxfit-it-*; writes to a temporary folder. No network.
"""

import json
import os
import subprocess
import unittest
from tempfile import TemporaryDirectory

from appai.cli import box_fit as cli
from appai.common import box_fit as bf
from appai.common.embedding_profiles import PROFILES

MODELS_DIR = os.environ.get("BOX_FIT_MODELS_DIR", "")
ENABLED = os.environ.get("INTEGRATION") == "1" and os.path.isdir(MODELS_DIR)
IMAGES = cli.Images(os.environ.get("BOX_FIT_IMAGE_X86", cli.DEFAULT_IMAGES["x86"]),
                    os.environ.get("BOX_FIT_IMAGE_ARM64", cli.DEFAULT_IMAGES["arm64"]),
                    os.environ.get("BOX_FIT_IMAGE_TORCH", cli.DEFAULT_IMAGES["torch"]), cli.DEFAULT_TORCH_PYTHON)
QUESTIONS = [{"id": "K01", "lang": "en", "query": "Heredity"},
             {"id": "C01", "lang": "en", "query": "Why do children look like their parents?"},
             {"id": "K01", "lang": "ne", "query": "वंशानुक्रम"},
             {"id": "C01", "lang": "ne", "query": "छोराछोरी किन आमाबुबा जस्तै देखिन्छन्?"}]
E5 = PROFILES["e5-small"]
INDEX_CHUNKS = cli.DEFAULT_INDEX_CHUNKS
TIMEOUT_S = 400
USER = f"{os.getuid()}:{os.getgid()}"


def spec(name: str, out_dir: str, questions_file: str, **overrides) -> cli.RunSpec:
    """An x86 probe run of e5-small with the full-library index, capped at 1 GiB."""
    values = dict(name=f"boxfit-it-{name}", image=IMAGES.x86, platform="linux/amd64", python="python",
                  model_dir=os.path.join(MODELS_DIR, E5.name), probe_file=cli.PROBE_FILE,
                  questions_file=questions_file, out_dir=os.path.join(out_dir, name),
                  probe_args=tuple(cli.probe_args_for(E5, "x86", INDEX_CHUNKS, 4)), cpus=4, memory_mib=1024,
                  user=USER)
    values.update(overrides)
    return cli.RunSpec(**values)


def run(run_spec: cli.RunSpec) -> tuple[dict, dict | None, dict | None]:
    container = cli.run_container(run_spec, TIMEOUT_S)
    return (container, *cli.read_probe(run_spec.out_dir))


@unittest.skipUnless(ENABLED, "needs INTEGRATION=1 and BOX_FIT_MODELS_DIR")
class BoxFitControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cli.preflight(IMAGES, needs_torch=True)  # images present, right architectures, qemu registered
        cls.folder = TemporaryDirectory()
        cls.dir = cls.folder.name
        cls.questions = os.path.join(cls.dir, "questions.json")
        with open(cls.questions, "w", encoding="utf-8") as handle:
            json.dump(QUESTIONS, handle, ensure_ascii=False)
        # Positive memory and offline control, and the x86 reference for the ARM tests.
        cls.x86 = run(spec("x86-1g", cls.dir, cls.questions))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_1g_run_passes_offline_and_memory_with_the_cap_read_back(self):
        container, stats, _ = self.x86
        self.assertEqual(bf.judge_offline(container, stats).status, bf.PASS)
        memory = bf.judge_memory(container, stats, 1024)
        self.assertEqual(memory.status, bf.PASS, memory.reason)
        self.assertEqual(stats["cgroup"], {"memory.max": 1024 * 2**20, "memory.swap.max": 0})
        self.assertEqual(stats["network"]["interfaces"], ["lo"])
        self.assertEqual(stats["index"]["chunks"], INDEX_CHUNKS)

    def test_512m_cap_is_an_oom_kill_and_fails_memory(self):
        container, stats, _ = run(spec("x86-512m", self.dir, self.questions, memory_mib=512))
        self.assertTrue(container["oom_killed"], container)
        self.assertEqual(stats["cgroup"]["memory.max"], 512 * 2**20)  # the probe saw the cap before it was killed
        self.assertEqual(bf.judge_memory(container, stats, 512).status, bf.FAIL)
        self.assertEqual(bf.judge_offline(container, stats).status, bf.ERROR)  # killed: offline not shown

    def test_model_that_needs_a_download_fails_offline(self):
        # A sentence-transformers id with no local folder makes the library try the Hub.
        for flag in ("1", "0"):
            with self.subTest(HF_HUB_OFFLINE=flag):
                args = list(cli.probe_args_for(PROFILES["mpnet"], "x86", 0, 4))
                args[args.index("--model-dir") + 1] = "sentence-transformers/all-MiniLM-L6-v2"
                container, stats, _ = run(spec(f"download-{flag}", self.dir, self.questions, image=IMAGES.torch,
                                               python=IMAGES.torch_python, memory_mib=None, probe_args=tuple(args),
                                               env=(("HF_HUB_OFFLINE", flag), ("TRANSFORMERS_OFFLINE", flag))))
                result = bf.judge_offline(container, stats)
                self.assertEqual(result.status, bf.FAIL, f"{result.reason} | {stats and stats.get('error')}")
                self.assertEqual(stats["network"]["interfaces"], ["lo"])

    def test_arm_gate_refuses_qemu_default_cpu_and_passes_as_cortex_a55(self):
        _, x86_stats, x86_vectors = self.x86
        arm_args = tuple(cli.probe_args_for(E5, "arm64", 0, 4))
        for name, qemu_cpu, expected in (("arm-max", None, bf.ERROR), ("arm-a55", bf.QEMU_CPU, bf.PASS)):
            with self.subTest(cpu=qemu_cpu or "max"):
                container, stats, vectors = run(spec(name, self.dir, self.questions, image=IMAGES.arm64,
                                                     platform="linux/arm64", memory_mib=None, qemu_cpu=qemu_cpu,
                                                     probe_args=arm_args))
                result = bf.judge_arm(container, stats, vectors, x86_stats, x86_vectors)
                self.assertEqual(result.status, expected, result.reason)
                if expected == bf.ERROR:
                    self.assertIn("not the Box's", result.reason)
                else:
                    self.assertEqual(result.evidence["n"], len(QUESTIONS))

    def test_probe_embeds_exactly_like_production(self):
        # Both run in the app image (it has LangChain and onnxruntime), so only the code differs.
        script = r"""
import dataclasses, importlib.util, json, sys
import numpy as np
from appai.common.chunk_embeddings import load_embeddings
from appai.common.embedding_profiles import CLS, PROFILES
spec = importlib.util.spec_from_file_location("probe", "appai/common/box_fit_probe.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
texts = json.loads(sys.argv[2])
results = {}
for name, pooling in json.loads(sys.argv[1]):
    profile = PROFILES[name]
    if pooling:
        profile = dataclasses.replace(profile, pooling=pooling)
    production = load_embeddings(profile, f"/models/{name}")
    if profile.runtime == "onnx":
        session, tokenizer = production._session, production._tokenizer
        inputs = {entry.name for entry in session.get_inputs()}
        mine = [probe.embed_onnx(session, tokenizer, inputs, profile.pooling, profile.max_tokens,
                                 profile.query_prefix, text).tolist() for text in texts]
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(f"/models/{name}", device="cpu")
        mine = [np.asarray(model.encode([text.replace("\n", " ")], prompt=profile.query_prefix,
                                        normalize_embeddings=True)[0], dtype=np.float32).tolist() for text in texts]
    theirs = [np.asarray(production.embed_query(text), dtype=np.float32).tolist() for text in texts]
    results[f"{name}/{profile.pooling}"] = sum(a == b for a, b in zip(mine, theirs))
print(json.dumps(results))
"""
        texts = [question["query"] for question in QUESTIONS] + ["Two lines\nof text", "  padded  "]
        for models in ([["e5-small", None], ["e5-small", "cls"], ["minilm-l12", None]], [["mpnet", None]]):
            with self.subTest(models=models):
                result = subprocess.run(
                    ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only", "--tmpfs",
                     cli.TMPFS, "--user", USER, "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1", "-e",
                     "TRANSFORMERS_OFFLINE=1", "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{cli.REPO_ROOT}:/work:ro",
                     "-v", f"{MODELS_DIR}:/models:ro", "-w", "/work", "--entrypoint", IMAGES.torch_python,
                     IMAGES.torch, "-c", script, json.dumps(models), json.dumps(texts, ensure_ascii=False)],
                    capture_output=True, text=True, timeout=TIMEOUT_S)
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
                counts = json.loads(result.stdout.strip().splitlines()[-1])
                self.assertEqual(counts, {f"{name}/{pooling or PROFILES[name].pooling}": len(texts)
                                          for name, pooling in models})


if __name__ == "__main__":
    unittest.main()
