"""Box-fit probe: runs inside one test container and records what the Box-fit gates need.

What: in order, it records the container's limits and network, builds a synthetic full-library index, loads the
model, counts tokens of the questions, embeds every question and searches the index, writing stats.json after each
step (so a run killed for lack of memory still shows the last step it finished). At the end it writes vectors.json
(the query vectors, compared across CPUs by the ARM64 gate).
Why: the memory, offline and ARM64 gates (appai/common/box_fit.py) judge what this measures. It loads the model
exactly as the Box search path would: onnxruntime + tokenizers + numpy, with no LangChain, which the Box image lacks.
embed_onnx() repeats OnnxEmbeddings._embed (appai/common/chunk_embeddings.py) step for step;
tests/integration/test_box_fit_controls.py proves the two return identical vectors.
How: started by appai/cli/box_fit.py, never by hand:
    docker run ... --network none -v <this file>:/probe/box_fit_probe.py:ro <image> python /probe/box_fit_probe.py
        --mode x86 --runtime onnx --model-dir /model --questions /work/questions.json --out /out ...
Only this file is mounted, so it imports nothing from the repository.
Inputs: the model folder, questions.json ([{"id", "lang", "query"}]).
Outputs: <out>/stats.json (PROBE_SCHEMA) and <out>/vectors.json ({"lang:id": [floats]}).
Side effects: writes only those two files. Makes one connection attempt to 192.0.2.1 (TEST-NET-1, RFC 5737: never
routed) to prove the network is gone; it cannot reach a real host. Exit codes: 0 done; 3 an error, recorded in
stats.json.
"""

import argparse
import errno
import json
import os
import platform
import socket
import sys
import time

PROBE_SCHEMA = "looma.box-fit-probe/1"  # same value as appai.common.box_fit.PROBE_SCHEMA
UNREACHABLE = ("192.0.2.1", 9)  # TEST-NET-1 (RFC 5737), discard port: no real host can answer
CONNECT_TIMEOUT_S = 2
INDEX_BLOCK_ROWS = 4096  # rows filled at a time, so building the index never holds a second full-size copy
TOP_K = 10               # results kept per question, as search shows
WARM_UP = ("warm up one", "warm up two", "warm up three")  # first calls allocate buffers; not timed
EXIT_ERROR = 3
T0 = time.perf_counter()


def read_memory() -> dict:
    """Process memory (VmRSS, VmHWM, RssAnon, RssFile) and the container cgroup's current and peak use, in MiB."""
    out = {}
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                out["rss_mib"] = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("VmHWM:"):
                out["hwm_mib"] = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("RssAnon:"):
                out["rss_anon_mib"] = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("RssFile:"):
                out["rss_file_mib"] = round(int(line.split()[1]) / 1024, 1)
    for name, key in (("memory.current", "cgroup_current_mib"), ("memory.peak", "cgroup_peak_mib")):
        value = _cgroup(name)
        if isinstance(value, int):
            out[key] = round(value / 2**20, 1)
    return out


def _cgroup(name: str):
    """A cgroup v2 file of this container: an int, "max", or None when the file is missing."""
    try:
        with open(f"/sys/fs/cgroup/{name}", encoding="ascii") as handle:
            raw = handle.read().strip()
    except OSError:
        return None
    return raw if raw == "max" else int(raw)


def read_cpu() -> dict:
    """The CPU as this process sees it. Under qemu user emulation, /proc/cpuinfo describes the emulated CPU."""
    features, part, model = [], None, None
    with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as cpuinfo:
        for line in cpuinfo:
            key, _, value = line.partition(":")
            key = key.strip().lower()
            if key in ("features", "flags") and not features:
                features = value.split()
            elif key == "cpu part" and part is None:
                part = value.strip()
            elif key == "model name" and model is None:
                model = value.strip()
    return {"features": features, "part": part, "model": model}


def check_network() -> dict:
    """The network interfaces the container has, and the result of one connection attempt that must fail."""
    interfaces = sorted(os.listdir("/sys/class/net")) if os.path.isdir("/sys/class/net") else []
    try:
        with socket.create_connection(UNREACHABLE, timeout=CONNECT_TIMEOUT_S):
            connect = None  # connected: the container is not isolated
    except OSError as error:
        connect = f"{type(error).__name__}: {errno.errorcode.get(error.errno, error.errno)} {error.strerror or error}"
    return {"interfaces": interfaces, "connect": connect}


def embed_onnx(session, tokenizer, input_names: set, pooling: str, max_tokens: int, prefix: str, text: str):
    """One unit-length vector, computed exactly as OnnxEmbeddings._embed does (chunk_embeddings.py).

    Raises:
        ValueError: blank text, text over max_tokens, or a zero or non-finite vector.
    """
    import numpy as np

    if not text.strip():
        raise ValueError("embedding: blank text")
    ids = np.array([tokenizer.encode(prefix + text.replace("\n", " ")).ids], dtype=np.int64)
    if ids.shape[1] > max_tokens:
        raise ValueError(f"embedding: {ids.shape[1]} tokens, over the limit {max_tokens}")
    feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
    hidden = session.run(None, {name: value for name, value in feed.items() if name in input_names})[0]
    pooled = hidden[0][0] if pooling == "cls" else hidden[0].mean(axis=0)
    length = np.linalg.norm(pooled)
    if not (np.isfinite(length) and length > 0):
        raise ValueError("embedding: the model returned a zero or non-finite vector")
    return (pooled / length).astype(np.float32)


class Probe:
    """Runs the steps and keeps stats.json current after each one."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.stats = {"schema": PROBE_SCHEMA, "mode": args.mode, "runtime": args.runtime, "arch": platform.machine(),
                      "python": platform.python_version(), "completed": False, "error": None, "phases": []}
        os.makedirs(args.out, exist_ok=True)

    def write(self, name: str, data) -> None:
        """Writes JSON atomically: a kill mid-write leaves the previous file, never half a file."""
        path = os.path.join(self.args.out, name)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False)
        os.replace(path + ".tmp", path)

    def phase(self, name: str, **extra) -> None:
        self.stats["phases"].append({"phase": name, "t_s": round(time.perf_counter() - T0, 3), **read_memory(),
                                     **extra})
        self.write("stats.json", self.stats)
        print(json.dumps(self.stats["phases"][-1]), flush=True)

    def run(self) -> None:
        args = self.args
        self.stats["cgroup"] = {"memory.max": _cgroup("memory.max"), "memory.swap.max": _cgroup("memory.swap.max")}
        self.stats["network"] = check_network()
        self.stats["cpu"] = read_cpu()
        self.stats["env"] = {name: os.environ.get(name) for name in
                             ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OPENBLAS_NUM_THREADS", "QEMU_CPU")}
        with open(args.questions, encoding="utf-8") as handle:
            questions = json.load(handle)
        self.phase("start", questions=len(questions))

        import numpy as np

        self.stats["versions"] = {"numpy": np.__version__}
        index = self.build_index(np)
        embed, count_tokens = self.load_model()
        self.count_tokens(questions, count_tokens)
        for text in WARM_UP:
            embed(args.query_prefix, text)
        self.phase("warmed")
        self.query(np, questions, index, embed)
        self.stats["completed"] = True
        self.phase("done")

    def build_index(self, np):
        """A synthetic index of unit vectors, the size the Box would hold. Built before the model so the peak
        includes both (the search service holds both at once). Random, so it measures memory and time only."""
        args = self.args
        if args.index_chunks <= 0:
            self.phase("index_built", chunks=0)
            return None
        rng = np.random.default_rng(args.seed)
        index = np.empty((args.index_chunks, args.dims), dtype=np.float32)
        for start in range(0, args.index_chunks, INDEX_BLOCK_ROWS):
            block = rng.standard_normal((min(INDEX_BLOCK_ROWS, args.index_chunks - start), args.dims),
                                        dtype=np.float32)
            block /= np.linalg.norm(block, axis=1, keepdims=True)
            index[start:start + len(block)] = block
        self.stats["index"] = {"chunks": args.index_chunks, "dims": args.dims, "mib": round(index.nbytes / 2**20, 1)}
        self.phase("index_built", chunks=args.index_chunks)
        return index

    def load_model(self):
        """Loads the model with its runtime. Returns embed(prefix, text) and count_tokens(text) -> (ids, unknown)."""
        args = self.args
        started = time.perf_counter()
        if args.runtime == "onnx":
            import onnxruntime
            import tokenizers
            from tokenizers import Tokenizer

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = args.threads
            session = onnxruntime.InferenceSession(os.path.join(args.model_dir, "model.fp32.onnx"), options,
                                                   providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
            tokenizer.no_truncation()  # as OnnxEmbeddings: over-limit text is refused, not cut
            tokenizer.no_padding()     # some tokenizer.json files pad every text (mpnet's pads to 128)
            input_names = {entry.name for entry in session.get_inputs()}
            unknown_ids = {tokenizer.token_to_id(token) for token in ("<unk>", "[UNK]")} - {None}
            self.stats["versions"].update(onnxruntime=onnxruntime.__version__, tokenizers=tokenizers.__version__)

            def embed(prefix, text):
                return embed_onnx(session, tokenizer, input_names, args.pooling, args.max_tokens, prefix, text)

            def count_tokens(text):
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                return len(ids), sum(token in unknown_ids for token in ids)
        else:
            import sentence_transformers
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(args.threads)
            model = SentenceTransformer(args.model_dir, device="cpu")
            self.stats["versions"].update(torch=torch.__version__,
                                          sentence_transformers=sentence_transformers.__version__)

            def embed(prefix, text):
                # As HuggingFaceEmbeddings.embed_query with the profile's prompt (chunk_embeddings.load_embeddings).
                return model.encode([text.replace("\n", " ")], prompt=prefix, normalize_embeddings=True)[0]

            def count_tokens(text):
                ids = model.tokenizer(text, add_special_tokens=False)["input_ids"]
                return len(ids), sum(token == model.tokenizer.unk_token_id for token in ids)
        self.stats["load_s"] = round(time.perf_counter() - started, 3)
        self.phase("model_loaded", load_s=self.stats["load_s"])
        return embed, count_tokens

    def count_tokens(self, questions: list[dict], count_tokens) -> None:
        """Tokens, words and unknown tokens per language, without special tokens (the Nepali gate's input)."""
        tokens = {}
        for question in questions:
            total, unknown = count_tokens(question["query"])
            entry = tokens.setdefault(question["lang"], {"tokens": 0, "words": 0, "unknown": 0})
            entry["tokens"] += total
            entry["unknown"] += unknown
            entry["words"] += len(question["query"].split())
        self.stats["tokens"] = tokens

    def query(self, np, questions: list[dict], index, embed) -> None:
        """Embeds each question and, with an index, searches it the way the search service would (exact, top 10)."""
        vectors, embed_ms, search_ms = {}, [], []
        for question in questions:
            started = time.perf_counter()
            vector = embed(self.args.query_prefix, question["query"])
            embedded = time.perf_counter()
            if index is not None:
                # The ranking is discarded (random index): only its time and memory are measured.
                scores = index @ vector
                keep = min(TOP_K, len(scores) - 1)
                top = np.argpartition(-scores, keep)[:keep + 1]
                _ranked = top[np.argsort(-scores[top])]
            embed_ms.append((embedded - started) * 1000)
            search_ms.append((time.perf_counter() - embedded) * 1000)
            vectors[f"{question['lang']}:{question['id']}"] = np.asarray(vector, dtype=np.float32).tolist()
        total = [e + s for e, s in zip(embed_ms, search_ms)]
        pct = lambda values, p: round(float(np.percentile(values, p)), 2)
        self.stats["latency_ms"] = {"n": len(total), "embed_p50": pct(embed_ms, 50), "embed_p95": pct(embed_ms, 95),
                                    "search_p50": pct(search_ms, 50), "search_p95": pct(search_ms, 95),
                                    "total_p50": pct(total, 50), "total_p95": pct(total, 95)}
        self.write("vectors.json", vectors)
        self.phase("queried", questions=len(vectors))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments (set by appai/cli/box_fit.py)."""
    parser = argparse.ArgumentParser(description="Box-fit probe (runs inside a test container).")
    parser.add_argument("--mode", required=True, choices=["x86", "arm64"])
    parser.add_argument("--runtime", required=True, choices=["onnx", "sentence-transformers"])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--index-chunks", type=int, default=0)
    parser.add_argument("--dims", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the probe. Any error is recorded in stats.json with the step it happened after; returns EXIT_ERROR."""
    probe = Probe(parse_args(argv))
    try:
        probe.run()
    except Exception as error:  # recorded for the gates, which tell a network or memory error from any other
        last = probe.stats["phases"][-1]["phase"] if probe.stats["phases"] else "none"
        probe.stats["error"] = {"type": f"{type(error).__module__}.{type(error).__qualname__}",
                                "message": str(error)[:1000], "phase": last}
        probe.write("stats.json", probe.stats)
        print(f"error after step {last}: {probe.stats['error']['type']}: {error}", file=sys.stderr, flush=True)
        return EXIT_ERROR
    return 0


if __name__ == "__main__":
    sys.exit(main())
