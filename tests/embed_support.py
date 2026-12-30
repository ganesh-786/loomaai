"""Shared builders for the embedding tests: a fake ONNX session, a toy model folder and real chunk runs. Offline."""

import contextlib
import dataclasses
import io
import os

import numpy as np

from appai.cli.chunk import main as chunk_main
from appai.common.embedding_profiles import PROFILES, sha256_file
from tests.chunk_support import make_tokenizer_file, page_row, write_jsonl

DIMS = 384


class FakeSession:
    """Stands in for an ONNX session: one fixed pseudo-random row per token id, so texts differ."""

    def __init__(self, break_output=None):
        self.break_output, self.seen = break_output, []

    def get_inputs(self):
        return [type("Input", (), {"name": name}) for name in ("input_ids", "attention_mask", "token_type_ids")]

    def run(self, _names, feed):
        ids = feed["input_ids"]
        self.seen.append((ids.shape, sorted(feed)))
        hidden = np.stack([np.stack([np.random.default_rng(int(i)).standard_normal(DIMS) + k * 0.01
                                     for k, i in enumerate(row)]) for row in ids]).astype(np.float32)
        return [self.break_output(hidden) if self.break_output else hidden]


def toy_model(directory):
    """Makes a model folder and the e5 profile with the hashes of that folder's files."""
    folder = os.path.join(directory, "model")
    os.makedirs(folder)
    make_tokenizer_file(folder)
    with open(os.path.join(folder, "model.fp32.onnx"), "wb") as handle:
        handle.write(b"toy model")
    files = {name: sha256_file(os.path.join(folder, name)) for name in ("model.fp32.onnx", "tokenizer.json")}
    return folder, dataclasses.replace(PROFILES["e5-small"], files=files)


def chunk_run(directory, model_dir, rows=None, run_id="chunks-1", profile="e5-small"):
    """Runs the real chunking command and returns the run folder."""
    path = write_jsonl(directory, f"{run_id}.in.jsonl", rows or [
        page_row(77, "Cells divide into two."), page_row(78, "Genes carry traits."), page_row(80, "Red flowers grow.")])
    with contextlib.redirect_stdout(io.StringIO()):
        code = chunk_main(["--input", path, "--profile", profile, "--tokenizer",
                           os.path.join(model_dir, "tokenizer.json"), "--out", os.path.join(directory, "chunks"),
                           "--write", "--run-id", run_id])
    assert code == 0, code
    return os.path.join(directory, "chunks", run_id)
