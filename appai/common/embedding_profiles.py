"""The embedding models the index may use, each pinned to exact files.

What: one Profile per model: revision, file hashes, vector size, token limit, text prefixes and search cutoff.
Why: passages and queries must use the same model and prefixes. A mismatch raises no error; it only makes search worse.
How: imported by the chunk, embed, index and search steps; no command of its own. To try another model, add a Profile
here, put its files in <models folder>/<name>, and run the pipeline with --profile <name>; search then offers it.
Inputs: verify_model() reads the files of a local model folder.
Outputs: PROFILES.
Side effects: reads local files only. No network, no downloads.
"""

import hashlib
import os
from dataclasses import dataclass

ONNX, SENTENCE_TRANSFORMERS = "onnx", "sentence-transformers"
# How an ONNX model's token vectors become one vector: the mean of all tokens, or the first token (CLS). It must be
# the pooling the model was trained with (its 1_Pooling/config.json); a wrong one raises no error, it only makes the
# vectors worse.
MEAN, CLS = "mean", "cls"


@dataclass(frozen=True)
class Profile:
    """One embedding model. `files` maps a file in the model folder to its SHA-256."""

    name: str
    repo: str
    revision: str
    license: str
    runtime: str
    dims: int
    max_tokens: int          # tokens of one text, with prefix and special tokens
    passage_prefix: str
    query_prefix: str
    files: dict[str, str]
    packages: tuple[str, ...]  # their versions are recorded with the vectors
    # Lowest cosine score search keeps. Scores of different models can't be compared, so each model has its own,
    # measured on its own results (docs/retrieval.md). None: not measured yet, so search doesn't offer the model.
    min_score: float | None = None
    pooling: str = MEAN  # ONNX models only; sentence-transformers models read their own pooling config
    # The same model in Qdrant Cloud Inference, which embeds the question on the server for the public demo
    # (SEARCH_INFERENCE=cloud, docs/deploy-public-demo.md). Same name is not proof of same vectors:
    # tests/integration/test_cloud_search.py (Q1) checks them against the local files. None: no cloud model.
    cloud_model: str | None = None

    def __post_init__(self):
        if self.pooling not in (MEAN, CLS):
            raise ValueError(f"{self.name}: pooling {self.pooling!r} is not {MEAN} or {CLS}")


# e5-small's cutoff is provisional and a weak filter: its off-topic scores overlap its on-topic ones.
# e5-small uses the full-size ONNX file: the int8 file's vectors change with the batch they are in (measured
# 2026-11-30, cosine down to 0.9961), the full-size file's do not.
PROFILES = {profile.name: profile for profile in (
    Profile(
        name="e5-small", repo="intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        license="mit", runtime=ONNX, dims=384, max_tokens=512, passage_prefix="passage: ", query_prefix="query: ",
        files={"model.fp32.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
               "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"},
        packages=("onnxruntime",), min_score=0.84,
        cloud_model="intfloat/multilingual-e5-small"),  # listed "Cost: Free" in Qdrant Cloud Inference (2026-12-07)
    # English only; kept as the prototype's baseline.
    Profile(
        name="mpnet", repo="sentence-transformers/all-mpnet-base-v2",
        revision="e8c3b32edf5434bc2275fc9bab85f82640a19130", license="apache-2.0", runtime=SENTENCE_TRANSFORMERS,
        dims=768, max_tokens=384, passage_prefix="", query_prefix="",
        files={"model.safetensors": "78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658",
               "config.json": "d46a3e04ded82bba22528424480697d394eeda6a27484e08c5bb2bdf5906cfa0",
               "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
               "sentence_bert_config.json": "cabfacded9272091a06ff595a46ef027a76ddf4ac9e77d0fcf11c605748f1667",
               "1_Pooling/config.json": "a37f83ada23e7887be6b88f4998927dbeac0038af301553c7cd5461413bf1a56",
               "tokenizer.json": "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842",
               "tokenizer_config.json": "67f2ff7e223518e729869bb3a70f0caf8368fe549383fc11cfe2dfb42fffc268",
               "special_tokens_map.json": "9ef40e9c160511bf3f46ceb71f1471dafa1e9473d5120bb816c36b2efa75f8ba"},
        packages=("langchain-huggingface", "sentence-transformers", "transformers", "torch"), min_score=0.40),
    # Candidates under test (docs/comparisons/embedding-models.md). The files are the repos' onnx/model.onnx (saved as
    # model.fp32.onnx) and tokenizer.json at the pinned revision, checked against the Hub's sha256 on 2026-12-02. No
    # cutoff yet, so search doesn't offer them; the golden-set evaluation scores them without one.
    Profile(
        name="e5-base", repo="intfloat/multilingual-e5-base", revision="d128750597153bb5987e10b1c3493a34e5a4502a",
        license="mit", runtime=ONNX, dims=768, max_tokens=512, passage_prefix="passage: ", query_prefix="query: ",
        files={"model.fp32.onnx": "84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa",
               "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"},
        packages=("onnxruntime",)),
    # Trained on 128 tokens (sentence_bert_config.json max_seq_length), so its chunks are smaller than the others'.
    Profile(
        name="minilm-l12", repo="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42", license="apache-2.0", runtime=ONNX, dims=384,
        max_tokens=128, passage_prefix="", query_prefix="",
        files={"model.fp32.onnx": "10f7a088420252b26caf819236ca2c9d2987afd0fc06fec7553b542a5655a05a",
               "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"},
        packages=("onnxruntime",)),
    # The weights are in model.onnx_data, which model.fp32.onnx loads by that name. tokenizer.json is the onnx/
    # folder's copy, which differs from the repo root's. Constant_7_attr__value is a small git file with no Hub sha256;
    # its hash here was taken after download (size matched the Hub's 65,552 bytes). The model's 8,192-token limit is
    # not used: chunks are 200 tokens like e5's.
    Profile(
        name="bge-m3", repo="BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181", license="mit",
        runtime=ONNX, dims=1024, max_tokens=8192, passage_prefix="", query_prefix="", pooling=CLS,
        files={"model.fp32.onnx": "f84251230831afb359ab26d9fd37d5936d4d9bb5d1d5410e66442f630f24435b",
               "model.onnx_data": "1eebfb28493f67bba03ce0ef64bfdc7fc5a3bd9d7493f818bb1d78cd798416b4",
               "Constant_7_attr__value": "cdf16f72c5d07b36484056e601ed9687f78477e5d85cee85a34f2406b7fb5906",
               "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790"},
        packages=("onnxruntime",)),
)}


def sha256_file(path: str) -> str:
    """SHA-256 of a file, read in blocks (model files are hundreds of MB)."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_model(profile: Profile, model_dir: str) -> None:
    """Checks every pinned file of the model.

    Raises:
        ValueError: a file differs from the pinned one.
        OSError: a file is missing.
    """
    for name, expected in profile.files.items():
        found = sha256_file(os.path.join(model_dir, name))
        if found != expected:
            raise ValueError(f"{name} in {model_dir} is not the pinned {profile.name} file: "
                             f"sha256 {found[:12]}, expected {expected[:12]}")
