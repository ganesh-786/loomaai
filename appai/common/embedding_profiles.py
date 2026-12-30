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

# STATIC: a model2vec static model (potion): one int8 row per token id, averaged. No transformer, so no onnxruntime.
ONNX, SENTENCE_TRANSFORMERS, STATIC = "onnx", "sentence-transformers", "model2vec"
# How an ONNX model's token vectors become one vector: the mean of all tokens, the first token (CLS), or the model's
# own pooled output "sentence_embedding" (SENTENCE: models whose ONNX graph already pools, such as harrier's last-token
# pooling). It must be the pooling the model was trained with (its 1_Pooling/config.json); a wrong one raises no
# error, it only makes the vectors worse.
MEAN, CLS, SENTENCE = "mean", "cls", "sentence_embedding"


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
    pooling: str = MEAN  # ONNX and static models; sentence-transformers models read their own pooling config
    # The same model in Qdrant Cloud Inference, which embeds the question on the server for the public demo
    # (SEARCH_INFERENCE=cloud, docs/deploy-public-demo.md). Same name is not proof of same vectors:
    # tests/integration/test_cloud_search.py (Q1) checks them against the local files. None: no cloud model.
    cloud_model: str | None = None
    # ONNX: the graph to open; static: the safetensors matrix. Relative to the model folder.
    model_file: str = "model.fp32.onnx"
    # The passage prefix of a model that has a place for a title, with {title} in it (embedding_inputs.py). None: the
    # title goes in front of the text. ONNX models only: the other runtimes take one fixed prefix.
    title_prefix: str | None = None

    def __post_init__(self):
        if self.title_prefix is not None and ("{title}" not in self.title_prefix or self.runtime != ONNX):
            raise ValueError(f"{self.name}: title_prefix needs {{title}} and an {ONNX} model")
        if self.pooling not in (MEAN, CLS, SENTENCE):
            raise ValueError(f"{self.name}: pooling {self.pooling!r} is not {MEAN}, {CLS} or {SENTENCE}")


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
    # int8 candidates for corpus v2 (docs/experiments/2026-12-09-corpus-v2-retrieval.md). Files are the repos'
    # onnx/model_quantized.onnx (+ its _data weights) and tokenizer.json at the pinned revision, kept under their repo
    # paths; their graphs output the pooled, unnormalized "sentence_embedding". Prompts are the models' own: harrier's
    # README ("web_search_query" instruction; documents get none), EmbeddingGemma 2's
    # config_sentence_transformers.json ("Retrieval-query" / "Retrieval-document"). The models' long limits are not
    # used: chunks are 200 tokens like e5's. int8 vectors may vary slightly with the CPU (box-fit test 2026-12-03).
    Profile(
        name="harrier-270m-int8", repo="onnx-community/harrier-oss-v1-270m-ONNX",
        revision="d59c919d0159aea2c19ed7d04288fcdd048d0f9c", license="mit", runtime=ONNX, dims=640, max_tokens=32768,
        passage_prefix="",
        query_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        pooling=SENTENCE, model_file="onnx/model_quantized.onnx",
        files={"onnx/model_quantized.onnx": "44fe93efec64ac3446703403634fd8410c7dabf3814bf00dc0825f1e2dde75c0",
               "onnx/model_quantized.onnx_data": "a81e3db98eaedd77deafe07d7c3c03b254b7e012790a7a1774295aff03d4fbdf",
               "tokenizer.json": "ec95be298bea26f90370854faa650744c9fb0a04ca5e5ff95dd3913393ac5e45"},
        packages=("onnxruntime",)),
    # Its graph also takes image, video and audio features; text-only calls feed them as zero rows (chunk_embeddings).
    # Cutoff 0.72 (the user's choice, 2026-12-10, docs/experiments/2026-12-10-gemma-min-score.md): on the golden-v2
    # test half it shows nothing for 3/30 EN and 0/30 NE real questions and still shows 2/10 EN and 2/10 NE off-topic
    # ones. A partial filter: short chit-chat ("hello", "के छ?") scores like real questions and mostly gets through.
    Profile(
        name="embeddinggemma-2-int8", repo="onnx-community/embeddinggemma-2-ONNX",
        revision="daa72c51243991dfcaf9f9137d2c573d8f7790c0", license="apache-2.0", runtime=ONNX, dims=768,
        max_tokens=8192, passage_prefix="title: none | text: ", query_prefix="task: search result | query: ",
        pooling=SENTENCE, model_file="onnx/model_quantized.onnx",
        files={"onnx/model_quantized.onnx": "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
               "onnx/model_quantized.onnx_data": "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
               "tokenizer.json": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"},
        packages=("onnxruntime",), min_score=0.72, title_prefix="title: {title} | text: "),
    # Round two, experiment 2026-12-10 §1: int8 models small enough for the Box. e5-small and MiniLM int8 are dynamic
    # int8 quantizations of the fp32 files above, made locally on 2026-12-03 (no Hub file to check them against), so
    # they share that model's tokenizer and revision. <models>/<name> holds hard links to <models>/e5-small/int8/... and
    # its tokenizer.json (and the same for MiniLM), so the paths below work from either folder.
    Profile(
        name="e5-small-int8", repo="intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        license="mit", runtime=ONNX, dims=384, max_tokens=512, passage_prefix="passage: ", query_prefix="query: ",
        model_file="int8/model.int8.onnx",
        files={"int8/model.int8.onnx": "8da4c9ba0ad59f58e8566839425d7fd6339d31414d0ce5cba2d7d0afb75dd8b6",
               "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"},
        packages=("onnxruntime",)),
    Profile(
        name="minilm-l12-int8", repo="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42", license="apache-2.0", runtime=ONNX, dims=384,
        max_tokens=128, passage_prefix="", query_prefix="", model_file="int8/model.int8.onnx",
        files={"int8/model.int8.onnx": "ca4bc1b2ade991d771f2abd59bcafd4164f907ccfa18d7437cb5900737800f82",
               "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"},
        packages=("onnxruntime",)),
    # The files below match the Hub's sha256 at the pinned revision (checked 2026-12-10). granite: CLS pooling
    # (1_Pooling/config.json), empty prompts (config_sentence_transformers.json); its file is an AVX2 quantization, so
    # the ARM gate decides whether it runs on the Box.
    Profile(
        name="granite-97m-r2-int8", repo="ibm-granite/granite-embedding-97m-multilingual-r2",
        revision="d0638e6c9b1f30388df3fd3187951b547c422883", license="apache-2.0", runtime=ONNX, dims=384,
        max_tokens=32768, passage_prefix="", query_prefix="", pooling=CLS, model_file="onnx/model_quint8_avx2.onnx",
        files={"onnx/model_quint8_avx2.onnx": "a6022dd8220ea6f6595562a1328ee216f4a94faa55362f2f4747c80f1e78772e",
               "tokenizer.json": "4f2842d568e2724370aec203652a42ac783c7937f8347a1a2cc7506d71f1582f"},
        packages=("onnxruntime",)),
    # Horizon: the graph already holds mean pooling and the 2_Dense head (384 -> 1024) and outputs "sentence_embedding"
    # [batch, 1024] (graph outputs read 2026-12-10). No prompts (config_sentence_transformers.json); 512-token limit
    # (sentence_bert_config.json).
    Profile(
        name="horizon-mml-small-int8", repo="Horizon-Labs/multilingual-embedding-small",
        revision="4537dda17aa65ff07d6af46f83ceb327ff329dd4", license="apache-2.0", runtime=ONNX, dims=1024,
        max_tokens=512, passage_prefix="", query_prefix="", pooling=SENTENCE, model_file="onnx/model_quantized.onnx",
        files={"onnx/model_quantized.onnx": "67a50ea91c7dc8a1c54e73df94e1ab934b8918edb24d2da316f7ec3bdb23fae2",
               "tokenizer.json": "0a5069feab370ece9f452dcda41c0ba2c216eebf6cb49b06893698f53cdc2b0b"},
        packages=("onnxruntime",)),
    # potion: a static model2vec model. tokenizer.json matches the Hub at the pinned revision; model.safetensors does
    # NOT: it is an int8 copy (500,353 x 256) of the Hub's fp32 file, made before 2026-12-08 by an unrecorded step, so
    # its provenance is unverified. Its output is checked against model2vec 0.12.1 instead (experiment 2026-12-10).
    # 512 tokens is model2vec's default max_length; over it, text is refused here rather than cut.
    Profile(
        name="potion-ml-128m-int8", repo="minishlab/potion-multilingual-128M",
        revision="73908c3438cf03b6a01bcb9611d62b23d0726f08", license="mit", runtime=STATIC, dims=256, max_tokens=512,
        passage_prefix="", query_prefix="", model_file="model.safetensors",
        files={"model.safetensors": "58dd57ff68b5aaab302899dacf9cf3b8ef2f2197cc27434b41ea4e1fb55837aa",
               "tokenizer.json": "19f1909063da3cfe3bd83a782381f040dccea475f4816de11116444a73e1b6a1"},
        packages=("numpy",)),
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
