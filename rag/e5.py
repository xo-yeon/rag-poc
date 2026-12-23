"""Quantized multilingual encoder for the Vercel deployment."""

import os
from functools import lru_cache
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, gettempdir
from urllib.request import urlopen

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
ASSETS = Path(__file__).resolve().parents[1] / ".vercel-model"
MODEL_FILE = "model_qint8_avx512_vnni.onnx"
TOKENIZER_FILE = "tokenizer.json"


def asset(name):
    local = ASSETS / name
    if local.is_file():
        return local
    cache = Path(os.getenv("E5_CACHE_PATH") or gettempdir()) / f"multilingual-e5-small-{REVISION}"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    if not target.is_file():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/onnx/{name}"
        with urlopen(url, timeout=25) as response:
            with NamedTemporaryFile(dir=cache, delete=False) as temporary:
                path = Path(temporary.name)
                try:
                    copyfileobj(response, temporary)
                    temporary.flush()
                    path.replace(target)
                finally:
                    path.unlink(missing_ok=True)
    return target


@lru_cache(maxsize=1)
def load():
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(asset(TOKENIZER_FILE)))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = onnxruntime.InferenceSession(
        str(asset(MODEL_FILE)), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def encode(texts, *, query):
    import numpy as np

    tokenizer, session = load()
    prefix = "query: " if query else "passage: "
    vectors = []
    for start in range(0, len(texts), 4):
        tokens = tokenizer.encode_batch([prefix + text for text in texts[start:start + 4]])
        token_ids = np.asarray([token.ids for token in tokens], dtype=np.int64)
        mask = np.asarray([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {"input_ids": token_ids, "attention_mask": mask}
        if any(item.name == "token_type_ids" for item in session.get_inputs()):
            inputs["token_type_ids"] = np.zeros_like(token_ids)
        hidden = session.run(["last_hidden_state"], inputs)[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        vectors.extend(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return vectors
