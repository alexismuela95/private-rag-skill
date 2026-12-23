"""Turn text into vectors on this computer. Nothing is sent to another service."""
import os

import numpy as np

_loaded = {}


def encode(texts: list[str], name: str) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if name not in _loaded:
        from fastembed import TextEmbedding  # slow to import, and not needed to search by words
        _loaded[name] = TextEmbedding(name, cache_dir=os.getenv("RAG_MODELS_DIR") or None)
    vectors = np.array(list(_loaded[name].embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
