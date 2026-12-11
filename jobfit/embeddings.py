"""Sentence-embedding wrapper with a persistent on-disk cache.

Uses sentence-transformers (default model: all-MiniLM-L6-v2, 384-d, fast on CPU).
The model is loaded lazily, so BM25-only usage never imports torch. Every text that is
embedded is cached by (model, sha1(text)), so re-ranking the same corpus is instant.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import threading
from pathlib import Path

import numpy as np

# Quiet third-party noise (Windows symlink warnings, per-load progress bars).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_MODEL = os.environ.get("JOBFIT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_CACHE_DIR = Path(os.environ.get("JOBFIT_CACHE", Path(__file__).resolve().parent.parent / ".cache"))


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
                 batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}
        self._dirty = 0
        self.cache_path = None
        if cache_dir is not None:
            safe = model_name.replace("/", "__")
            self.cache_path = Path(cache_dir) / f"emb_{safe}.pkl"
            if self.cache_path.exists():
                try:
                    with self.cache_path.open("rb") as fh:
                        self._cache = pickle.load(fh)
                except Exception:
                    self._cache = {}

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy: heavy import
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalized embeddings, shape (len(texts), dim), float32."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [self._key(t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self._cache}.items())
        if missing:
            with self._lock:
                vecs = self.model.encode(
                    [t for _, t in missing], batch_size=self.batch_size,
                    normalize_embeddings=True, show_progress_bar=False,
                    convert_to_numpy=True,
                )
                for (k, _), v in zip(missing, vecs):
                    self._cache[k] = v.astype(np.float16)
                self._dirty += len(missing)
        return np.stack([self._cache[k].astype(np.float32) for k in keys])

    def save(self) -> None:
        if self.cache_path is None or not self._dirty:
            return
        with self._lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            with tmp.open("wb") as fh:
                pickle.dump(self._cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(self.cache_path)
            self._dirty = 0


def normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)
