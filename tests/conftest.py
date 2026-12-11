import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jobfit.text import tokenize  # noqa: E402


class FakeEmbedder:
    """Deterministic bag-of-hashed-words embedder: fast, no model download."""
    dim = 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    def save(self):
        pass


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
