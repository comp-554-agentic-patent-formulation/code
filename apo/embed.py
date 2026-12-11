"""Thread-safe sentence embeddings with an in-memory cache, plus the prior-art index."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

_lock = threading.Lock()
_model = None
_cache: dict[str, np.ndarray] = {}


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_model(cfg: dict):
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(cfg["embeddings"]["model"], device=resolve_device(cfg["embeddings"]["device"]))
    return _model


def embed(cfg: dict, texts: list[str]) -> np.ndarray:
    """Unit-normalised embeddings; cached per string."""
    missing = [t for t in dict.fromkeys(texts) if t not in _cache]
    if missing:
        model = get_model(cfg)
        with _lock:
            vecs = model.encode(missing, batch_size=64, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
            for t, v in zip(missing, vecs):
                _cache[t] = v.astype(np.float32)
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    return np.stack([_cache[t] for t in texts])


class PriorArtIndex:
    """Dense index over first independent claims + abstracts of the HUPD sample.

    The sample's applications were all filed in January 2016, so this is a corpus of
    contemporaneous art rather than strictly prior art; it serves as the reference set for the
    novelty proxy, and the target application itself is always excluded.
    """

    def __init__(self, cfg: dict, corpus: list[dict]):
        self.cfg = cfg
        self.ids = [r["app"] for r in corpus]
        cache = Path(cfg["paths"]["processed"]) / "priorart_emb.npy"
        texts = [f"{r['first_claim']} {r['abstract']}"[:2000] for r in corpus]
        if cache.exists():
            self.mat = np.load(cache)
        else:
            model = get_model(cfg)
            with _lock:
                self.mat = model.encode(texts, batch_size=64, normalize_embeddings=True,
                                        show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
            np.save(cache, self.mat)
        self.pos = {a: i for i, a in enumerate(self.ids)}

    def max_sim(self, claim: str, exclude_app: str | None) -> float:
        v = embed(self.cfg, [claim])[0]
        sims = self.mat @ v
        if exclude_app is not None and exclude_app in self.pos:
            sims[self.pos[exclude_app]] = -1.0
        return float(sims.max())
