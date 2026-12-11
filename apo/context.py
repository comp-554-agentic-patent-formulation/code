"""Shared setup: config, LLM client, corpus, prior-art index, calibration, per-patent contexts."""

from __future__ import annotations

import json
import random
import threading
from pathlib import Path

import numpy as np

from apo.config import load_config
from apo.data import build_corpus, sample_patents
from apo.dkg import extract_dkg
from apo.embed import PriorArtIndex
from apo.llm import Endpoint, LLMClient
from apo.metrics import PatentContext

_lock = threading.Lock()


class World:
    def __init__(self, cfg: dict | None = None, with_index: bool = True, profile: str | None = None):
        self.cfg = cfg or load_config(profile=profile)
        c = self.cfg
        self.client = LLMClient(c["paths"]["cache"], c["llm"]["timeout_s"])
        self.generator = Endpoint(**c["llm"]["active"]["generator"])
        self.judge = Endpoint(**c["llm"]["active"]["judge"])
        self.max_workers = c["llm"]["active"]["max_workers"]
        self.corpus = build_corpus(c)
        self.index = PriorArtIndex(c, self.corpus) if with_index else None
        self.calibrate()
        self.sample = sample_patents(c, self.corpus)
        self._contexts: dict[str, PatentContext] = {}
        # DKGs are keyed by the generator that built them, so laptop (Ollama) and cluster (vLLM)
        # results never share intermediate artefacts.
        self.dkg_dir = Path(c["paths"]["processed"]) / "dkg" / self.generator.model.replace("/", "_").replace(":", "_")
        self.dkg_dir.mkdir(parents=True, exist_ok=True)

    def calibrate(self):
        """Fix the novelty similarity range from the distribution of real claims' max-similarity."""
        path = Path(self.cfg["paths"]["processed"]) / "calibration.json"
        if path.exists():
            cal = json.loads(path.read_text())
        else:
            rng = random.Random(self.cfg["seed"])
            pool = [r for r in self.corpus if r["method_claim"]]
            picks = rng.sample(pool, 400)
            sims = [self.index.max_sim(r["method_claim"], r["app"]) for r in picks]
            cal = {"sim_low": float(np.percentile(sims, 5)), "sim_high": float(np.percentile(sims, 95)),
                   "n": len(sims), "median": float(np.median(sims))}
            path.write_text(json.dumps(cal, indent=2))
        self.cfg["metrics"]["novelty"]["sim_low"] = cal["sim_low"]
        self.cfg["metrics"]["novelty"]["sim_high"] = cal["sim_high"]

    def dkg(self, patent: dict) -> dict:
        path = self.dkg_dir / f"{patent['id']}.json"
        if path.exists():
            return json.loads(path.read_text())
        dkg, usage = extract_dkg(self.client, self.generator, patent["disclosure"],
                                 seed=self.cfg["seed"])
        dkg["_usage"] = usage.as_dict()
        path.write_text(json.dumps(dkg, indent=1))
        return dkg

    def context(self, patent: dict) -> PatentContext:
        with _lock:
            if patent["id"] in self._contexts:
                return self._contexts[patent["id"]]
        dkg = self.dkg(patent)
        ctx = PatentContext.build(self.cfg, patent["id"], patent["disclosure"], dkg, self.index)
        with _lock:
            self._contexts[patent["id"]] = ctx
        return ctx
