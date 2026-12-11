"""Examiner-derived definiteness evaluator trained on PEDANTIC (Knappich et al., 2025).

A TF-IDF + logistic-regression classifier predicts whether a USPTO examiner raised a
35 U.S.C. 112(b) indefiniteness rejection against a claim. PEDANTIC's authors report that such
a baseline is competitive with LLM agents. It is trained only on real examiner decisions, so it
shares no design choices with the optimisation metrics. Train/test follow PEDANTIC's own
application-level split.
"""

from __future__ import annotations

import functools
import json
import pickle
from pathlib import Path

import numpy as np


def load_pedantic(path: str) -> list[dict]:
    rows = []
    with open(path) as fp:
        for line in fp:
            app = json.loads(line)
            rej = {str(k) for k in app.get("rejections", {})}
            for num, c in app["claims"].items():
                if not c.get("independent") or c.get("canceled"):
                    continue
                text = c["text"].strip()
                text = text.split(".", 1)[1].strip() if text[:4].strip(". ").isdigit() else text
                rows.append({"app": app["number"], "claim_number": int(num), "text": text,
                             "indefinite": int(str(num) in rej), "split": app["dataset_split"],
                             "spec_words": sum(len(p.split()) for s in app.get("specification", [])
                                               for p in s.get("paragraphs", []))})
    return rows


class IndefinitenessModel:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.path = Path(cfg["paths"]["processed"]) / "indefinite_lr.pkl"
        if self.path.exists():
            with open(self.path, "rb") as fp:  # our own artifact, written below
                self.pipe, self.report = pickle.load(fp)
        else:
            self.pipe, self.report = self.train()
            with open(self.path, "wb") as fp:
                pickle.dump((self.pipe, self.report), fp)

    def train(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import FeatureUnion, make_pipeline

        rows = load_pedantic(self.cfg["paths"]["pedantic"])
        tr = [r for r in rows if r["split"] in ("train", "val")]
        te = [r for r in rows if r["split"] == "test"]
        feats = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True)),
        ])
        pipe = make_pipeline(feats, LogisticRegression(alpha=0.5, max_iter=2000, class_weight="balanced"))
        pipe.fit([r["text"] for r in tr], [r["indefinite"] for r in tr])
        p = pipe.predict_proba([r["text"] for r in te])[:, 1]
        report = {"n_train": len(tr), "n_test": len(te), "test_auc": float(roc_auc_score([r["indefinite"] for r in te], p)),
                  "test_pos_rate": float(np.mean([r["indefinite"] for r in te]))}
        return pipe, report

    def predict(self, texts: list[str]) -> list[float]:
        return [float(x) for x in self.pipe.predict_proba(texts)[:, 1]]


@functools.lru_cache(maxsize=1)
def get_model(cfg_key: str, cfg_json: str) -> IndefinitenessModel:
    return IndefinitenessModel(json.loads(cfg_json))
