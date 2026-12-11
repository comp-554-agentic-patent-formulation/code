"""The six programmatic objectives of Sharma (GAISS 2026) and the utility U.

All scores lie in [0, 1] and are named for the property they measure:
  B breadth, N novelty preservation, F formulation fidelity, D detectability  (higher is better)
  A abstraction risk (§101 proxy), K complexity (§112(b) proxy)              (lower is better)
U = (B + N + F + D + (1 - A) + (1 - K)) / 6.

The paper names these objectives but does not publish formulas; the definitions below are our
documented reconstruction (see docs/DESIGN.md). Each scorer also returns diagnostics that the
prompt compiler turns into targeted edit directives.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from apo import claimtext as ct
from apo.dkg import essential_elements
from apo.embed import PriorArtIndex, embed

METRICS = ["B", "N", "F", "D", "A", "K"]
INVERTED = {"A", "K"}  # lower raw value is better


def clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


@dataclass
class PatentContext:
    """Everything the scorers need to know about one patent."""

    app_id: str
    disclosure: str
    dkg: dict
    index: PriorArtIndex | None
    cfg: dict
    disclosure_lemmas: set = field(default_factory=set)
    essentials: list = field(default_factory=list)
    features: list = field(default_factory=list)

    @classmethod
    def build(cls, cfg, app_id, disclosure, dkg, index):
        doc = ct.nlp()(disclosure[:100000])
        lemmas = {t.lemma_.lower() for t in doc if t.is_alpha}
        lemmas |= {t.lower_ for t in doc if t.is_alpha}
        for e in dkg.get("entities", []):
            lemmas |= {w.lower() for w in re.findall(r"[A-Za-z]+", str(e.get("name", "")))}
        return cls(app_id=app_id, disclosure=disclosure, dkg=dkg, index=index, cfg=cfg,
                   disclosure_lemmas=lemmas, essentials=essential_elements(dkg),
                   features=list(dkg.get("inventive_features", [])))


# ----------------------------------------------------------------------------- B breadth
def score_breadth(a: ct.ClaimAnalysis, cfg: dict):
    p = cfg["metrics"]["breadth"]
    lex = ct.lexicons()
    s_len = 1.0 / (1.0 + math.exp((a.words - p["len_center"]) / p["len_scale"]))
    n_elem = len(a.elements)
    s_elem = math.exp(-max(n_elem - p["free_elements"], 0) / p["elem_scale"])
    low = a.text.lower()
    narrowing = ct.phrase_hits(low, lex["narrowing_terms"])
    n_narrow = ct.phrase_count(low, lex["narrowing_terms"]) + len(lex["unit_re"].findall(low))
    s_narrow = math.exp(-n_narrow / p["narrow_scale"])
    score = 0.5 * s_len + 0.25 * s_elem + 0.25 * s_narrow
    return score, {"words": a.words, "elements": n_elem, "narrowing_terms": narrowing,
                   "numeric_limits": lex["unit_re"].findall(low)[:5]}


# ----------------------------------------------------------------------------- N novelty
def score_novelty(a: ct.ClaimAnalysis, ctx: PatentContext):
    p = ctx.cfg["metrics"]["novelty"]
    if ctx.index is not None:
        ms = ctx.index.max_sim(a.text, ctx.app_id)
        lo, hi = p["sim_low"], p["sim_high"]
        distinct = clip((hi - ms) / max(hi - lo, 1e-6))
    else:
        ms, distinct = float("nan"), 0.5
    if ctx.features:
        units = a.elements + [a.text]
        sims = embed(ctx.cfg, ctx.features) @ embed(ctx.cfg, units).T
        best = sims.max(axis=1)
        theta = p["feature_sim"]
        retention = float(np.mean(np.clip((best - (theta - 0.2)) / 0.2, 0, 1)))
        missing = [f for f, s in zip(ctx.features, best) if s < theta]
    else:
        retention, missing = 0.5, []
    return 0.5 * distinct + 0.5 * retention, {
        "max_prior_art_sim": round(ms, 3), "distinctiveness": round(distinct, 3),
        "feature_retention": round(retention, 3), "missing_features": missing}


# ----------------------------------------------------------------------------- F fidelity
def score_fidelity(a: ct.ClaimAnalysis, ctx: PatentContext):
    p = ctx.cfg["metrics"]["fidelity"]
    # Grounding precision: are the claim's terms supported by the disclosure?
    doc = ct.nlp()(a.text)
    chunk_scores, ungrounded = [], []
    for chunk in doc.noun_chunks:
        content = [t for t in chunk if t.pos_ in ("NOUN", "PROPN", "ADJ") and t.is_alpha]
        if not content:
            continue
        ok = [t.lemma_.lower() in ctx.disclosure_lemmas or t.lower_ in ctx.disclosure_lemmas for t in content]
        frac = sum(ok) / len(ok)
        chunk_scores.append(frac)
        if frac < 1.0:
            ungrounded.append(chunk.text)
    precision = float(np.mean(chunk_scores)) if chunk_scores else 0.0
    # Essential-element recall: does the claim cover what the DKG marks as essential?
    if ctx.essentials:
        units = a.elements + [a.text]
        sims = embed(ctx.cfg, ctx.essentials) @ embed(ctx.cfg, units).T
        best = sims.max(axis=1)
        theta = p["essential_sim"]
        recall = float(np.mean(np.clip((best - (theta - 0.2)) / 0.2, 0, 1)))
        missing = [e for e, s in zip(ctx.essentials, best) if s < theta]
    else:
        recall, missing = 0.5, []
    checks = ct.format_checks(a)
    fmt = sum(checks.values()) / len(checks)
    score = 0.4 * precision + 0.4 * recall + 0.2 * fmt
    return score, {"grounding": round(precision, 3), "essential_recall": round(recall, 3),
                   "ungrounded_terms": ungrounded[:8], "missing_essentials": missing[:8],
                   "failed_format_checks": [k for k, v in checks.items() if not v]}


# ----------------------------------------------------------------------------- D detectability
def score_detectability(a: ct.ClaimAnalysis, cfg: dict):
    lex = ct.lexicons()
    obs_v = {str(v) for v in lex["observable_verbs"]}
    hid_v = {str(v) for v in lex["hidden_verbs"]}
    units = a.steps or a.elements
    per, hidden_steps = [], []
    for u in units:
        low = u.lower()
        first = low.split()[0] if low.split() else ""
        lemma = re.sub(r"(ing)$", "", first)
        verb_obs = any(first.startswith(v[: max(4, len(v) - 1)]) for v in obs_v if len(v) > 2) or lemma in obs_v
        verb_hid = any(first.startswith(v[: max(4, len(v) - 1)]) for v in hid_v if len(v) > 2) or lemma in hid_v
        noun_obs = bool(ct.phrase_hits(low, lex["observable_nouns"]))
        noun_hid = bool(ct.phrase_hits(low, lex["hidden_nouns"]))
        obs, hid = verb_obs or noun_obs, verb_hid or noun_hid
        if obs and not hid:
            s = 1.0
        elif obs and hid:
            s = 0.75
        elif hid:
            s = 0.25
            hidden_steps.append(u)
        else:
            s = 0.6
        per.append(s)
    actors = ct.phrase_hits(a.text.lower(), lex["actors"])
    penalty = cfg["metrics"]["detectability"]["actor_penalty"] * max(0, len(actors) - 1)
    score = clip((float(np.mean(per)) if per else 0.5) - penalty)
    return score, {"hidden_steps": hidden_steps[:6], "actors": actors}


# ----------------------------------------------------------------------------- A abstraction risk
def score_abstraction(a: ct.ClaimAnalysis, cfg: dict):
    lex = ct.lexicons()
    abstract_terms = lex["abstract_math"] + lex["abstract_mental"] + lex["abstract_organizing"] + lex["abstract_data"]
    units = a.elements or [a.text]
    abstract_units = []
    for u in units:
        low = u.lower()
        if ct.phrase_hits(low, abstract_terms) and not ct.phrase_hits(low, lex["technical_anchors"]):
            abstract_units.append(u)
    abs_frac = len(abstract_units) / len(units)
    low = a.text.lower()
    anchors = ct.phrase_hits(low, lex["technical_anchors"])
    improvements = ct.phrase_hits(low, lex["technical_improvement"])
    anchor_strength = min(1.0, (len(anchors) + 2 * len(improvements)) / 4)
    org = ct.phrase_hits(low, lex["abstract_organizing"])
    score = clip(0.6 * abs_frac + 0.25 * (1 - anchor_strength) + 0.15 * (1.0 if org else 0.0))
    return score, {"abstract_elements": abstract_units[:6], "technical_anchors": anchors[:8],
                   "organizing_activity_terms": org[:5]}


# ----------------------------------------------------------------------------- K complexity
def score_complexity(a: ct.ClaimAnalysis, cfg: dict):
    lex = ct.lexicons()
    low = a.text.lower()
    rel = ct.phrase_hits(low, lex["relative_terms"])
    n_rel = ct.phrase_count(low, lex["relative_terms"])
    ex = ct.phrase_hits(low, lex["exemplary_terms"])
    n_ex = ct.phrase_count(low, lex["exemplary_terms"])
    n_ab = len(a.antecedent_errors)
    struct = (max(0, (a.max_element_words - 40) / 20) + 2 * max(0, a.sentences - 1)
              + 0.5 * max(0, a.nesting - 3) + max(0, (a.words - 250) / 100))
    raw = 1.0 * n_ab + 0.6 * n_rel + 1.0 * n_ex + struct
    score = 1 - math.exp(-raw / cfg["metrics"]["complexity"]["scale"])
    return score, {"antecedent_errors": a.antecedent_errors[:8], "relative_terms": rel[:8],
                   "exemplary_terms": ex[:6], "longest_element_words": a.max_element_words,
                   "sentences": a.sentences}


# ----------------------------------------------------------------------------- utility
@dataclass
class Scores:
    raw: dict            # B..K as measured
    goodness: dict       # B,N,F,D as is; A,K inverted
    utility: float
    diag: dict

    def as_dict(self):
        return {"U": round(self.utility, 5), **{k: round(v, 5) for k, v in self.raw.items()}}


def score_claim(claim: str, ctx: PatentContext, active: list[str] | None = None) -> Scores:
    active = active or METRICS
    cfg = ctx.cfg
    a = ct.analyze(claim)
    raw, diag = {}, {}
    raw["B"], diag["B"] = score_breadth(a, cfg)
    raw["N"], diag["N"] = score_novelty(a, ctx)
    raw["F"], diag["F"] = score_fidelity(a, ctx)
    raw["D"], diag["D"] = score_detectability(a, cfg)
    raw["A"], diag["A"] = score_abstraction(a, cfg)
    raw["K"], diag["K"] = score_complexity(a, cfg)
    goodness = {k: (1 - v if k in INVERTED else v) for k, v in raw.items()}
    w = cfg["metrics"]["weights"]
    num = sum(w[k] * goodness[k] for k in active)
    den = sum(w[k] for k in active)
    return Scores(raw=raw, goodness=goodness, utility=num / den, diag=diag)


def utility_all(scores: Scores, cfg: dict) -> float:
    """U over all six metrics, used to compare conditions that optimised a subset."""
    w = cfg["metrics"]["weights"]
    return sum(w[k] * scores.goodness[k] for k in METRICS) / sum(w.values())
