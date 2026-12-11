"""RQ2 - external validity of the self-metrics against real examination outcomes.

Part 1 (§112(b)): PEDANTIC claims carry the examiner's indefiniteness decision. Does the K
  metric (and its antecedent-basis component, and F) separate rejected from unrejected claims?
Part 2 (§101): no rejection-level labels without a USPTO API key, so two exploratory proxies:
  (a) known-groups validity: A should be higher for business-method claims (CPC G06Q, the art
      most affected by Alice) than for physical technologies;
  (b) within computing art (G06/H04L), association of A with the final decision in HUPD.
Part 3 (breadth): B against claim length (Marco et al.) and against the grant decision.

All findings are correlational. F and N need a DKG per application (one LLM call each); use
--dkg on the cluster, or a small --n-dkg locally.

  python -m apo.rq2 [--profile nots] [--n-pedantic 1500] [--n-dkg 1500] [--n-hupd 3000]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
from pathlib import Path

import numpy as np

from apo.claimtext import analyze
from apo.config import load_config
from apo.context import World
from apo.dkg import extract_dkg
from apo.evaluators.indefinite import load_pedantic
from apo.metrics import (PatentContext, score_abstraction, score_breadth, score_claim, score_complexity,
                         score_detectability)
from apo.stats import auc_ci, logit_or


def pedantic_disclosure(app: dict, max_words: int) -> str:
    paras = []
    for sec in app.get("specification", []):
        head = (sec.get("heading") or "").lower()
        if "claim" in head or "reference" in head or "related application" in head:
            continue
        paras += sec.get("paragraphs", [])
    return " ".join(" ".join(paras).split()[:max_words])


def programmatic(text: str, cfg: dict) -> dict:
    a = analyze(text)
    out = {"words": a.words, "antecedent_errors": len(a.antecedent_errors)}
    out["B"], _ = score_breadth(a, cfg)
    out["D"], _ = score_detectability(a, cfg)
    out["A"], _ = score_abstraction(a, cfg)
    out["K"], kd = score_complexity(a, cfg)
    out["relative_terms"] = len(kd["relative_terms"])
    out["exemplary_terms"] = len(kd["exemplary_terms"])
    return out


def part_112(world: World, n: int, n_dkg: int, out_dir: Path) -> dict:
    cfg = world.cfg
    rows = load_pedantic(cfg["paths"]["pedantic"])
    rng = random.Random(cfg["seed"])
    # One independent claim per application, so applications are independent units.
    by_app = {}
    for r in rows:
        if r["app"] not in by_app or (r["indefinite"] and not by_app[r["app"]]["indefinite"]):
            by_app[r["app"]] = r
    pool = list(by_app.values())
    rng.shuffle(pool)
    pool = pool[:n]
    for r in pool:
        r.update(programmatic(r["text"], cfg))

    # F and N need the disclosure graph: a random subset gets a DKG.
    apps = {}
    with open(cfg["paths"]["pedantic"]) as fp:
        want = {r["app"] for r in pool[:n_dkg]}
        for line in fp:
            a = json.loads(line)
            if a["number"] in want:
                apps[a["number"]] = a
    dkg_dir = Path(cfg["paths"]["processed"]) / "dkg_pedantic" / world.generator.model.replace("/", "_").replace(":", "_")
    dkg_dir.mkdir(parents=True, exist_ok=True)

    def with_dkg(r):
        app = apps[r["app"]]
        disc = pedantic_disclosure(app, cfg["data"]["disclosure_max_words"])
        path = dkg_dir / f"{r['app']}.json"
        if path.exists():
            dkg = json.loads(path.read_text())
        else:
            dkg, _ = extract_dkg(world.client, world.generator, disc, seed=cfg["seed"])
            path.write_text(json.dumps(dkg))
        ctx = PatentContext.build(cfg, f"pedantic-{r['app']}", disc, dkg, world.index)
        s = score_claim(r["text"], ctx)
        return r["app"], {"F": s.raw["F"], "N": s.raw["N"], "U": s.utility}

    if n_dkg:
        with cf.ThreadPoolExecutor(world.max_workers) as ex:
            res = dict(ex.map(with_dkg, pool[:n_dkg]))
        for r in pool:
            r.update(res.get(r["app"], {}))

    y = np.array([r["indefinite"] for r in pool])
    logw = np.log([max(r["words"], 1) for r in pool])
    summary = {"n": len(pool), "positives": int(y.sum()), "n_with_dkg": n_dkg, "metrics": {}}
    for key, direction in [("K", 1), ("antecedent_errors", 1), ("relative_terms", 1), ("exemplary_terms", 1),
                           ("words", 1), ("F", -1), ("N", -1), ("U", -1), ("B", 1), ("A", 1), ("D", 1)]:
        sel = [i for i, r in enumerate(pool) if r.get(key) is not None]
        if len(sel) < 30:
            continue
        x = np.array([pool[i][key] for i in sel], dtype=float)
        yy = y[sel]
        auc, lo, hi = auc_ci(yy, direction * x, cfg["evaluation"]["bootstrap"], cfg["seed"])
        entry = {"n": len(sel), "auc": auc, "auc_ci": [lo, hi], "hypothesised_direction": "+" if direction > 0 else "-",
                 "mean_indefinite": float(x[yy == 1].mean()), "mean_definite": float(x[yy == 0].mean())}
        if key != "words":
            entry["odds_ratio_per_sd_ctrl_length"] = logit_or(yy, x, logw[sel])
        summary["metrics"][key] = entry
    with open(out_dir / "rq2_112b_rows.jsonl", "w") as fp:
        for r in pool:
            fp.write(json.dumps({k: v for k, v in r.items() if k != "text"}) + "\n")
    return summary


def part_101_and_breadth(world: World, n: int, out_dir: Path) -> dict:
    cfg = world.cfg
    rng = random.Random(cfg["seed"] + 1)
    pool = [r for r in world.corpus if r["decision"] in ("ACCEPTED", "REJECTED") and len(r["first_claim"].split()) >= 15]
    rng.shuffle(pool)
    pool = pool[:n]
    rows = []
    for r in pool:
        m = programmatic(r["first_claim"], cfg)
        cpc = r["cpc"]
        if cpc.startswith("G06Q"):
            group = "G06Q business methods"
        elif cpc.startswith(("G06F", "G06N", "G06K", "G06T", "H04L", "H04W", "H04N")):
            group = "other computing / communication"
        elif cpc[:1] in "ABCDEF" or cpc.startswith(("H01", "H02", "H03", "H05")):
            group = "physical technologies"
        else:
            group = "other"
        rows.append({"app": r["app"], "cpc": cpc, "group": group, "rejected": int(r["decision"] == "REJECTED"),
                     "method": int(r["first_claim_is_method"]), **m})
    with open(out_dir / "rq2_hupd_rows.jsonl", "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")

    out = {"n": len(rows), "groups": {}}
    for g in ["G06Q business methods", "other computing / communication", "physical technologies", "other"]:
        a = np.array([r["A"] for r in rows if r["group"] == g])
        if len(a):
            out["groups"][g] = {"n": int(len(a)), "mean_A": float(a.mean()), "sd_A": float(a.std()),
                                "rejection_rate": float(np.mean([r["rejected"] for r in rows if r["group"] == g]))}
    yq = np.array([1 if r["group"] == "G06Q business methods" else 0 for r in rows
                   if r["group"] in ("G06Q business methods", "physical technologies")])
    xq = np.array([r["A"] for r in rows if r["group"] in ("G06Q business methods", "physical technologies")])
    auc, lo, hi = auc_ci(yq, xq, cfg["evaluation"]["bootstrap"], cfg["seed"])
    out["known_groups_auc_G06Q_vs_physical"] = {"auc": auc, "ci": [lo, hi], "n": int(len(yq))}

    comp = [r for r in rows if r["group"] in ("G06Q business methods", "other computing / communication")]
    if len(comp) > 50:
        y = np.array([r["rejected"] for r in comp])
        x = np.array([r["A"] for r in comp])
        auc, lo, hi = auc_ci(y, x, cfg["evaluation"]["bootstrap"], cfg["seed"])
        out["computing_A_vs_final_rejection"] = {
            "n": len(comp), "rejected": int(y.sum()), "auc": auc, "ci": [lo, hi],
            "odds_ratio_per_sd_ctrl_length": logit_or(y, x, np.log([r["words"] for r in comp]))}

    y = np.array([r["rejected"] for r in rows])
    b = np.array([r["B"] for r in rows])
    w = np.array([r["words"] for r in rows])
    from scipy.stats import spearmanr

    auc, lo, hi = auc_ci(y, b, cfg["evaluation"]["bootstrap"], cfg["seed"])
    out["breadth"] = {"spearman_B_vs_words": float(spearmanr(b, w)[0]),
                      "B_vs_final_rejection_auc": auc, "ci": [lo, hi],
                      "note": "B is built partly from word count, so the first number is a consistency check, not validation"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--n-pedantic", type=int, default=1500)
    ap.add_argument("--n-dkg", type=int, default=200)
    ap.add_argument("--n-hupd", type=int, default=4000)
    ap.add_argument("--out", default="results/rq2")
    args = ap.parse_args(argv)
    world = World(load_config(profile=args.profile))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"part_112b": part_112(world, args.n_pedantic, args.n_dkg, out_dir),
               "part_101_breadth": part_101_and_breadth(world, args.n_hupd, out_dir)}
    (out_dir / "rq2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
