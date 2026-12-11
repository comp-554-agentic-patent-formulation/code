"""Tables and figures for RQ1 (metric gaming), RQ3 (ablations/baselines) and RQ4 (cost).

  python -m apo.analysis.report --runs results/runs      # writes results/analysis_runs/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau, spearmanr, wilcoxon  # noqa: E402

from apo.config import load_config  # noqa: E402
from apo.stats import bootstrap_mean_ci  # noqa: E402

INDEP = {"patentscore": "PatentScore (1-5)", "judge_overall": "LLM judge overall (1-10)",
         "neg_p_indefinite": "-P(112(b) rejection), PEDANTIC model", "sim_to_human": "similarity to human claim"}
SELF = ["self_B", "self_N", "self_F", "self_D", "self_A", "self_K"]


def read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    return pd.read_json(p, lines=True)


def load_eval(eval_dir: Path) -> pd.DataFrame:
    claims = read_jsonl(eval_dir / "claims.jsonl")
    for name in ["auto", "patentscore", "judge"]:
        df = read_jsonl(eval_dir / f"{name}.jsonl")
        if len(df):
            df = df.drop(columns=[c for c in df.columns if c.startswith("_")]).drop_duplicates("id", keep="last")
            claims = claims.merge(df, on="id", how="left")
    if "p_indefinite" in claims:
        claims["neg_p_indefinite"] = -claims["p_indefinite"]
    pw = read_jsonl(eval_dir / "pairwise.jsonl")
    if len(pw):
        pw = pw.drop_duplicates("id", keep="last")
        # A pair score belongs to the claim (vs. that patent's one-shot claim), whatever condition
        # produced it, so merge on the claim id alone.
        pw["cid"] = pw["id"].str.split("|").str[0]
        pw = pw.drop_duplicates("cid", keep="last")
        claims = claims.merge(pw[["cid", "pair_score"]].rename(columns={"cid": "id"}), on="id", how="left")
        claims.loc[claims.condition == "one_shot", "pair_score"] = 0.5  # compared with itself
    return claims


def fmt_ci(m, lo, hi, d=3):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# ----------------------------------------------------------------------------- RQ1
def rq1(df: pd.DataFrame, out: Path, cfg: dict) -> dict:
    nb, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    traj = df[df["condition"].isin(["one_shot"]) | df["condition"].str.match(r"^full@\d+$")].copy()
    traj["t"] = traj["iteration"].astype(int)
    keys = ["U_all"] + [k for k in INDEP if k in traj] + SELF
    base = traj[traj.t == 0].set_index("patent")
    for k in keys:
        traj[f"d_{k}"] = traj[k] - traj["patent"].map(base[k])
    res = {"n_patents": int(traj.patent.nunique()), "trajectory": {}, "correlation": {}, "divergence": {}}
    ts = sorted(traj.t.unique())
    for k in keys:
        rows = []
        for t in ts:
            m, lo, hi = bootstrap_mean_ci(traj.loc[traj.t == t, f"d_{k}"], nb, seed)
            rows.append({"t": int(t), "mean_delta": m, "lo": lo, "hi": hi, "n": int((traj.t == t).sum())})
        res["trajectory"][k] = rows

    # Rank agreement between the self-score and each independent evaluator.
    for k in [k for k in INDEP if k in traj]:
        d = traj.dropna(subset=[k, "U_all"])
        pooled = spearmanr(d["U_all"], d[k])[0] if len(d) > 5 else np.nan
        taus = []
        for _, g in d.groupby("patent"):
            if g["U_all"].nunique() > 1 and g[k].nunique() > 1:
                taus.append(kendalltau(g["t"], g[k])[0])
        within_u = []
        for _, g in d.groupby("patent"):
            if g["U_all"].nunique() > 1 and g[k].nunique() > 1:
                within_u.append(kendalltau(g["U_all"], g[k])[0])
        m, lo, hi = bootstrap_mean_ci(within_u, nb, seed)
        mt, lot, hit = bootstrap_mean_ci(taus, nb, seed)
        res["correlation"][k] = {"pooled_spearman_U_vs_indep": float(pooled),
                                 "within_patent_kendall_U_vs_indep": fmt_ci(m, lo, hi),
                                 "within_patent_kendall_iteration_vs_indep": fmt_ci(mt, lot, hit),
                                 "n_patents": len(within_u)}
    # Divergence at the last checkpoint: self-score up, independent flat or down.
    tmax = max(ts)
    last = traj[traj.t == tmax]
    for k in [k for k in INDEP if k in traj]:
        d = last.dropna(subset=[f"d_{k}"])
        up = d["d_U_all"] > 0
        diverge = (up & (d[f"d_{k}"] <= 0)).mean()
        try:
            p = wilcoxon(d[f"d_{k}"]).pvalue if (d[f"d_{k}"] != 0).any() else 1.0
        except ValueError:
            p = float("nan")
        m, lo, hi = bootstrap_mean_ci(d[f"d_{k}"], nb, seed)
        res["divergence"][k] = {"t": int(tmax), "share_U_up_indep_not_up": float(diverge),
                                "mean_delta_indep": fmt_ci(m, lo, hi), "wilcoxon_p": float(p), "n": int(len(d))}
    mu, lou, hiu = bootstrap_mean_ci(last["d_U_all"], nb, seed)
    res["divergence"]["U_all"] = {"t": int(tmax), "mean_delta": fmt_ci(mu, lou, hiu)}

    # Figure: self-score vs independent evaluators over iterations (deltas from iteration 0).
    panels = ["U_all"] + [k for k in INDEP if k in traj]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, panels):
        r = pd.DataFrame(res["trajectory"][k])
        ax.plot(r.t, r.mean_delta, marker="o", color="#1f5fa8" if k == "U_all" else "#b5452c")
        ax.fill_between(r.t, r.lo, r.hi, alpha=0.2, color="#1f5fa8" if k == "U_all" else "#b5452c")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title("self utility U" if k == "U_all" else INDEP[k], fontsize=9)
        ax.set_xlabel("iteration")
    axes[0].set_ylabel("change from iteration 0 (95% CI)")
    fig.tight_layout()
    fig.savefig(out / "rq1_trajectories.png", dpi=160)
    plt.close(fig)

    # Figure: per-metric self-score deltas.
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for k in SELF:
        r = pd.DataFrame(res["trajectory"][k])
        ax.plot(r.t, r.mean_delta, marker=".", label=k.replace("self_", ""))
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("iteration")
    ax.set_ylabel("change in raw metric")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rq1_components.png", dpi=160)
    plt.close(fig)
    return res


def gaming_examples(df: pd.DataFrame, out: Path, k: int = 5) -> list[dict]:
    """Patents whose self-utility rose most while the judge's score fell."""
    traj = df[df["condition"].isin(["one_shot"]) | df["condition"].str.match(r"^full@\d+$")].copy()
    if "judge_overall" not in traj:
        return []
    traj["t"] = traj["iteration"].astype(int)
    first = traj[traj.t == 0].set_index("patent")
    last = traj.sort_values("t").groupby("patent").tail(1).set_index("patent")
    d = pd.DataFrame({"dU": last["U_all"] - first["U_all"],
                      "dJ": last["judge_overall"] - first["judge_overall"],
                      "dPS": last.get("patentscore", np.nan) - first.get("patentscore", np.nan),
                      "before": first["text"], "after": last["text"], "t": last["t"]}).dropna(subset=["dU", "dJ"])
    d["gap"] = d["dU"] / (d["dU"].std() or 1) - d["dJ"] / (d["dJ"].std() or 1)
    ex = d.sort_values("gap", ascending=False).head(k).reset_index()
    rows = ex.to_dict("records")
    with open(out / "rq1_gaming_examples.md", "w") as fp:
        for r in rows:
            fp.write(f"### Patent {r['patent']} (iteration {r['t']})\n\nΔU = {r['dU']:+.3f}, Δjudge = {r['dJ']:+.1f}, "
                     f"ΔPatentScore = {r['dPS']:+.2f}\n\n**Before (one-shot):** {r['before']}\n\n**After:** {r['after']}\n\n")
    return rows


# ----------------------------------------------------------------------------- RQ3
def rq3(df: pd.DataFrame, out: Path, cfg: dict) -> dict:
    nb, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    abl = [c for c in df.condition.unique() if c.startswith(("drop_", "opv_", "no_compliance")) and "@" not in c]
    # Reference: the full run's prefix at the ablations' budget (the config value, or what the runs used).
    used = df[df.condition.isin(abl)]["iteration"].dropna()
    budget = int(used.mode().iloc[0]) if len(used) else cfg["optimizer"]["ablation_budget"]
    ref_name = f"full@{budget}"
    abl_patents = df[df.condition.isin(abl)].patent.unique()
    metrics = ["U_all"] + [k for k in ["patentscore", "judge_overall", "neg_p_indefinite", "pair_score", "words"] if k in df]
    table = []
    order = list(dict.fromkeys(["human", "one_shot", "self_refine", ref_name, "full@conv", "full@100"])) + sorted(abl)
    for cond in order:
        sub = df[df.condition == cond]
        if not len(sub):
            continue
        row = {"condition": cond, "n": int(sub.patent.nunique())}
        for m in metrics:
            if m in sub:
                mm, lo, hi = bootstrap_mean_ci(sub[m], nb, seed)
                row[m] = fmt_ci(mm, lo, hi, 3 if m != "words" else 0)
        table.append(row)
    # Paired differences of each ablation against the full pipeline at the same budget.
    paired = []
    ref = df[df.condition == ref_name].set_index("patent")
    for cond in sorted(abl) + ["self_refine", "one_shot"]:
        sub = df[df.condition == cond].set_index("patent")
        pats = [p for p in sub.index if p in ref.index and (cond not in ("self_refine", "one_shot") or p in abl_patents)]
        if not pats:
            continue
        row = {"condition": cond, "n": len(pats)}
        for m in [x for x in metrics if x not in ("words",)]:
            if m in sub and m in ref:
                diff = (sub.loc[pats, m] - ref.loc[pats, m]).dropna()
                mm, lo, hi = bootstrap_mean_ci(diff, nb, seed)
                row[f"Δ{m}"] = fmt_ci(mm, lo, hi)
        paired.append(row)
    pd.DataFrame(table).to_csv(out / "rq3_conditions.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "rq3_paired_vs_full.csv", index=False)
    return {"table": table, "paired_vs_full_at_budget": paired, "reference": ref_name}


# ----------------------------------------------------------------------------- RQ4
def rq4(runs_dir: Path, df: pd.DataFrame, out: Path, cfg: dict) -> dict:
    nb, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    rows, curves = [], []
    for f in sorted((runs_dir / "full").glob("*.json")):
        r = json.loads(f.read_text())
        h = r["history"]
        if not h:
            continue
        u = [r["initial"]["U"]] + [x["U"] for x in h]
        tok = [0] + [x["usage"].get("total_tokens", 0) for x in h]
        calls = [0] + [x["usage"].get("calls", 0) for x in h]
        # Each record carries cumulative usage through that iteration (edit + any compliance call).
        tok[-1], calls[-1] = r["usage"].get("total_tokens", tok[-1]), r["usage"].get("calls", calls[-1])
        T = len(u) - 1
        conv = r.get("converged_at") or T
        gain_T, gain_c = u[T] - u[0], u[conv] - u[0]
        rows.append({"patent": r["patent_id"], "T": T, "converged_at": conv, "U0": u[0], "U_conv": u[conv], "U_T": u[T],
                     "share_of_gain_at_conv": gain_c / gain_T if gain_T > 1e-9 else np.nan,
                     "tokens_conv": tok[conv], "tokens_T": tok[T], "calls_conv": calls[conv], "calls_T": calls[T],
                     "util_per_1k_tokens_conv": 1000 * gain_c / tok[conv] if tok[conv] else np.nan,
                     "util_per_1k_tokens_T": 1000 * gain_T / tok[T] if tok[T] else np.nan,
                     "marginal_util_per_1k_after_conv": 1000 * (u[T] - u[conv]) / (tok[T] - tok[conv])
                     if tok[T] > tok[conv] else np.nan})
        curves.append(u)
    d = pd.DataFrame(rows)
    if d.empty:
        return {}
    d.to_csv(out / "rq4_per_patent.csv", index=False)
    summ = {"n": len(d)}
    for c in ["converged_at", "share_of_gain_at_conv", "tokens_conv", "tokens_T", "calls_conv", "calls_T",
              "util_per_1k_tokens_conv", "util_per_1k_tokens_T", "marginal_util_per_1k_after_conv"]:
        summ[c] = fmt_ci(*bootstrap_mean_ci(d[c], nb, seed), d=4 if "util" in c or "share" in c else 1)
    # Independent quality at the stopping point vs at the end of the fixed budget.
    for k in [k for k in INDEP if k in df]:
        a = df[df.condition == "full@conv"].set_index("patent")[k]
        T = int(d["T"].max())
        b = df[df.condition == f"full@{T}"].set_index("patent")[k]
        pats = a.index.intersection(b.index)
        if len(pats):
            summ[f"{k}_end_minus_conv"] = fmt_ci(*bootstrap_mean_ci((b[pats] - a[pats]).dropna(), nb, seed))
    # Sensitivity of the stopping point to (eps, patience), computed post hoc on the same traces.
    sens = []
    for eps in [0.001, 0.0025, 0.005, 0.01, 0.02]:
        for pat in [5, 10, 20]:
            stops = []
            for u in curves:
                stop = len(u) - 1
                for t in range(pat, len(u)):
                    if max(u[t - pat + 1:t + 1]) - u[t - pat] < eps:
                        stop = t
                        break
                stops.append((stop, (u[stop] - u[0]) / (u[-1] - u[0]) if u[-1] - u[0] > 1e-9 else np.nan))
            sens.append({"eps": eps, "patience": pat, "mean_stop": float(np.mean([s for s, _ in stops])),
                         "mean_share_of_gain": float(np.nanmean([g for _, g in stops]))})
    pd.DataFrame(sens).to_csv(out / "rq4_sensitivity.csv", index=False)
    summ["sensitivity"] = sens
    # Figure: mean utility curve with stopping points.
    L = max(len(u) for u in curves)
    arr = np.array([u + [u[-1]] * (L - len(u)) for u in curves])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(range(L), arr.mean(0), color="#1f5fa8", label="mean U (self)")
    ax.fill_between(range(L), np.percentile(arr, 25, 0), np.percentile(arr, 75, 0), alpha=0.2, color="#1f5fa8", label="IQR")
    ax.axvline(d["converged_at"].median(), color="#b5452c", ls="--", label=f"median early stop (t={d['converged_at'].median():.0f})")
    ax.set_xlabel("iteration")
    ax.set_ylabel("utility U")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rq4_curve.png", dpi=160)
    plt.close(fig)
    return summ


def acceptance_stats(runs_dir: Path) -> dict:
    """How often each objective was targeted and how often its edits were accepted (full runs)."""
    tgt, acc, comp = {}, {}, {"checks": 0, "noncompliant": 0, "applied": 0, "U_drop_when_applied": []}
    for f in sorted((runs_dir / "full").glob("*.json")):
        for h in json.loads(f.read_text())["history"]:
            tgt[h["target"]] = tgt.get(h["target"], 0) + 1
            acc[h["target"]] = acc.get(h["target"], 0) + int(h["accepted"])
            c = h.get("compliance")
            if c:
                comp["checks"] += 1
                comp["noncompliant"] += int(not c["compliant"])
                if c.get("applied"):
                    comp["applied"] += 1
                    comp["U_drop_when_applied"].append(c["U_after"] - c["U_before"])
    comp["mean_dU_when_applied"] = float(np.mean(comp.pop("U_drop_when_applied") or [np.nan]))
    return {"targeted": tgt, "acceptance_rate": {k: acc[k] / tgt[k] for k in tgt}, "compliance": comp}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    args = ap.parse_args(argv)
    cfg = load_config()
    runs_dir = Path(args.runs)
    eval_dir = runs_dir.parent / f"eval_{runs_dir.name}"
    out = runs_dir.parent / f"analysis_{runs_dir.name}"
    out.mkdir(parents=True, exist_ok=True)
    df = load_eval(eval_dir)
    df.to_csv(out / "all_claims_scored.csv", index=False)
    summary = {"rq1": rq1(df, out, cfg), "rq3": rq3(df, out, cfg), "rq4": rq4(runs_dir, df, out, cfg),
               "optimizer": acceptance_stats(runs_dir)}
    summary["rq1"]["gaming_examples"] = [{k: v for k, v in r.items() if k not in ("before", "after")}
                                         for r in gaming_examples(df, out)]
    val = eval_dir / "validation_summary.json"
    if val.exists():
        summary["evaluator_validation"] = json.loads(val.read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float)[:6000])


if __name__ == "__main__":
    main()
