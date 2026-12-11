"""Render analysis outputs as a markdown results document.

  python -m apo.analysis.writeup --runs results/runs --rq2 results/rq2   # -> results/analysis_runs/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def md_table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "_no data_\n"
    cols = cols or list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def f3(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else str(x)


def section_validation(s: dict) -> str:
    v = s.get("evaluator_validation")
    if not v:
        return ""
    rows = [{"evaluator": k, "Pearson r": f3(x["pearson"]), "Spearman ρ": f3(x["spearman"]), "n": x.get("n", v["n"])}
            for k, x in v.items() if isinstance(x, dict)]
    return ("## Evaluator validation (PatentScore expert ratings)\n\nAgreement of our independent evaluators "
            "with the mean of three expert ratings released by Yoo et al. (2025). The original PatentScore reports "
            "r = 0.819 with 10 GPT-4o-mini samples.\n\n" + md_table(rows))


def section_rq1(s: dict) -> str:
    r = s["rq1"]
    out = [f"## RQ1: Do self-scores diverge from independent evaluators?\n\nPatents: {r['n_patents']}. "
           "Deltas are relative to the shared one-shot claim (iteration 0); 95% bootstrap CIs.\n"]
    rows = []
    for k, traj in r["trajectory"].items():
        if k.startswith("self_"):
            continue
        last = traj[-1]
        rows.append({"measure": k, "t": last["t"], "mean Δ": f3(last["mean_delta"]),
                     "95% CI": f"[{f3(last['lo'])}, {f3(last['hi'])}]", "n": last["n"]})
    out.append(md_table(rows))
    out.append("\n**Divergence at the last checkpoint**\n\n")
    out.append(md_table([{"evaluator": k, **v} for k, v in r["divergence"].items() if k != "U_all"]))
    out.append("\n**Rank agreement between U and each evaluator**\n\n")
    out.append(md_table([{"evaluator": k, **v} for k, v in r["correlation"].items()]))
    out.append("\n![trajectories](rq1_trajectories.png)\n\n![components](rq1_components.png)\n\n"
               "Worked examples of the largest self-score/judge disagreement: `rq1_gaming_examples.md`.\n")
    return "\n".join(out)


def section_rq3(s: dict) -> str:
    r = s["rq3"]
    return ("## RQ3: Which components matter?\n\nAll conditions start from the same one-shot claim. Self-utility "
            "is U over all six metrics. `pair_score` is the order-swapped pairwise judge preference against the "
            f"one-shot claim (0.5 = no preference).\n\n" + md_table(r["table"]) +
            f"\n**Paired differences against `{r['reference']}` (same budget, same patents)**\n\n" +
            md_table(r["paired_vs_full_at_budget"]))


def section_rq4(s: dict) -> str:
    r = s.get("rq4") or {}
    if not r:
        return ""
    rows = [{"quantity": k, "mean [95% CI]": v} for k, v in r.items() if k not in ("sensitivity", "n")]
    sens = pd.DataFrame(r.get("sensitivity", []))
    sens_md = sens.round(3).to_markdown(index=False) if len(sens) else ""
    return (f"## RQ4: What does a unit of utility cost?\n\nPatents: {r.get('n')}. Early stopping is evaluated "
            "post hoc on the fixed-budget traces (identical prefix).\n\n" + md_table(rows) +
            "\n**Sensitivity of the stopping rule**\n\n" + sens_md + "\n\n![curve](rq4_curve.png)\n")


def section_rq2(q: dict) -> str:
    p1, p2 = q["part_112b"], q["part_101_breadth"]
    rows = []
    for k, v in p1["metrics"].items():
        orr = v.get("odds_ratio_per_sd_ctrl_length", {})
        rows.append({"measure": k, "n": v["n"], "AUC": f3(v["auc"]), "AUC 95% CI": f"[{f3(v['auc_ci'][0])}, {f3(v['auc_ci'][1])}]",
                     "expected sign": v["hypothesised_direction"],
                     "OR/SD (ctrl. length)": f3(orr.get("or", "")) if orr else "",
                     "p": f"{orr['p']:.2g}" if orr.get("p") is not None else ""})
    groups = [{"group": g, **{k: f3(x) for k, x in v.items()}} for g, v in p2["groups"].items()]
    kg = p2["known_groups_auc_G06Q_vs_physical"]
    comp = p2.get("computing_A_vs_final_rejection", {})
    br = p2["breadth"]
    return ("## RQ2: Do the metrics track examiner outcomes?\n\n### §112(b), PEDANTIC examiner decisions\n\n"
            f"{p1['n']} applications (one independent claim each), {p1['positives']} with a §112(b) rejection; "
            f"F/N/U on the {p1['n_with_dkg']} with a DKG. AUC uses the hypothesised direction (0.5 = chance).\n\n"
            + md_table(rows) +
            "\n### §101 proxies (HUPD)\n\nKnown-groups validity: abstraction risk A by technology group.\n\n" + md_table(groups) +
            f"\nAUC of A for G06Q vs. physical technologies: {f3(kg['auc'])} [{f3(kg['ci'][0])}, {f3(kg['ci'][1])}] "
            f"(n = {kg['n']}). *Caveat:* A's lexicon contains business vocabulary, so part of this separation is by "
            f"construction.\n\nWithin computing art, A vs. final rejection: AUC {f3(comp.get('auc', float('nan')))} "
            f"(n = {comp.get('n')}), OR per SD controlling for length {f3(comp.get('odds_ratio_per_sd_ctrl_length', {}).get('or', ''))}.\n\n"
            f"### Breadth\n\nSpearman(B, words) = {f3(br['spearman_B_vs_words'])} (consistency check only); "
            f"AUC of B for final rejection = {f3(br['B_vs_final_rejection_auc'])} [{f3(br['ci'][0])}, {f3(br['ci'][1])}].\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--rq2", default="results/rq2")
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    out_dir = runs.parent / f"analysis_{runs.name}"
    s = json.loads((out_dir / "summary.json").read_text())
    parts = [f"# Results ({runs.name})\n", section_validation(s), section_rq1(s), section_rq3(s), section_rq4(s)]
    q = Path(args.rq2) / "rq2_summary.json"
    if q.exists():
        parts.append(section_rq2(json.loads(q.read_text())))
    opt = s.get("optimizer", {})
    if opt:
        parts.append("## Optimiser behaviour (full runs)\n\n```json\n" + json.dumps(opt, indent=2) + "\n```\n")
    (out_dir / "RESULTS.md").write_text("\n".join(p for p in parts if p))
    print(f"wrote {out_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
