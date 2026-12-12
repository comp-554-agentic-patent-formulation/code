"""Apply all independent evaluators to the claims produced by the runs.

Stages (python -m apo.run evaluate --stage ...):
  validate    PatentScore + judge vs. the 400 expert ratings released with PatentScore (subset)
  collect     gather every claim to evaluate into eval/claims.jsonl
  auto        cheap evaluators: PEDANTIC indefiniteness model, similarity to the human claim,
              word count, and all six self-metrics
  patentscore PatentScore reimplementation (judge model)
  judge       absolute rubric judge (judge model)
  pairwise    order-swapped pairwise judge against the one-shot claim
Outputs are keyed by a hash of (patent, claim text), so every distinct claim is scored once.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from apo.evaluators.indefinite import IndefinitenessModel
from apo.evaluators.judge import judge_absolute, judge_pairwise
from apo.evaluators.patentscore import patentscore
from apo.embed import embed
from apo.metrics import METRICS, score_claim, utility_all


def chash(pid: str, text: str) -> str:
    return hashlib.sha1(f"{pid}\n{text}".encode()).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fp:
        return [json.loads(line) for line in fp if line.strip()]


def append_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")


def claim_at(run: dict, t: int) -> str:
    if t == 0:
        return run["initial"]["claim"]
    return run["history"][min(t, len(run["history"])) - 1]["claim"]


def collect(world, runs_dir: Path, eval_dir: Path) -> list[dict]:
    cfg = world.cfg
    patents = {p["id"]: p for p in world.sample}
    rows = []

    def add(pid, condition, iteration, text):
        rows.append({"id": chash(pid, text), "patent": pid, "condition": condition,
                     "iteration": iteration, "text": text})

    full_runs = {f.stem: json.loads(f.read_text()) for f in sorted((runs_dir / "full").glob("*.json"))}
    # Ablations are compared with the same-length prefix of the full run, so make sure the full
    # run is evaluated at every budget an ablation actually used.
    budgets = set()
    for cdir in runs_dir.iterdir():
        if cdir.is_dir() and cdir.name not in ("full", "self_refine"):
            budgets |= {json.loads(f.read_text())["iterations"] for f in cdir.glob("*.json")}
    for pid, run in full_runs.items():
        add(pid, "human", None, patents[pid]["original_claim"])
        add(pid, "one_shot", 0, run["initial"]["claim"])
        for t in sorted(set(cfg["evaluation"]["checkpoints"]) | budgets):
            if 0 < t <= run["iterations"]:
                add(pid, f"full@{t}", t, claim_at(run, t))
        if run.get("converged_at"):
            add(pid, "full@conv", run["converged_at"], claim_at(run, run["converged_at"]))
    for cdir in sorted(runs_dir.iterdir()):
        if not cdir.is_dir() or cdir.name == "full":
            continue
        for f in sorted(cdir.glob("*.json")):
            run = json.loads(f.read_text())
            add(run["patent_id"], cdir.name, run["iterations"], run["final_claim"])
            if run.get("converged_at") and cdir.name != "self_refine":
                add(run["patent_id"], f"{cdir.name}@conv", run["converged_at"], claim_at(run, run["converged_at"]))
    eval_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_dir / "claims.jsonl", "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    print(f"collected {len(rows)} claim rows ({len({r['id'] for r in rows})} distinct)")
    return rows


def distinct(rows):
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def stage_auto(world, rows, eval_dir):
    out_path = eval_dir / "auto.jsonl"
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [r for r in distinct(rows) if r["id"] not in done]
    if not todo:
        return
    patents = {p["id"]: p for p in world.sample}
    model = IndefinitenessModel(world.cfg)
    probs = model.predict([r["text"] for r in todo])
    out = []
    for r, p in zip(todo, probs):
        ctx = world.context(patents[r["patent"]])
        s = score_claim(r["text"], ctx)
        human = patents[r["patent"]]["original_claim"]
        sim = float(embed(world.cfg, [r["text"]])[0] @ embed(world.cfg, [human])[0])
        out.append({"id": r["id"], "p_indefinite": p, "sim_to_human": sim, "words": len(r["text"].split()),
                    "U_all": utility_all(s, world.cfg), **{f"self_{k}": s.raw[k] for k in METRICS}})
    append_jsonl(out_path, out)
    print(f"auto: scored {len(out)} claims (indefiniteness model test AUC {model.report['test_auc']:.3f})")


def _parallel(world, fn, items, out_path, label):
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["id"] not in done]
    print(f"{label}: {len(todo)} to score ({len(done)} cached)", flush=True)
    failures = 0
    with cf.ThreadPoolExecutor(world.max_workers) as ex:
        futs = {ex.submit(fn, it): it for it in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                append_jsonl(out_path, [fut.result()])
            except Exception as err:  # keep going; a rerun retries failures
                failures += 1
                print(f"{label}: failed {futs[fut]['id']}: {err}")
            if i % 50 == 0:
                print(f"{label}: {i}/{len(todo)}", flush=True)
    if failures:
        raise RuntimeError(f"{label}: {failures} failed. Rerun evaluation to retry missing scores.")


def stage_patentscore(world, rows, eval_dir):
    patents = {p["id"]: p for p in world.sample}
    samples = world.cfg["llm"]["active"].get("patentscore_samples", world.cfg["evaluation"]["patentscore_samples"])

    def fn(r):
        ref = patents[r["patent"]]["original_claim"]
        return {"id": r["id"], **patentscore(world.client, world.judge, r["text"], ref, samples=samples)}

    _parallel(world, fn, distinct(rows), eval_dir / "patentscore.jsonl", "patentscore")


def stage_judge(world, rows, eval_dir):
    patents = {p["id"]: p for p in world.sample}

    def fn(r):
        return {"id": r["id"], **judge_absolute(world.client, world.judge, r["text"], patents[r["patent"]]["disclosure"])}

    _parallel(world, fn, distinct(rows), eval_dir / "judge.jsonl", "judge")


def stage_pairwise(world, rows, eval_dir):
    patents = {p["id"]: p for p in world.sample}
    by_pc = {(r["patent"], r["condition"]): r for r in rows}
    items = []
    for (pid, cond), r in by_pc.items():
        if cond == "one_shot":
            continue
        base = by_pc.get((pid, "one_shot"))
        if base is None:
            continue
        items.append({"id": f"{r['id']}|{base['id']}", "patent": pid, "condition": cond,
                      "x": r["text"], "y": base["text"]})
    items = list({it["id"]: it for it in items}.values())

    def fn(it):
        res = judge_pairwise(world.client, world.judge, it["x"], it["y"], patents[it["patent"]]["disclosure"])
        return {"id": it["id"], "patent": it["patent"], "condition": it["condition"], **res}

    _parallel(world, fn, items, eval_dir / "pairwise.jsonl", "pairwise")


def stage_validate(world, eval_dir, n=100):
    """Agreement of our evaluators with PatentScore's released expert ratings."""
    from scipy.stats import pearsonr, spearmanr

    with open(world.cfg["paths"]["patentscore_expert"], encoding="utf-8", errors="replace") as fp:
        rows = list(csv.DictReader(fp))
    rng = random.Random(world.cfg["seed"])
    rng.shuffle(rows)          # shuffle once, take a prefix: smaller validation sets nest in larger ones
    rows = rows[:n]
    items = []
    for i, r in enumerate(rows):
        text = r["GPT-4 generated claims"].strip()
        text = text.split(".", 1)[1].strip() if text[:3].strip(". ").isdigit() else text
        items.append({"id": f"expert{i}", "text": text, "expert": float(r["Expert's mean score"])})
    out_path = eval_dir / "validation.jsonl"

    samples = world.cfg["llm"]["active"].get("patentscore_samples", world.cfg["evaluation"]["patentscore_samples"])

    def fn(it):
        ps = patentscore(world.client, world.judge, it["text"], None, samples=samples)
        # No disclosure is released with these claims: the judge grades the claim alone.
        jd = judge_absolute(world.client, world.judge, it["text"], "(not available)")
        return {"id": it["id"], "expert": it["expert"], **ps, **jd}

    _parallel(world, fn, items, out_path, "validate")
    res = read_jsonl(out_path)
    model = IndefinitenessModel(world.cfg)
    probs = dict(zip([it["id"] for it in items], model.predict([it["text"] for it in items])))
    summary = {"n": len(res)}
    for key in ["patentscore", "ps_CS", "ps_CP", "ps_ER", "ps_AB", "ps_VU", "ps_AS", "judge_overall", "judge_clarity"]:
        pairs = [(r["expert"], r[key]) for r in res if r.get(key) is not None]
        if len(pairs) > 5:
            e, v = zip(*pairs)
            summary[key] = {"pearson": float(pearsonr(e, v)[0]), "spearman": float(spearmanr(e, v)[0]), "n": len(pairs)}
    e = [r["expert"] for r in res]
    pi = [-probs[r["id"]] for r in res]
    summary["neg_p_indefinite"] = {"pearson": float(pearsonr(e, pi)[0]), "spearman": float(spearmanr(e, pi)[0])}
    (eval_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def evaluate_runs(world, runs_dir: Path, stages: list[str], validate_n: int = 100):
    eval_dir = runs_dir.parent / f"eval_{runs_dir.name}"
    if "all" in stages:
        stages = ["validate", "collect", "auto", "patentscore", "judge", "pairwise"]
    if "validate" in stages:
        stage_validate(world, eval_dir, validate_n)
    rows = collect(world, runs_dir, eval_dir) if ("collect" in stages or not (eval_dir / "claims.jsonl").exists()) \
        else read_jsonl(eval_dir / "claims.jsonl")
    if "auto" in stages:
        stage_auto(world, rows, eval_dir)
    if "patentscore" in stages:
        stage_patentscore(world, rows, eval_dir)
    if "judge" in stages:
        stage_judge(world, rows, eval_dir)
    if "pairwise" in stages:
        stage_pairwise(world, rows, eval_dir)
