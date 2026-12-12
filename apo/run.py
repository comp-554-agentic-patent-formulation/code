"""Experiment runner.

  python -m apo.run prepare                       # corpus, index, sample, DKGs, initial drafts
  python -m apo.run optimize --conditions full     # one or more conditions (comma separated)
  python -m apo.run optimize --conditions all      # everything for RQ1/RQ3/RQ4
  python -m apo.run evaluate                       # independent evaluators on run outputs
  python -m apo.run pilot                          # tiny end-to-end smoke run

Each (condition, patent) result is one JSON file, so an interrupted job resumes where it
stopped. Use --profile local|nots|openai to choose the model endpoints.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import traceback
from pathlib import Path

from apo.baselines import self_refine
from apo.config import load_config
from apo.context import World
from apo.dkg import draft_claim
from apo.metrics import METRICS
from apo.optimizer import optimize


def conditions(cfg: dict) -> dict:
    """Condition name -> optimiser keyword arguments. 'full' runs the fixed 100-iteration budget
    (RQ1, RQ4); the RQ3 variants run the shorter fixed ablation budget and are compared with the
    same-length prefix of 'full'."""
    budget = cfg["optimizer"]["ablation_budget"]
    out = {"full": {"max_iters": cfg["optimizer"]["max_iters"]}}
    for m in METRICS:
        out[f"drop_{m}"] = {"active": [x for x in METRICS if x != m], "max_iters": budget}
    out["opv_round_robin"] = {"policy": "round_robin", "max_iters": budget}
    out["opv_random"] = {"policy": "random", "max_iters": budget}
    out["no_compliance"] = {"compliance": False, "max_iters": budget}
    out["self_refine"] = {}
    return out


ABLATIONS = [f"drop_{m}" for m in METRICS] + ["opv_round_robin", "opv_random", "no_compliance"]


def initial_claims(world: World, patents: list[dict]) -> dict:
    """One shared one-shot draft per patent: the starting point of every condition."""
    path = Path(world.cfg["paths"]["processed"]) / f"initial_claims_{world.generator.model.replace('/', '_').replace(':', '_')}.jsonl"
    have = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            have[r["id"]] = r
    todo = [p for p in patents if p["id"] not in have]

    def work(p):
        ctx = world.context(p)
        claim, usage = draft_claim(world.client, world.generator, ctx.dkg, p["disclosure"], seed=world.cfg["seed"])
        return {"id": p["id"], "claim": claim, "usage": usage.as_dict(), "dkg_usage": ctx.dkg.get("_usage")}

    with cf.ThreadPoolExecutor(world.max_workers) as ex:
        for r in ex.map(work, todo):
            have[r["id"]] = r
            with open(path, "a") as fp:
                fp.write(json.dumps(r) + "\n")
    return have


def run_one(world: World, patent: dict, cond: str, kwargs: dict, init: dict, out_dir: Path, overrides: dict):
    path = out_dir / cond / f"{patent['id']}.json"
    if path.exists():
        return "skip"
    ctx = world.context(patent)
    seed = world.cfg["seed"] + int(patent["id"]) % 100000
    t0 = time.time()
    if cond == "self_refine":
        res = self_refine(ctx, init["claim"], world.client, world.generator, world.cfg,
                          world.cfg["baselines"]["self_refine_max_iters"], seed)
    else:
        kw = {**kwargs, **overrides}
        res = optimize(ctx, init["claim"], world.client, world.generator, world.cfg, cond, seed=seed, **kw)
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["generator"] = world.generator.model
    res["one_shot_usage"] = init["usage"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, path)
    return "done"


def cmd_optimize(world: World, conds: list[str], n_main: int, n_ablation: int, out_dir: Path, overrides: dict):
    table = conditions(world.cfg)
    patents = world.sample[:n_main]
    inits = initial_claims(world, patents)
    jobs = []
    for cond in conds:
        pats = patents[:n_ablation] if cond in ABLATIONS else patents
        jobs += [(p, cond) for p in pats]
    print(f"{len(jobs)} jobs over {len(conds)} conditions -> {out_dir}", flush=True)
    done = 0
    failed = 0
    with cf.ThreadPoolExecutor(world.max_workers) as ex:
        futs = {ex.submit(run_one, world, p, c, table[c], inits[p["id"]], out_dir, overrides): (p["id"], c)
                for p, c in jobs}
        for fut in cf.as_completed(futs):
            pid, c = futs[fut]
            try:
                status = fut.result()
            except Exception:
                failed += 1
                status = "ERROR"
                traceback.print_exc()
            done += 1
            print(f"[{done}/{len(jobs)}] {c} {pid} {status}", flush=True)
    if failed:
        raise RuntimeError(f"{failed} jobs failed. Rerun the same command to retry missing jobs.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "optimize", "evaluate", "pilot"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--conditions", default="all")
    ap.add_argument("--n", type=int, default=None, help="patents for main conditions")
    ap.add_argument("--n-ablation", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None, help="override every condition's budget (debug)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stage", default="all", help="evaluate: comma list of stages")
    ap.add_argument("--validate-n", type=int, default=None, help="expert-rated claims for evaluator validation")
    ap.add_argument("--patentscore-samples", type=int, help="samples per component for scoring and validation")
    args = ap.parse_args(argv)

    cfg = load_config(profile=args.profile)
    if args.patentscore_samples is not None:
        if args.patentscore_samples < 1:
            ap.error("--patentscore-samples must be positive")
        cfg["llm"]["active"]["patentscore_samples"] = args.patentscore_samples
    world = World(cfg)
    n_main = args.n or cfg["data"]["n_main"]
    n_abl = min(args.n_ablation or cfg["data"]["n_ablation"], n_main)
    out_dir = Path(args.out or cfg["paths"]["runs"])
    overrides = {"max_iters": args.max_iters} if args.max_iters else {}

    if args.command == "prepare":
        initial_claims(world, world.sample[:n_main])
        print(f"prepared {n_main} patents (DKG + initial drafts)")
    elif args.command == "optimize":
        conds = list(conditions(cfg)) if args.conditions == "all" else args.conditions.split(",")
        cmd_optimize(world, conds, n_main, n_abl, out_dir, overrides)
    elif args.command == "pilot":
        out = Path(args.out or Path(cfg["paths"]["runs"]).parent / "pilot")
        cmd_optimize(world, list(conditions(cfg)), args.n or cfg["data"]["n_pilot"],
                     args.n_ablation or 2, out, {"max_iters": args.max_iters or 12})
    elif args.command == "evaluate":
        from apo.evaluators.run_eval import evaluate_runs
        evaluate_runs(world, out_dir, args.stage.split(","),
                      args.validate_n or cfg["evaluation"]["validate_n"])


if __name__ == "__main__":
    sys.exit(main())
