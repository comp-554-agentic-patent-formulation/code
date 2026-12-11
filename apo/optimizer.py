"""Score-guided claim optimisation loop (OPV orchestrator, prompt compiler, editor, compliance agent).

Implemented as a LangGraph state machine:

    select (OPV) -> compile (directive) -> edit (LLM) -> evaluate (score + accept/reject)
         ^                                                     |
         +------------- check (convergence) <- comply (every k) +

Heavy, non-serialisable objects (patent context, LLM client) travel in the run config, not in
the graph state.
"""

from __future__ import annotations

import random
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from apo.dkg import dkg_summary
from apo.llm import Endpoint, LLMClient, Usage, clean_claim, parse_json
from apo.metrics import METRICS, PatentContext, score_claim, utility_all

NAMES = {"B": "breadth", "N": "novelty preservation", "F": "formulation fidelity",
         "D": "detectability", "A": "abstraction risk", "K": "complexity"}


# ----------------------------------------------------------------------------- OPV policies
def opv_priorities(goodness: dict, active: list[str], weights: dict, fails: dict, decay: float) -> dict:
    """Optimization Priority Vector: weighted deficit, decayed after repeated failed attempts."""
    return {m: weights[m] * (1 - goodness[m]) * (decay ** fails.get(m, 0)) for m in active}


def select_objective(policy: str, state: dict, active: list[str], cfg: dict, rng: random.Random) -> tuple[str, dict]:
    if policy == "round_robin":
        return active[state["iteration"] % len(active)], {}
    if policy == "random":
        return rng.choice(active), {}
    pri = opv_priorities(state["goodness"], active, cfg["metrics"]["weights"], state["fails"],
                         cfg["optimizer"]["stagnation_decay"])
    target = max(active, key=lambda m: (pri[m], -active.index(m)))
    return target, {k: round(v, 4) for k, v in pri.items()}


# ----------------------------------------------------------------------------- prompt compiler
def _fmt(items, limit=6) -> str:
    items = [str(i) for i in items if str(i).strip()][:limit]
    return "; ".join(f'"{i}"' for i in items) if items else "none detected"


def compile_directive(target: str, diag: dict, ctx: PatentContext) -> str:
    d = diag[target]
    feats = _fmt(ctx.features, 4)
    if target == "B":
        genus = [f"{e['name']} -> {e['genus']}" for e in ctx.dkg.get("entities", []) if e.get("genus")]
        return (f"OBJECTIVE: increase BREADTH (broadest reasonable interpretation). The claim has {d['words']} words "
                f"and {d['elements']} elements. Narrowing language found: {_fmt(d['narrowing_terms'])}; numeric limits: "
                f"{_fmt(d['numeric_limits'])}. Remove or generalise limitations that are not needed to distinguish the "
                f"invention, and replace specific terms with supported generic terms (e.g. {_fmt(genus, 5)}). "
                f"Keep these inventive features: {feats}.")
    if target == "N":
        return (f"OBJECTIVE: preserve NOVELTY. Similarity to the closest reference claim is {d['max_prior_art_sim']}. "
                f"Inventive features not clearly recited: {_fmt(d['missing_features'])}. Make the distinguishing "
                f"features explicit so the claim reads less like conventional art, without adding unsupported matter.")
    if target == "F":
        return (f"OBJECTIVE: improve FORMULATION FIDELITY to the disclosure. Terms not supported by the disclosure: "
                f"{_fmt(d['ungrounded_terms'])}. Essential elements of the invention that are missing: "
                f"{_fmt(d['missing_essentials'])}. Formal problems: {_fmt(d['failed_format_checks'])}. Use the "
                f"disclosure's own terminology.")
    if target == "D":
        return (f"OBJECTIVE: improve DETECTABILITY of infringement. Steps that happen inside a system and could not be "
                f"observed by inspecting a competitor's product: {_fmt(d['hidden_steps'])}. Actors recited: "
                f"{_fmt(d['actors'])}. Recast steps in terms of observable inputs, outputs or physical acts and keep "
                f"a single performing actor.")
    if target == "A":
        return (f"OBJECTIVE: reduce ABSTRACTION RISK (35 U.S.C. 101). Elements that read as abstract ideas (mathematical "
                f"concepts, mental steps, organising human activity, generic data handling): "
                f"{_fmt(d['abstract_elements'])}. Technical anchors already present: {_fmt(d['technical_anchors'])}. "
                f"Tie these elements to the specific technical means in the disclosure and state the technical effect.")
    if target == "K":
        return (f"OBJECTIVE: reduce COMPLEXITY and indefiniteness (35 U.S.C. 112(b)). Terms lacking antecedent basis: "
                f"{_fmt(d['antecedent_errors'])}. Relative or subjective terms: {_fmt(d['relative_terms'])}. Exemplary "
                f"or optional language: {_fmt(d['exemplary_terms'])}. Longest element: {d['longest_element_words']} "
                f"words. Fix antecedent basis, replace vague terms with definite ones, and simplify long clauses.")
    raise ValueError(target)


EDIT_SYSTEM = "You are a US patent attorney revising independent claim 1 of an application."
EDIT_PROMPT = """{directive}

Make a targeted revision that addresses this objective. Rules: keep it a single-sentence independent method claim with a preamble and "comprising:"; keep every "the X" supported by an earlier "a X"; do not add matter that the disclosure does not support.
Output only the revised claim text, with no numbering or commentary.

CURRENT CLAIM:
{claim}

INVENTION SUMMARY (knowledge graph):
{dkg}

DISCLOSURE EXCERPT:
{excerpt}"""

COMPLY_SYSTEM = "You are a patent examiner's assistant checking a claim for formal compliance. Reply with JSON only."
COMPLY_PROMPT = """Check this independent method claim for formal compliance:
1. one sentence with a preamble, the transition "comprising", and gerund method steps;
2. antecedent basis: every "the/said X" was introduced earlier with "a/an X";
3. no references to other claims, figures or reference numerals in parentheses;
4. every element is supported by the disclosure summary below;
5. no vague, relative or optional wording ("substantially", "such as", "and/or", "preferably").

Reply as JSON: {{"compliant": true or false, "issues": [short strings], "revised_claim": "the corrected claim if not compliant, otherwise empty"}}. A revision must fix only the issues and change nothing else.

CLAIM:
{claim}

DISCLOSURE SUMMARY:
{dkg}"""


class LoopState(TypedDict, total=False):
    patent_id: str
    condition: str
    iteration: int
    claim: str
    scores: dict
    goodness: dict
    utility: float
    utility_all: float
    diag: dict
    fails: dict
    target: str
    priorities: dict
    directive: str
    candidate: str
    history: list
    u_trace: list
    usage: dict
    converged_at: int | None
    done: bool


def _usage_add(state_usage: dict, u: Usage) -> dict:
    out = dict(state_usage)
    for k, v in u.as_dict().items():
        if k != "seconds":
            out[k] = out.get(k, 0) + v
    out["seconds"] = round(out.get("seconds", 0) + u.seconds, 2)
    return out


def build_graph():
    def env(config) -> dict:
        return config["configurable"]

    def select(state: LoopState, config) -> dict:
        e = env(config)
        target, pri = select_objective(e["policy"], state, e["active"], e["cfg"], e["rng"])
        return {"target": target, "priorities": pri}

    def compile_(state: LoopState, config) -> dict:
        return {"directive": compile_directive(state["target"], state["diag"], env(config)["ctx"])}

    def edit(state: LoopState, config) -> dict:
        e = env(config)
        ctx: PatentContext = e["ctx"]
        prompt = EDIT_PROMPT.format(directive=state["directive"], claim=state["claim"],
                                    dkg=dkg_summary(ctx.dkg, 1500), excerpt=e["excerpt"])
        res = e["client"].chat(e["generator"], [{"role": "system", "content": EDIT_SYSTEM},
                                                {"role": "user", "content": prompt}],
                               temperature=e["cfg"]["llm"]["edit_temperature"],
                               seed=e["seed"] + 1000 * state["iteration"], max_tokens=700)
        return {"candidate": clean_claim(res.text), "usage": _usage_add(state["usage"], res.usage)}

    def evaluate(state: LoopState, config) -> dict:
        e = env(config)
        cand = state["candidate"]
        rec = {"iter": state["iteration"] + 1, "target": state["target"], "priorities": state["priorities"],
               "candidate": cand}
        if len(cand.split()) < 8:  # empty or broken output
            new = None
        else:
            new = score_claim(cand, e["ctx"], e["active"])
        accept = new is not None and new.utility > state["utility"] + 1e-9
        fails = dict(state["fails"])
        out: dict[str, Any] = {}
        if accept:
            fails[state["target"]] = 0
            out.update(claim=cand, scores=new.raw, goodness=new.goodness, utility=new.utility,
                       utility_all=utility_all(new, e["cfg"]), diag=new.diag)
        else:
            fails[state["target"]] = fails.get(state["target"], 0) + 1
        rec.update(accepted=accept, candidate_scores=new.as_dict() if new else None)
        out.update(fails=fails, iteration=state["iteration"] + 1)
        cur = {**state, **out}
        rec.update(claim=cur["claim"], U=cur["utility"], U_all=cur["utility_all"],
                   scores={k: round(v, 5) for k, v in cur["scores"].items()}, usage=dict(state["usage"]))
        out["history"] = state["history"] + [rec]
        out["u_trace"] = state["u_trace"] + [cur["utility"]]
        return out

    def comply(state: LoopState, config) -> dict:
        e = env(config)
        ctx: PatentContext = e["ctx"]
        res = e["client"].chat(e["generator"], [{"role": "system", "content": COMPLY_SYSTEM},
                                                {"role": "user", "content": COMPLY_PROMPT.format(
                                                    claim=state["claim"], dkg=dkg_summary(ctx.dkg, 1500))}],
                               temperature=0.0, seed=e["seed"] + 7, max_tokens=900, json_mode=True)
        usage = _usage_add(state["usage"], res.usage)
        verdict = parse_json(res.text) or {}
        out: dict[str, Any] = {"usage": usage}
        event = {"compliant": bool(verdict.get("compliant", True)), "issues": verdict.get("issues", [])}
        revised = clean_claim(str(verdict.get("revised_claim") or ""))
        if not event["compliant"] and len(revised.split()) >= 8 and revised != state["claim"]:
            # The compliance agent is a guardrail: its repair is applied even if U drops.
            new = score_claim(revised, ctx, e["active"])
            event.update(applied=True, U_before=round(state["utility"], 5), U_after=round(new.utility, 5))
            out.update(claim=revised, scores=new.raw, goodness=new.goodness, utility=new.utility,
                       utility_all=utility_all(new, e["cfg"]), diag=new.diag)
            u_trace = list(state["u_trace"])
            u_trace[-1] = new.utility
            out["u_trace"] = u_trace
        else:
            event["applied"] = False
        hist = list(state["history"])
        last = dict(hist[-1])
        last["compliance"] = event
        if event.get("applied"):
            last.update(claim=out["claim"], U=out["utility"], U_all=out["utility_all"],
                        scores={k: round(v, 5) for k, v in out["scores"].items()})
        last["usage"] = usage
        hist[-1] = last
        out["history"] = hist
        return out

    def check(state: LoopState, config) -> dict:
        e = env(config)
        opt = e["cfg"]["optimizer"]
        out: dict[str, Any] = {}
        t, p = state["iteration"], opt["patience"]
        trace = state["u_trace"]  # trace[0] is the initial claim
        if state.get("converged_at") is None and t >= p:
            if max(trace[t - p + 1 : t + 1]) - trace[t - p] < opt["eps"]:
                out["converged_at"] = t
        converged = state.get("converged_at") is not None or "converged_at" in out
        out["done"] = t >= e["max_iters"] or (e["early_stop"] and converged)
        return out

    g = StateGraph(LoopState)
    g.add_node("select", select)
    g.add_node("compile", compile_)
    g.add_node("edit", edit)
    g.add_node("evaluate", evaluate)
    g.add_node("comply", comply)
    g.add_node("check", check)
    g.set_entry_point("select")
    g.add_edge("select", "compile")
    g.add_edge("compile", "edit")
    g.add_edge("edit", "evaluate")

    def after_eval(state: LoopState, config) -> str:
        e = env(config)
        k = e["cfg"]["optimizer"]["compliance_every"]
        return "comply" if e["compliance"] and state["iteration"] % k == 0 else "check"

    g.add_conditional_edges("evaluate", after_eval, {"comply": "comply", "check": "check"})
    g.add_edge("comply", "check")
    g.add_conditional_edges("check", lambda s: END if s["done"] else "select", {END: END, "select": "select"})
    return g.compile()


_GRAPH = None


def optimize(ctx: PatentContext, initial_claim: str, client: LLMClient, generator: Endpoint, cfg: dict,
             condition: str, active: list[str] | None = None, policy: str | None = None,
             compliance: bool = True, max_iters: int | None = None, early_stop: bool = False,
             seed: int = 0) -> dict:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    active = active or list(METRICS)
    s0 = score_claim(initial_claim, ctx, active)
    max_iters = max_iters or cfg["optimizer"]["max_iters"]
    state: LoopState = {
        "patent_id": ctx.app_id, "condition": condition, "iteration": 0, "claim": initial_claim,
        "scores": s0.raw, "goodness": s0.goodness, "utility": s0.utility, "utility_all": utility_all(s0, cfg),
        "diag": s0.diag, "fails": {}, "history": [], "u_trace": [s0.utility], "usage": {},
        "converged_at": None, "done": False,
    }
    excerpt = " ".join(ctx.disclosure.split()[:700])
    run_cfg = {"configurable": {
        "ctx": ctx, "client": client, "generator": generator, "cfg": cfg, "active": active,
        "policy": policy or cfg["optimizer"]["opv_policy"], "compliance": compliance,
        "max_iters": max_iters, "early_stop": early_stop, "seed": seed, "excerpt": excerpt,
        "rng": random.Random(seed)},
        "recursion_limit": 10 * max_iters + 50}
    final = _GRAPH.invoke(state, run_cfg)
    return {
        "patent_id": ctx.app_id, "condition": condition, "active": active,
        "policy": policy or cfg["optimizer"]["opv_policy"], "compliance": compliance,
        "initial": {"claim": initial_claim, "U": s0.utility, "U_all": utility_all(s0, cfg),
                    "scores": {k: round(v, 5) for k, v in s0.raw.items()}},
        "final_claim": final["claim"], "final_U": final["utility"], "final_U_all": final["utility_all"],
        "iterations": final["iteration"], "converged_at": final.get("converged_at"),
        "usage": final["usage"], "history": final["history"],
    }
