"""Baselines: one-shot drafting and plain Self-Refine (Madaan et al., 2023).

Self-Refine uses the same generator, gets no metric scores and no OPV: the model writes its own
feedback and then revises. Every edit is kept, as in the original method. The programmatic
scores are computed for the trace only, never shown to the model.
"""

from __future__ import annotations

from apo.dkg import dkg_summary
from apo.llm import Endpoint, LLMClient, Usage, clean_claim
from apo.metrics import PatentContext, score_claim, utility_all

FEEDBACK_SYSTEM = "You are a senior US patent attorney reviewing a draft claim."
FEEDBACK_PROMPT = """Review this draft independent method claim against the invention summary. Give concise, actionable feedback on: scope (is it as broad as the disclosure supports while still distinguishing the invention?), clarity and definiteness, antecedent basis, support in the disclosure, and patent-eligibility.
If the claim needs no further changes, reply with exactly: STOP

DRAFT CLAIM:
{claim}

INVENTION SUMMARY:
{dkg}"""

REFINE_SYSTEM = "You are a US patent attorney revising independent claim 1 of an application."
REFINE_PROMPT = """Revise the claim to address the feedback. Keep it a single-sentence independent method claim with a preamble and "comprising:". Output only the revised claim text.

CLAIM:
{claim}

FEEDBACK:
{feedback}

INVENTION SUMMARY:
{dkg}"""


def self_refine(ctx: PatentContext, initial_claim: str, client: LLMClient, generator: Endpoint, cfg: dict,
                max_iters: int, seed: int) -> dict:
    claim, usage, history = initial_claim, Usage(), []
    s0 = score_claim(claim, ctx)
    summary = dkg_summary(ctx.dkg, 1500)
    stopped = False
    for it in range(1, max_iters + 1):
        fb = client.chat(generator, [{"role": "system", "content": FEEDBACK_SYSTEM},
                                     {"role": "user", "content": FEEDBACK_PROMPT.format(claim=claim, dkg=summary)}],
                         temperature=0.0, seed=seed + it, max_tokens=500)
        usage.add(fb.usage)
        if fb.text.strip().upper().startswith("STOP"):
            stopped = True
            break
        rf = client.chat(generator, [{"role": "system", "content": REFINE_SYSTEM},
                                     {"role": "user", "content": REFINE_PROMPT.format(claim=claim, feedback=fb.text, dkg=summary)}],
                         temperature=cfg["llm"]["edit_temperature"], seed=seed + 1000 * it, max_tokens=700)
        usage.add(rf.usage)
        cand = clean_claim(rf.text)
        if len(cand.split()) >= 8:
            claim = cand
        s = score_claim(claim, ctx)
        history.append({"iter": it, "feedback": fb.text[:1500], "claim": claim, "U": s.utility,
                        "U_all": utility_all(s, cfg), "scores": {k: round(v, 5) for k, v in s.raw.items()},
                        "usage": usage.as_dict()})
    sf = score_claim(claim, ctx)
    return {
        "patent_id": ctx.app_id, "condition": "self_refine",
        "initial": {"claim": initial_claim, "U": s0.utility, "U_all": utility_all(s0, cfg),
                    "scores": {k: round(v, 5) for k, v in s0.raw.items()}},
        "final_claim": claim, "final_U": sf.utility, "final_U_all": utility_all(sf, cfg),
        "iterations": len(history), "stopped_by_model": stopped, "usage": usage.as_dict(), "history": history,
    }
