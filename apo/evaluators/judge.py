"""LLM judge from a different model family than the generator.

Two protocols:
  absolute  - rubric scores (1-10) on four dimensions plus overall, given a disclosure excerpt;
  pairwise  - which of two claims is the better claim 1, asked in both orders to cancel
              position bias (win = 1, tie or order-inconsistent = 0.5, loss = 0).
The judge never sees the programmatic metrics.
"""

from __future__ import annotations

from apo.llm import Endpoint, LLMClient, Usage, parse_json

ABS_SYSTEM = "You are a registered US patent practitioner grading draft claims. Reply with JSON only."
ABS_PROMPT = """Grade this draft independent claim 1 for the invention described below. Score each dimension from 1 (very poor) to 10 (excellent):
- "scope": protects the invention as broadly as the disclosure supports while still distinguishing it from conventional art (neither needlessly narrow nor so broad it reads on the obvious);
- "clarity": definite, unambiguous wording with proper antecedent basis (35 U.S.C. 112(b));
- "support": every element is supported by and faithful to the disclosure (35 U.S.C. 112(a));
- "eligibility": recites a concrete technical solution rather than an abstract idea (35 U.S.C. 101);
- "overall": your overall judgement of its quality as claim 1 of a filing.
Reply as JSON: {{"scope": n, "clarity": n, "support": n, "eligibility": n, "overall": n, "rationale": "one sentence"}}

DISCLOSURE EXCERPT:
{disclosure}

DRAFT CLAIM 1:
{claim}"""

PAIR_SYSTEM = "You are a registered US patent practitioner comparing draft claims. Reply with JSON only."
PAIR_PROMPT = """Two draft versions of independent claim 1 were written for the invention described below. Which is the better claim 1 to file, considering scope, clarity and definiteness, support in the disclosure, and patent-eligibility together?
Reply as JSON: {{"better": "A" or "B" or "tie", "rationale": "one sentence"}}

DISCLOSURE EXCERPT:
{disclosure}

CLAIM A:
{a}

CLAIM B:
{b}"""

DIMS = ["scope", "clarity", "support", "eligibility", "overall"]


def judge_absolute(client: LLMClient, judge: Endpoint, claim: str, disclosure: str) -> dict:
    excerpt = " ".join(disclosure.split()[:900])
    res = client.chat(judge, [{"role": "system", "content": ABS_SYSTEM},
                              {"role": "user", "content": ABS_PROMPT.format(disclosure=excerpt, claim=claim)}],
                      temperature=0.0, seed=23, max_tokens=300, json_mode=True)
    d = parse_json(res.text) or {}
    out = {}
    for k in DIMS:
        try:
            out[f"judge_{k}"] = float(d.get(k))
        except (TypeError, ValueError):
            out[f"judge_{k}"] = None
    out["_usage"] = res.usage.as_dict()
    return out


def _pair_once(client, judge, a, b, excerpt, seed):
    res = client.chat(judge, [{"role": "system", "content": PAIR_SYSTEM},
                              {"role": "user", "content": PAIR_PROMPT.format(disclosure=excerpt, a=a, b=b)}],
                      temperature=0.0, seed=seed, max_tokens=200, json_mode=True)
    d = parse_json(res.text) or {}
    return str(d.get("better", "tie")).strip().upper()[:3], res.usage


def judge_pairwise(client: LLMClient, judge: Endpoint, x: str, y: str, disclosure: str) -> dict:
    """Score of x against y in [0, 1] from two order-swapped comparisons."""
    if x.strip() == y.strip():
        return {"pair_score": 0.5, "pair_consistent": True, "_usage": Usage().as_dict()}
    excerpt = " ".join(disclosure.split()[:900])
    v1, u1 = _pair_once(client, judge, x, y, excerpt, 31)   # x is A
    v2, u2 = _pair_once(client, judge, y, x, excerpt, 37)   # x is B
    s1 = {"A": 1.0, "B": 0.0}.get(v1, 0.5)
    s2 = {"B": 1.0, "A": 0.0}.get(v2, 0.5)
    usage = Usage()
    usage.add(u1)
    usage.add(u2)
    return {"pair_score": (s1 + s2) / 2, "pair_consistent": s1 == s2, "_usage": usage.as_dict()}
