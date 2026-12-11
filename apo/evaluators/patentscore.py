"""Reimplementation of PatentScore (Yoo, Xu & Cao, EMNLP 2025) as an independent evaluator.

The authors release data but no code. We follow the paper: six LLM-scored components, each
with its dedicated prompt (taken verbatim from the paper's Appendix A, saved in
docs/reference/patentscore_appendix.md), scored 1-5, plus BERTScore against a reference claim
rescaled to [1, 5], combined with the paper's ablation-derived weights (Eq. 4).

Deviations, all for cost: one greedy sample per component instead of ten GPT-4o-mini samples,
the evaluator model is the configured judge (Gemma 3 12B by default), and the model is asked to
keep its analysis short before the final score.
"""

from __future__ import annotations

import functools
import re
import threading

from apo.config import ROOT
from apo.llm import Endpoint, LLMClient, Usage

COMPONENTS = {  # appendix section -> component key
    "A.1.1": "CS", "A.1.2": "CP", "A.1.3": "ER", "A.1.4": "AB", "A.1.5": "VU", "A.1.6": "AS"}
WEIGHTS = {"CS": 0.166, "CP": 0.171, "ER": 0.163, "AB": 0.167, "VU": 0.159, "AS": 0.173, "BS": 0.001}

SUFFIX = """

CLAIM 1 TO EVALUATE:
{claim}

Follow the evaluation procedure above, keeping your written analysis brief (under 120 words). End your reply with a final line of the form:
FINAL SCORE: <number from 1 to 5>"""


@functools.lru_cache(maxsize=1)
def prompts() -> dict:
    text = (ROOT / "docs" / "reference" / "patentscore_appendix.md").read_text()
    text = text.split("## Appendix B")[0]
    # Flatten the scraped list markup ("- •\n item") into plain bullets.
    text = re.sub(r"[ \t]*-\s*[•–]\s*\n\s*", "- ", text)
    text = re.sub(r"\d\.\s(\d\.)", r"\1", text)
    out = {}
    parts = re.split(r"^#### (A\.1\.\d)[^\n]*\n", text, flags=re.M)
    for i in range(1, len(parts), 2):
        key = COMPONENTS.get(parts[i])
        if key:
            out[key] = parts[i + 1].strip()
    missing = set(COMPONENTS.values()) - set(out)
    if missing:
        raise RuntimeError(f"PatentScore prompts missing for {missing}")
    return out


SCORE_RE = re.compile(r"FINAL\s*SCORE\s*[:=]?\s*\**\s*([1-5](?:\.\d+)?)", re.I)


def parse_score(text: str) -> float | None:
    m = SCORE_RE.findall(text)
    if m:
        return float(m[-1])
    m = re.findall(r"(?:score|rating)[^0-9]{0,20}([1-5](?:\.\d+)?)\s*(?:/\s*5)?", text, re.I)
    return float(m[-1]) if m else None


_bert_lock = threading.Lock()
_bert = None


def bertscore(cands: list[str], refs: list[str]) -> list[float]:
    global _bert
    with _bert_lock:
        if _bert is None:
            from bert_score import BERTScorer

            _bert = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=False, device="cpu")
        _, _, f1 = _bert.score(cands, refs)
    return [float(x) for x in f1]


def patentscore(client: LLMClient, judge: Endpoint, claim: str, reference: str | None,
                temperature: float = 0.0, samples: int = 1) -> dict:
    usage = Usage()
    comps = {}
    for key, body in prompts().items():
        vals = []
        for s in range(samples):
            res = client.chat(judge, [{"role": "user", "content": body + SUFFIX.format(claim=claim)}],
                              temperature=temperature if samples == 1 else 0.7, seed=17 + s, max_tokens=450)
            usage.add(res.usage)
            v = parse_score(res.text)
            if v is not None:
                vals.append(v)
        comps[key] = sum(vals) / len(vals) if vals else None
    if reference:
        comps["BS"] = 1 + 4 * bertscore([claim], [reference])[0]
    valid = {k: v for k, v in comps.items() if v is not None}
    wsum = sum(WEIGHTS[k] for k in valid)
    total = sum(WEIGHTS[k] * v for k, v in valid.items()) / wsum if wsum else None
    return {"patentscore": total, **{f"ps_{k}": v for k, v in comps.items()}, "_usage": usage.as_dict()}
