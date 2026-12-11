"""Disclosure Knowledge Graph (DKG) extraction and initial claim drafting."""

from __future__ import annotations

import json

from apo.llm import Endpoint, LLMClient, Usage, clean_claim, parse_json

DKG_SYSTEM = "You are a patent analyst who converts invention disclosures into structured knowledge graphs. Reply with JSON only."

DKG_PROMPT = """Read the invention disclosure and build a Disclosure Knowledge Graph as JSON with exactly these keys:

"problem": one sentence on the technical problem addressed.
"entities": list of {{"id": "E1", "name": short noun phrase used in the disclosure, "type": one of component|data|material|actor|parameter|signal, "essential": true if the invention cannot work without it, "genus": a broader generic term for it}}  (5-15 items)
"actions": list of {{"id": "A1", "verb": gerund such as "receiving", "subject": entity id or null, "object": entity id or null, "description": one short sentence, "essential": true/false}}  (3-10 items, in process order)
"relations": list of {{"source": entity id, "relation": short phrase, "target": entity id}}
"inventive_features": list of 1-4 short phrases naming what distinguishes this invention from the background art.

Use the disclosure's own terminology. Do not invent features that are not disclosed.

INVENTION DISCLOSURE:
{disclosure}"""

DRAFT_SYSTEM = "You are an experienced US patent attorney."

DRAFT_PROMPT = """Draft independent claim 1 as a METHOD claim for the invention below.
Requirements: a single sentence; a preamble beginning "A method" (write "A computer-implemented method" only if the invention is software running on a computer); the transition "comprising:"; each step a gerund phrase separated by semicolons with "and" before the last step; every "the X" must have an earlier "a X"; cover the inventive features; use terminology supported by the disclosure.
Output only the claim text, with no numbering, title or commentary.

KNOWLEDGE GRAPH:
{dkg}

INVENTION DISCLOSURE (excerpt):
{disclosure}"""


def extract_dkg(client: LLMClient, model: Endpoint, disclosure: str, seed: int) -> tuple[dict, Usage]:
    usage = Usage()
    dkg = None
    for attempt in range(3):
        res = client.chat(model, [{"role": "system", "content": DKG_SYSTEM},
                                  {"role": "user", "content": DKG_PROMPT.format(disclosure=disclosure)}],
                          temperature=0.0 if attempt == 0 else 0.3, seed=seed + attempt,
                          max_tokens=1800, json_mode=True)
        usage.add(res.usage)
        dkg = parse_json(res.text)
        if isinstance(dkg, dict) and dkg.get("entities") and dkg.get("actions"):
            break
    return normalize_dkg(dkg if isinstance(dkg, dict) else {}), usage


def normalize_dkg(dkg: dict) -> dict:
    def as_list(x):
        return x if isinstance(x, list) else []

    ents = [e for e in as_list(dkg.get("entities")) if isinstance(e, dict) and e.get("name")]
    acts = [a for a in as_list(dkg.get("actions")) if isinstance(a, dict) and (a.get("verb") or a.get("description"))]
    feats = [str(f) for f in as_list(dkg.get("inventive_features")) if str(f).strip()]
    return {
        "problem": str(dkg.get("problem", "")),
        "entities": ents,
        "actions": acts,
        "relations": [r for r in as_list(dkg.get("relations")) if isinstance(r, dict)],
        "inventive_features": feats,
    }


def dkg_summary(dkg: dict, max_chars: int = 2500) -> str:
    lines = [f"Problem: {dkg['problem']}"]
    lines.append("Entities: " + "; ".join(
        f"{e['name']}{' (essential)' if e.get('essential') else ''}" for e in dkg["entities"]))
    lines.append("Actions: " + "; ".join(
        f"{a.get('verb', '')} - {a.get('description', '')}" for a in dkg["actions"]))
    lines.append("Inventive features: " + "; ".join(dkg["inventive_features"]))
    return "\n".join(lines)[:max_chars]


def essential_elements(dkg: dict) -> list[str]:
    ents = [e["name"] for e in dkg["entities"] if e.get("essential")]
    acts = [str(a.get("description") or a.get("verb", "")).strip() for a in dkg["actions"] if a.get("essential")]
    out = ents + acts
    if not out:  # model did not flag anything: treat all as essential
        out = [e["name"] for e in dkg["entities"]] + [a.get("description", "") for a in dkg["actions"]]
    return [x for x in out if x]


def draft_claim(client: LLMClient, model: Endpoint, dkg: dict, disclosure: str, seed: int,
                temperature: float = 0.2) -> tuple[str, Usage]:
    excerpt = " ".join(disclosure.split()[:1200])
    res = client.chat(model, [{"role": "system", "content": DRAFT_SYSTEM},
                              {"role": "user", "content": DRAFT_PROMPT.format(dkg=dkg_summary(dkg), disclosure=excerpt)}],
                      temperature=temperature, seed=seed, max_tokens=600)
    return clean_claim(res.text), res.usage


def dkg_json(dkg: dict) -> str:
    return json.dumps(dkg, ensure_ascii=False)
