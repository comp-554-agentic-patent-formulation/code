"""HUPD loading, claim parsing and patent sampling."""

from __future__ import annotations

import glob
import json
import os
import random
import re
from pathlib import Path

CLAIM_SPLIT = re.compile(r"(?:^|\s)(\d{1,3})\s*\.\s+(?=[A-Z\"(])")
DEPENDENT = re.compile(r"\b(?:of|in|to|by|with|from|according to|as (?:recited|claimed|defined|set forth) in)\s+"
                       r"(?:any\s+(?:one\s+)?of\s+)?claims?\s+\d", re.I)
METHOD_PREAMBLE = re.compile(
    r"^(?:an?\s+)?(?:(?:computer|machine|processor|hardware)[- ]implemented\s+|improved\s+)?"
    r"(?:method|process)\b", re.I)


def split_claims(claims_text: str) -> list[dict]:
    """Split HUPD's concatenated claim string into numbered claims (sequential numbering only)."""
    text = " ".join(claims_text.split())
    matches = list(CLAIM_SPLIT.finditer(text))
    claims, expected = [], 1
    starts = []
    for m in matches:
        if int(m.group(1)) == expected:
            starts.append((expected, m.start(1)))
            expected += 1
    for idx, (num, start) in enumerate(starts):
        end = starts[idx + 1][1] if idx + 1 < len(starts) else len(text)
        body = text[start:end].strip()
        body = re.sub(r"^\d{1,3}\s*\.\s*", "", body).strip()
        claims.append({"number": num, "text": body, "independent": not DEPENDENT.search(body[:250])})
    return claims


def is_method_claim(text: str) -> bool:
    return bool(METHOD_PREAMBLE.match(text.strip()))


def strip_markers(text: str) -> str:
    text = re.sub(r"<SOH>.*?<EOH>", " ", text or "")
    return " ".join(text.split())


def build_disclosure(app: dict, max_words: int) -> str:
    """Approximate an invention disclosure from the specification, as the original paper does.

    Uses title, abstract, summary and the opening of the detailed description; claims are never
    included, so the pipeline cannot copy the examined claim.
    """
    desc = strip_markers(app.get("full_description", ""))
    desc = re.sub(r"^.*?(?:DETAILED DESCRIPTION[^.]*?)(?=[A-Z][a-z])", "", desc, count=1) or desc
    parts = [
        f"Title: {app.get('title', '').strip()}",
        f"Abstract: {strip_markers(app.get('abstract', ''))}",
        f"Summary: {strip_markers(app.get('summary', ''))}",
        f"Detailed description: {desc}",
    ]
    words = " ".join(parts).split()
    return " ".join(words[:max_words])


def iter_hupd(hupd_dir: str):
    for path in sorted(glob.glob(os.path.join(hupd_dir, "*.json"))):
        with open(path) as fp:
            yield json.load(fp)


def first_independent(claims: list[dict]) -> dict | None:
    for c in claims:
        if c["independent"]:
            return c
    return None


def build_corpus(cfg: dict) -> list[dict]:
    """Parse every application once into a compact record (cached as JSONL)."""
    out_path = Path(cfg["paths"]["processed"]) / "hupd_corpus.jsonl"
    if out_path.exists():
        with open(out_path) as fp:
            return [json.loads(line) for line in fp]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for app in iter_hupd(cfg["paths"]["hupd_dir"]):
        claims = split_claims(app.get("claims") or "")
        if not claims:
            continue
        first = first_independent(claims)
        methods = [c for c in claims if c["independent"] and is_method_claim(c["text"])]
        records.append({
            "app": app["application_number"],
            "title": app.get("title", "").strip(),
            "abstract": strip_markers(app.get("abstract", "")),
            "decision": app.get("decision"),
            "cpc": app.get("main_cpc_label") or "",
            "first_claim": first["text"] if first else claims[0]["text"],
            "first_claim_is_method": bool(first and is_method_claim(first["text"])),
            "method_claim": methods[0]["text"] if methods else None,
            "method_claim_number": methods[0]["number"] if methods else None,
            "n_claims": len(claims),
            "n_independent": sum(c["independent"] for c in claims),
        })
    with open(out_path, "w") as fp:
        for r in records:
            fp.write(json.dumps(r) + "\n")
    return records


def sample_patents(cfg: dict, corpus: list[dict]) -> list[dict]:
    """Stratified sample of applications with an independent method claim.

    Preference is given to granted (ACCEPTED) applications, matching the original's use of
    USPTO patents; sections are interleaved so any prefix of the list stays balanced.
    """
    out_path = Path(cfg["paths"]["processed"]) / "sample.jsonl"
    if out_path.exists():
        with open(out_path) as fp:
            return [json.loads(line) for line in fp]
    dcfg = cfg["data"]
    rng = random.Random(cfg["seed"])
    by_section: dict[str, list[dict]] = {s: [] for s in dcfg["cpc_sections"]}
    for r in corpus:
        mc = r["method_claim"]
        if not mc or r["decision"] != "ACCEPTED":
            continue
        n = len(mc.split())
        if not (dcfg["min_claim_words"] <= n <= dcfg["max_claim_words"]):
            continue
        sec = r["cpc"][:1]
        if sec in by_section:
            by_section[sec].append(r)
    for sec in by_section:
        rng.shuffle(by_section[sec])
    per = -(-dcfg["n_main"] // len(by_section))
    chosen = []
    for i in range(per):
        for sec in dcfg["cpc_sections"]:
            if i < len(by_section[sec]):
                chosen.append(by_section[sec][i])
    chosen = chosen[: dcfg["n_main"]]

    apps = {a["application_number"]: a for a in iter_hupd(cfg["paths"]["hupd_dir"])
            if a["application_number"] in {c["app"] for c in chosen}}
    sample = []
    for r in chosen:
        app = apps[r["app"]]
        sample.append({
            "id": r["app"],
            "title": r["title"],
            "cpc": r["cpc"],
            "section": r["cpc"][:1],
            "original_claim": r["method_claim"],
            "original_claim_number": r["method_claim_number"],
            "disclosure": build_disclosure(app, dcfg["disclosure_max_words"]),
        })
    with open(out_path, "w") as fp:
        for s in sample:
            fp.write(json.dumps(s) + "\n")
    return sample
