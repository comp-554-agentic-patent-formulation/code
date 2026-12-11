"""Shallow linguistic analysis of a single claim, shared by the programmatic metrics."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from pathlib import Path

import spacy
import yaml

from apo.config import ROOT

TRANSITIONS = re.compile(
    r"\b(comprising|consisting essentially of|consisting of|including|comprises|includes|"
    r"having|characterized in that|wherein)\s*:?", re.I)
INTRODUCERS = {"a", "an", "one", "plurality", "multiple", "several", "some", "each", "any",
               "another", "least", "two", "three", "first", "second", "third", "more"}
DEFINITE = {"the", "said"}


@functools.lru_cache(maxsize=1)
def nlp():
    return spacy.load("en_core_web_sm", disable=["ner"])


@functools.lru_cache(maxsize=1)
def lexicons() -> dict:
    with open(ROOT / "config" / "lexicons.yaml") as fp:
        lex = yaml.safe_load(fp)
    lex["unit_re"] = re.compile(lex["unit_pattern"], re.I)
    return lex


def phrase_hits(text_lower: str, phrases) -> list[str]:
    hits = []
    for p in phrases:
        p = str(p).lower()
        if re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", text_lower):
            hits.append(p)
    return hits


def phrase_count(text_lower: str, phrases) -> int:
    n = 0
    for p in phrases:
        p = str(p).lower()
        n += len(re.findall(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", text_lower))
    return n


@dataclass
class ClaimAnalysis:
    text: str
    words: int
    preamble: str
    transition: str | None
    body: str
    elements: list[str]
    steps: list[str]
    sentences: int
    noun_chunks: list[str] = field(default_factory=list)
    antecedent_errors: list[str] = field(default_factory=list)
    step_verbs: list[str] = field(default_factory=list)
    max_element_words: int = 0
    wherein_count: int = 0
    nesting: int = 0


def split_elements(body: str) -> list[str]:
    parts = re.split(r";|\n|:\s+(?=[a-z])", body)
    elems = []
    for p in parts:
        p = re.sub(r"^\s*(?:and|or)\s+", "", p.strip(" ,."))
        if len(p.split()) >= 2:
            elems.append(p)
    return elems or ([body.strip()] if body.strip() else [])


def head_key(tokens) -> str:
    """Lemma of the chunk head plus its nearest compound/adjective modifier."""
    content = [t for t in tokens if t.pos_ in ("NOUN", "PROPN", "ADJ", "NUM", "VERB") and t.lower_ not in DEFINITE]
    if not content:
        return ""
    head = content[-1].lemma_.lower()
    return head


@functools.lru_cache(maxsize=20000)
def analyze(text: str) -> ClaimAnalysis:
    text = " ".join(text.split())
    words = len(text.split())
    m = TRANSITIONS.search(text)
    if m:
        preamble, transition, body = text[: m.start()].strip(" ,"), m.group(1).lower(), text[m.end():]
    else:
        preamble, transition, body = text[:80], None, text
    elements = split_elements(body)
    doc = nlp()(text)
    # A claim must be one sentence: count sentence breaks (period followed by a capital).
    # Abbreviations such as "e.g. X" are rare in claims and are penalised elsewhere anyway.
    sentences = 1 + len(re.findall(r"\.\s+[A-Z]", text))

    steps, verbs = [], []
    for e in elements:
        first = e.split()[0].lower() if e.split() else ""
        if first.endswith("ing") and len(first) > 4:
            steps.append(e)
            verbs.append(first)

    # Antecedent basis: a definite noun phrase whose head was never introduced earlier.
    lex = lexicons()
    exempt = {str(x).lower() for x in lex["antecedent_exempt"]}
    introduced: set[str] = set()
    errors, chunks = [], []
    for chunk in doc.noun_chunks:
        toks = list(chunk)
        key = chunk.root.lemma_.lower() if chunk.root.is_alpha else head_key(toks)
        if not key:
            continue
        chunks.append(chunk.text)
        det = toks[0].lower_
        if det in DEFINITE:
            if key not in introduced and key not in exempt and not key.isdigit():
                errors.append(chunk.text)
                introduced.add(key)  # count each missing antecedent once
        else:
            introduced.add(key)
            # plural chunks without a determiner ("signals") also introduce the term
    wherein = len(re.findall(r"\b(wherein|whereby|such that|in which)\b", text, re.I))
    nesting = len(re.findall(r"\b(which|that|wherein|whereby)\b", text, re.I))
    return ClaimAnalysis(
        text=text, words=words, preamble=preamble, transition=transition, body=body,
        elements=elements, steps=steps, sentences=sentences, noun_chunks=chunks,
        antecedent_errors=errors, step_verbs=verbs,
        max_element_words=max((len(e.split()) for e in elements), default=0),
        wherein_count=wherein, nesting=nesting,
    )


def format_checks(a: ClaimAnalysis) -> dict:
    """Formal structure of an independent method claim (preamble, transition, gerund steps)."""
    checks = {
        "single_sentence": a.sentences == 1,
        "has_preamble": bool(re.match(r"^(?:an?|one)\b", a.preamble.strip(), re.I)) and len(a.preamble.split()) >= 2,
        "has_transition": a.transition in {"comprising", "consisting of", "consisting essentially of", "including"},
        "method_steps": len(a.steps) >= max(1, len(a.elements) // 2),
        "ends_with_period": a.text.rstrip().endswith("."),
        "no_dependency_ref": not re.search(r"\bclaim\s+\d", a.text, re.I),
    }
    return checks
