# Design of the reference implementation

This document records every choice the original paper (Sharma, IEEE GAISS 2026) leaves open,
and why we made it. The paper's full text is not publicly available (IEEE Xplore, no preprint
or code); our reconstruction follows the description in our preliminary report, the author's
public summary, and standard claim-drafting practice. **We do not claim to reproduce the
original numbers.** All parameters live in `config/default.yaml` and `config/lexicons.yaml`.

## Pipeline

| Stage | Original (as described) | This implementation |
|---|---|---|
| Input | Invention disclosure | Approximated from the HUPD specification: title, abstract, summary, start of the detailed description (2,500 words). Claims are never included. |
| DKG | Disclosure Knowledge Graph | One LLM call (JSON mode) gives entities (with *essential* flag and *genus* term), ordered actions, relations, and 1–4 *inventive features*. Cached per patent and shared by all conditions and generators, so differences between conditions come only from the optimiser. |
| Candidate claim | Independent method claim from the DKG | One-shot draft from DKG + disclosure excerpt. **The same draft starts every condition** (paired design); it is also the one-shot baseline. |
| Scoring | Six programmatic metrics, U = (B+N+F+D+(1−A)+(1−K))/6 | Same formula, equal weights; metric definitions below. |
| Orchestrator | Optimization Priority Vector (OPV) picks an objective | *Deficit-greedy with stagnation decay*: priority_i = w_i·(1−goodness_i)·0.5^(failed attempts on i in a row). Ablations: round-robin, uniform random. |
| Prompt compiler | Turns the OPV choice into a directive | Objective-specific templates filled with that metric's diagnostics (e.g. the exact terms lacking antecedent basis, the inventive features not recited). |
| Editor | LLM makes a targeted edit | Temperature 0.7, seed = f(patent, iteration). |
| Acceptance | Not specified | **Greedy hill climbing**: keep the edit only if U strictly increases. This is the most direct reading of "maximise U", and it is also the setting most exposed to metric gaming, which is what RQ1 tests. |
| Compliance agent | Checks the claim periodically | Every 5 iterations an LLM reviews formal compliance (one sentence, preamble, transition, antecedent basis, support, no vague wording) and returns a repaired claim. A repair is a guardrail: **it is applied even if U drops**. |
| Stopping | Convergence threshold ε | ε = 0.005 over a patience of 10 iterations (one rejected edit gives ΔU = 0, so a plain \|ΔU\| < ε check would stop at the first rejection). The main run uses a fixed 100 iterations and records where early stopping *would* have fired; because the rule only decides when to halt, the early-stopped run is exactly the prefix of the fixed run. RQ4 exploits this. |
| Framework | LangGraph, GPT-4.1 | LangGraph state machine; Qwen2.5-7B-Instruct (open weights) via an OpenAI-compatible API; optional GPT-4.1 subset. |

## The six metrics (all in [0, 1])

**B: breadth (BRI-aware).** Claim scope falls as limitations accumulate (Marco, Sarnoff &
deGrazia 2019; Kuhn & Thompson use first-claim word count). B = 0.5·logistic length score
(centre 150 words, scale 50) + 0.25·element-count score + 0.25·exp(−narrowing terms/4), where
narrowing terms are "consisting of", "only", "wherein", numeric limits with units, etc.

**N: novelty preservation.** Two parts, averaged. (i) *Distinctiveness*: 1 − max cosine
similarity (PatentSBERTa) between the claim and 24,285 HUPD reference claims+abstracts (the
target application excluded), rescaled using the 5th and 95th percentiles of the same statistic
for 400 real method claims (0.622 and 0.873). (ii) *Inventive-feature retention*: how well
the claim recites the DKG's inventive features (soft threshold at similarity 0.55). Broadening
that drops the point of novelty lowers N, which gives B a counterweight.
*Caveat:* all HUPD sample applications were filed in January 2016, so the reference set is
contemporaneous art, not strictly prior art.

**F: formulation fidelity.** 0.4·grounding precision (share of the claim's noun-phrase content
words that occur in the disclosure) + 0.4·essential-element recall (DKG essential entities and
actions recited, soft threshold 0.55) + 0.2·formal structure (single sentence, preamble,
"comprising", gerund steps, final period, no claim references).

**D: detectability.** Practitioners favour claims whose infringement can be observed in a
product and that one actor performs. The per-step score uses an *observability database*
(`config/lexicons.yaml`): 1.0 for observable acts or artefacts (display, transmit, physical
actuation, user interface); 0.25 for internal-only computation (compute, hash, train, store in
memory); 0.75 if both; 0.6 if neither. D is the mean, minus 0.15 per actor beyond the first
(the divided-infringement risk).

**A: abstraction risk (§101 proxy).** Based on the abstract-idea groupings of the USPTO 2019
Revised Subject Matter Eligibility Guidance (mathematical concepts, mental processes, certain
methods of organising human activity) plus generic data handling. An element is *abstract* if
it contains such cues and no technical anchor (sensor, voltage, substrate, compound…); generic
computer terms (processor, memory, server) are deliberately not anchors (*Alice*).
A = 0.6·share of abstract elements + 0.25·(1 − anchor strength) + 0.15·[organising-activity term present].

**K: complexity (§112(b) proxy).** Following MPEP 2173.05 and PEDANTIC's categories:
K = 1 − exp(−raw/3), with raw = missing antecedent bases + 0.6·relative terms ("substantially",
"about", "high") + exemplary/optional language ("such as", "and/or", "preferably") + structural
load (elements over 40 words, extra sentences, deep "wherein/which" nesting, length over 250 words).

These are proxies: lexicon matches and embedding similarities, not legal judgements. Measuring
how far they are from real examination outcomes is the purpose of RQ2.

## Independent evaluators (RQ1, RQ3)

None of them sees the self-scores.

1. **PatentScore** (Yoo, Xu & Cao, EMNLP 2025), reimplemented: six components scored 1–5 with
   the paper's own Appendix-A prompts (verbatim, `docs/reference/patentscore_appendix.md`), plus
   BERTScore against the human claim, combined with the paper's Eq. 4 weights. The authors
   averaged 10 GPT-4o-mini samples; we take one greedy sample from the judge model (cost).
   *Validated* against the 400 expert ratings the authors released (`--stage validate`).
   Note that PatentScore's Ambiguous-Scope component rewards precise, narrow claims, so it
   partly conflicts with B *by design*. A falling PatentScore under rising B is a trade-off
   to decompose (component scores are stored), not automatically "gaming".
2. **LLM judge** from a different family than the generator (Gemma 3 vs Qwen 2.5): rubric
   scores on scope, clarity, support, eligibility and overall (1–10), plus **pairwise** order-swapped
   comparisons against the one-shot claim.
3. **Examiner-trained definiteness model**: TF-IDF + logistic regression trained on PEDANTIC's
   real §112(b) decisions (application-level split; test AUC 0.62, in line with the PEDANTIC
   paper's finding that such baselines are hard to beat).
4. **Similarity to the human-written claim** (PatentSBERTa) as a drift indicator, and claim length.

## Conditions

| Name | Change | Budget | Patents |
|---|---|---|---|
| `full` | none | fixed 100 iterations | 50 |
| `drop_X` (×6) | metric X removed from U and the OPV | 40 | 30 |
| `opv_round_robin`, `opv_random` | OPV replaced | 40 | 30 |
| `no_compliance` | compliance agent off | 40 | 30 |
| `self_refine` | Madaan et al.: own feedback + revision, no metrics, at most 8 rounds | – | 50 |
| `one_shot` | the shared initial draft | – | 50 |
| `human` | the examined claim from the application (reference only) | – | 50 |

The ablations are compared with `full@40`, the 40-iteration prefix of the full run, so
budgets match. Self-utility for every condition is reported as U over all six metrics
(`U_all`), including conditions that optimised only five.

## Sample

50 granted (decision = ACCEPTED) HUPD applications filed in January 2016 that have an
independent method claim of 40–350 words, stratified 10 per CPC section A, B, C, G, H and
interleaved, so the first 30 (the ablation subset) stay balanced. Seed 20261210.

## Known limitations

- Disclosures are approximated from specifications written *after* the claims were drafted.
- The 7B generator is much weaker than GPT-4.1, so absolute claim quality is lower. The
  question is whether self-scores and independent scores move together.
- The judge and the PatentScore evaluator share a model (Gemma 3 12B). PEDANTIC's examiner-trained
  model is the fully independent check.
- Local runs use quantised Ollama weights and the cluster uses bf16 vLLM weights, so their
  outputs are not identical. Report one or the other, never mixed.
- vLLM batching can make per-request seeds non-bit-reproducible. The response cache
  (`results/cache`) is what makes reruns identical.
