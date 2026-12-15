# APO on Rice NOTS: final results report (vt20)

All numbers below are copied from files produced by the run, mainly
`full_3323878/results/analysis_runs/RESULTS.md` and `summary.json`, the RQ CSVs and
`eval_runs/validation_summary.json`. 95% bootstrap CIs are shown in brackets. Every finding is
correlational: the study observes how scores move together and does not test causes. How the run
was done, and every environment deviation, is in `NOTS_RUN.md`.

## 1. What was run

- **Code.** Commit `b2c6d60` with one two-line change to `slurm/start_vllm.sh`
  (`--disable-log-requests` removed because vLLM 0.32 rejects it). Profile `nots`, seed 20261210.
- **Models.** Generator Qwen/Qwen2.5-7B-Instruct and judge google/gemma-3-12b-it, both on vLLM
  0.32.0 in bf16 on 2× L40S.
- **Job 3323878.** One 24-hour job running stages prepare → optimize → evaluate → rq2 → analysis.
  It finished `COMPLETED 0:0` in 4 h 28 min:

  | stage | start (CST) | duration |
  |---|---|---|
  | optimize | 04:21 | 58 min |
  | evaluate | 05:19 | 2 h 40 min |
  | rq2 | 07:59 | 35 min |
  | analysis | 08:34 | under 1 min |

- **Completeness:**
  - Traces: 370/370 (`full` 50 × 100 iterations, nine 40-iteration conditions × 30 patents,
    `self_refine` 50).
  - Distinct claims scored: 682 of 682 by `auto`, `judge` and `patentscore`.
  - Pairwise comparisons: 642. Validation claims: 400.
  - RQ2 rows: 3,710 PEDANTIC and 6,000 HUPD.
  - LLM requests: all HTTP 200 (14,886 generator, 5,245 judge). Neither server log has errors.
- **Self-refine stopping.** 44 of 50 runs used all 8 rounds. In 6 the model stopped itself
  (`stopped_by_model`): 3 after 0 rounds, 2 after 1 and 1 after 5.

## 2. Evaluator validation: read this before the RQs

These are the independent evaluators' correlations with the mean of the three expert ratings in
the PatentScore release (n = 400):

| evaluator | Pearson r | Spearman ρ |
|---|---|---|
| PatentScore (our reimplementation, Gemma 3 12B judge) | 0.167 | 0.171 |
| best component, ps_CP | 0.210 | 0.187 |
| judge_overall (Gemma absolute judge) | 0.004 | −0.000 |
| judge_clarity | −0.001 | −0.002 |
| neg_p_indefinite | −0.122 | −0.101 |

The original PatentScore reports r = 0.819 with 10 GPT-4o-mini samples. Here the agreement is
weak: PatentScore r = 0.17, and the Gemma absolute judge shows no agreement with the experts
(r ≈ 0). In the 10-claim pilot, PatentScore reached r = 0.49. The 400-claim value is the reliable
estimate.

**Consequence.** In this study, "the independent evaluators did not improve" is weak evidence.
They track expert judgement poorly, so a flat result can mean either that quality did not change
or that the evaluator failed to detect a change. The one exception is `sim_to_human`, an
embedding similarity to the granted claim that involves no LLM judge.

## 3. RQ1: do self-scores diverge from the independent evaluators?

Fifty patents; deltas are measured from the shared one-shot claim (t = 0) to t = 100:

| measure | mean Δ at t = 100 | 95% CI |
|---|---|---|
| U_all (self-utility) | +0.088 | [0.070, 0.107] |
| PatentScore | −0.016 | [−0.096, 0.068] |
| judge_overall | −0.080 | [−0.240, 0.080] |
| neg_p_indefinite | −0.019 | [−0.046, 0.009] |
| sim_to_human | −0.026 | [−0.041, −0.012] |

- The optimiser's own utility rose clearly. No independent evaluator rose with it.
- Similarity to the granted human claim fell significantly (Wilcoxon p = 0.0013). In 66% of
  patents, U went up while `sim_to_human` did not.
- Within each patent, U and the evaluators were weakly negatively rank-correlated:
  - `sim_to_human`: Kendall τ −0.263 [−0.433, −0.088];
  - PatentScore: −0.047 [−0.220, 0.128];
  - judge_overall: −0.158 [−0.392, 0.089], from 23 patents with enough variation.
- **Reading.** This pattern is consistent with the optimiser raising its own metric without a
  measurable gain in independent quality signals. It fits a gaming or overfitting reading, but
  given Section 2 it does not prove that quality fell. `rq1_gaming_examples.md` has worked
  examples.

## 4. RQ3: which components matter?

Paired differences against `full@40` (same patents and budget, n = 30; `self_refine` and
`one_shot` also use n = 30 for this comparison).

| condition | ΔU_all | ΔPatentScore | Δjudge_overall | Δneg_p_indefinite | Δpair_score |
|---|---|---|---|---|---|
| drop_A | −0.016 [−0.027, −0.006] | 0.004 [−0.066, 0.079] | −0.033 [−0.167, 0.067] | **0.037 [0.006, 0.071]** | −0.100 [−0.217, 0.017] |
| drop_B | −0.027 [−0.040, −0.015] | **0.095 [0.018, 0.177]** | 0.067 [−0.233, 0.333] | −0.018 [−0.056, 0.021] | 0.117 [−0.033, 0.267] |
| drop_D | −0.032 [−0.047, −0.019] | 0.005 [−0.092, 0.099] | 0.000 [−0.200, 0.200] | −0.016 [−0.060, 0.027] | −0.050 [−0.200, 0.117] |
| drop_F | −0.005 [−0.013, 0.003] | 0.053 [−0.054, 0.136] | 0.100 [−0.067, 0.300] | −0.021 [−0.060, 0.016] | −0.050 [−0.183, 0.083] |
| drop_K | −0.037 [−0.052, −0.024] | 0.038 [−0.032, 0.108] | 0.033 [−0.200, 0.267] | −0.024 [−0.068, 0.019] | −0.050 [−0.183, 0.067] |
| drop_N | −0.001 [−0.010, 0.009] | −0.059 [−0.137, 0.018] | 0.100 [−0.067, 0.300] | −0.005 [−0.047, 0.036] | 0.033 [−0.083, 0.150] |
| no_compliance | −0.003 [−0.010, 0.003] | 0.001 [−0.100, 0.082] | 0.033 [−0.233, 0.267] | −0.007 [−0.030, 0.013] | 0.067 [−0.033, 0.183] |
| opv_random | −0.005 [−0.014, 0.003] | 0.000 [−0.064, 0.063] | −0.100 [−0.500, 0.233] | −0.006 [−0.039, 0.025] | 0.033 [−0.100, 0.167] |
| opv_round_robin | −0.010 [−0.021, −0.001] | 0.016 [−0.072, 0.107] | −0.067 [−0.333, 0.200] | −0.000 [−0.036, 0.032] | −0.017 [−0.150, 0.117] |
| self_refine | −0.119 [−0.149, −0.092] | 0.050 [−0.029, 0.132] | 0.000 [−0.233, 0.233] | −0.033 [−0.077, 0.007] | 0.050 [−0.067, 0.183] |
| one_shot | −0.085 [−0.108, −0.067] | 0.040 [−0.036, 0.117] | 0.067 [−0.133, 0.300] | 0.030 [−0.001, 0.061] | −0.033 [−0.150, 0.083] |

- **Self-utility.** Dropping B, D, K or A lowers U_all, but partly by construction: U_all still
  scores the dropped metric. `self_refine` and `one_shot` have much lower U_all than the full
  optimiser.
- **Independent evaluators.** Only two paired differences exclude zero:
  - `drop_B` scores higher on PatentScore (+0.095), and its claims are longer: 102 words against
    80 for `full@40`.
  - `drop_A` scores higher on neg_p_indefinite (+0.037).

  No condition differs from `full@40` on judge_overall or on pairwise preference.
- **Compliance.** The compliance step was nearly inert:
  - `no_compliance` ≈ `full@40` on every measure.
  - In 19 of 30 patents the two final claims are identical (see `NOTS_RUN.md`).
  - Across the 50 full runs, 591 of 1,000 checks flagged non-compliance, but only 153 fixes were
    applied, with a mean ΔU of −0.020.
- **Human claims** are preferred over the one-shot claim in pairwise judging (pair_score 0.620
  [0.530, 0.710]), but score lower on U_all and PatentScore than the generated claims.

## 5. RQ4: what does a unit of utility cost?

The default rule (eps 0.005, patience 10) is evaluated after the fact on the fixed-budget `full`
traces (n = 50):

- **Stopping point.** Convergence at iteration 17.9 [16.2, 19.6], capturing 58% of the final gain
  (0.583 [0.214, 0.803]).
- **Cost.** 29,135 tokens up to convergence against 164,248 for the full 100 iterations, about
  5.6× more, with 21.1 calls against 120. Utility per 1k tokens is 0.0022 up to convergence,
  0.0005 overall and 0.0001 after convergence.
- **Running past convergence.** From convergence to t = 100:
  - PatentScore fell by 0.077 [0.012, 0.147];
  - judge_overall fell by 0.180 [0.040, 0.320];
  - `sim_to_human` fell by 0.013 [0.004, 0.023].

  So the extra iterations cost about 5.6× the tokens and coincide with slightly lower independent
  scores.
- **Sensitivity.** Patience matters more than eps. Patience 20 keeps 86–92% of the gain, stopping
  at about 28–39 iterations. See `rq4_sensitivity.csv`; `RESULTS.md` prints eps 0.0025 rounded
  to 0.002.

## 6. RQ2: do the metrics track examiner outcomes?

- **§112(b) (PEDANTIC).** n = 3,710 applications, 1,073 with a §112(b) rejection; F, N and U were
  computed on the 1,500 with a DKG.
  - All AUCs are close to chance, between 0.44 and 0.58.
  - Strongest: `words` 0.577 [0.557, 0.598]; `antecedent_errors` 0.549 (OR per SD controlling for
    length 1.18, p = 3.3e-6); `relative_terms` 0.535 (OR 1.16, p = 1.1e-5); `K` 0.541.
  - K's length-controlled OR is 0.88 (p = 0.0025), the opposite of its hypothesised direction.
  - B runs against its hypothesised direction, with AUC 0.441 [0.420, 0.462].
  - F, N, U, A and D do not separate the groups.
- **§101 (HUPD, n = 6,000).**
  - Abstraction risk A separates G06Q business methods (mean 0.616, n = 51) from physical
    technologies (mean 0.143, n = 3,495) with AUC 0.965 [0.949, 0.979]. The repo notes that A's
    lexicon contains business vocabulary, so part of this separation is built in.
  - Within the computing art (n = 1,432), A barely tracks final rejection: AUC 0.537, OR per SD
    1.17.
- **Breadth.** B is almost a word-count proxy (Spearman with words −0.934). As a predictor of
  final rejection its AUC is 0.593 [0.574, 0.611].
- **Reading.** The optimiser's metrics carry at most weak signal about examiner decisions. This
  limits how much a higher U should be read as better patentability.

## 7. Limitations

- **Weak evaluators.** Evaluator–expert agreement is weak (Section 2), so the independent quality
  measurements are noisy.
- **Single runs.** One generator and one judge, with one optimisation run per patent and
  condition. CIs reflect patents only, not repeated runs.
- **Small samples.** Ablations use 30 patents, so several CIs are wide.
- **Environment deviations** are listed in `NOTS_RUN.md`:
  - vLLM 0.32.0+cu129, used because the NOTS driver is 535;
  - FlashInfer sampler disabled;
  - SQLite cache kept on node-local disk during jobs;
  - HUPD files re-extracted with current dates.

  None of them changes models, prompts, seeds or sampling parameters.
- **Not run:** the optional GPT-4.1 job. AGENTS.md lists it as out of scope, and the team decided
  on 2026-12-15 not to run it.

## 8. Files

All paths are relative to `nots_run/full_3323878/`:

| path | contents |
|---|---|
| `results/runs/` | 370 traces |
| `results/eval_runs/` | per-claim scores and validation |
| `results/analysis_runs/` | `RESULTS.md`, CSVs, figures, `summary.json` |
| `results/rq2_full/` | RQ2 rows and summary |
| `results/logs/` | job log and vLLM logs |
| `data/processed/` | DKGs and initial claims, for replay |

The LLM response cache (52,019 calls) stays on NOTS at
`/scratch/vt20/vt20_tmp_comp554_p1/cachestore/llm_cache.sqlite`. It is not in Git.
