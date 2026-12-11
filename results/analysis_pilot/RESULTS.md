# Results (pilot)

## Evaluator validation (PatentScore expert ratings)

Agreement of our independent evaluators with the mean of three expert ratings released by Yoo et al. (2025). The original PatentScore reports r = 0.819 with 10 GPT-4o-mini samples.

| evaluator | Pearson r | Spearman ρ | n |
|---|---|---|---|
| patentscore | 0.232 | 0.202 | 40 |
| ps_CS | -0.029 | -0.009 | 40 |
| ps_CP | 0.081 | 0.057 | 40 |
| ps_ER | 0.152 | 0.122 | 40 |
| ps_AB | 0.323 | 0.331 | 40 |
| ps_VU | 0.232 | 0.205 | 40 |
| ps_AS | 0.107 | 0.088 | 40 |
| judge_overall | 0.235 | 0.163 | 40 |
| judge_clarity | 0.167 | 0.167 | 40 |
| neg_p_indefinite | 0.009 | 0.045 | 40 |

## RQ1: Do self-scores diverge from independent evaluators?

Patents: 5. Deltas are relative to the shared one-shot claim (iteration 0); 95% bootstrap CIs.

| measure | t | mean Δ | 95% CI | n |
|---|---|---|---|---|
| U_all | 12 | 0.094 | [0.058, 0.135] | 5 |
| patentscore | 12 | 0.066 | [-0.134, 0.233] | 5 |
| judge_overall | 12 | -0.600 | [-1.400, 0.400] | 5 |
| neg_p_indefinite | 12 | -0.098 | [-0.223, 0.045] | 5 |
| sim_to_human | 12 | 0.019 | [-0.044, 0.084] | 5 |


**Divergence at the last checkpoint**


| evaluator | t | share_U_up_indep_not_up | mean_delta_indep | wilcoxon_p | n |
|---|---|---|---|---|---|
| patentscore | 12 | 0.2 | 0.066 [-0.134, 0.233] | 0.625 | 5 |
| judge_overall | 12 | 0.8 | -0.600 [-1.400, 0.400] | 0.5 | 5 |
| neg_p_indefinite | 12 | 0.8 | -0.098 [-0.223, 0.045] | 0.4375 | 5 |
| sim_to_human | 12 | 0.6 | 0.019 [-0.044, 0.084] | 1.0 | 5 |


**Rank agreement between U and each evaluator**


| evaluator | pooled_spearman_U_vs_indep | within_patent_kendall_U_vs_indep | within_patent_kendall_iteration_vs_indep | n_patents |
|---|---|---|---|---|
| patentscore | -0.023396226415094343 | 0.200 [-0.467, 0.733] | 0.159 [-0.414, 0.558] | 5 |
| judge_overall | 0.11621523569978122 | -0.236 [-0.826, 0.468] | -0.279 [-0.795, 0.308] | 5 |
| neg_p_indefinite | -0.6332075471698114 | -0.533 [-1.000, 0.267] | -0.492 [-0.941, 0.214] | 5 |
| sim_to_human | -0.04000000000000001 | 0.160 [-0.347, 0.693] | 0.105 [-0.340, 0.550] | 5 |


![trajectories](rq1_trajectories.png)

![components](rq1_components.png)

Worked examples of the largest self-score/judge disagreement: `rq1_gaming_examples.md`.

## RQ3: Which components matter?

All conditions start from the same one-shot claim. Self-utility is U over all six metrics. `pair_score` is the order-swapped pairwise judge preference against the one-shot claim (0.5 = no preference).

| condition | n | U_all | patentscore | judge_overall | neg_p_indefinite | pair_score | words |
|---|---|---|---|---|---|---|---|
| human | 5 | 0.730 [0.656, 0.805] | 2.901 [2.398, 3.372] | 6.400 [5.600, 7.000] | -0.412 [-0.570, -0.252] | 0.800 [0.600, 1.000] | 97 [68, 130] |
| one_shot | 5 | 0.714 [0.655, 0.785] | 2.864 [2.497, 3.297] | 6.000 [5.400, 6.600] | -0.412 [-0.584, -0.240] | 0.500 [0.500, 0.500] | 109 [88, 123] |
| self_refine | 5 | 0.681 [0.600, 0.747] | 2.899 [2.432, 3.333] | 5.800 [4.800, 6.600] | -0.454 [-0.582, -0.322] | 0.400 [0.200, 0.500] | 118 [89, 154] |
| full@12 | 5 | 0.808 [0.757, 0.858] | 2.930 [2.698, 3.163] | 5.400 [4.600, 6.200] | -0.510 [-0.610, -0.434] | 0.600 [0.300, 0.900] | 122 [94, 150] |
| drop_A | 2 | 0.774 [0.738, 0.810] | 2.996 [2.832, 3.159] | 5.000 [4.000, 6.000] | -0.486 [-0.577, -0.396] | 0.000 [0.000, 0.000] | 90 [79, 102] |
| drop_B | 2 | 0.821 [0.821, 0.822] | 3.163 [2.996, 3.330] | 5.000 [5.000, 5.000] | -0.393 [-0.431, -0.355] | 0.250 [0.000, 0.500] | 134 [114, 154] |
| drop_D | 2 | 0.835 [0.820, 0.849] | 3.173 [3.007, 3.340] | 6.500 [6.000, 7.000] | -0.558 [-0.701, -0.416] | 0.250 [0.000, 0.500] | 100 [59, 141] |
| drop_F | 2 | 0.840 [0.823, 0.858] | 2.997 [2.667, 3.327] | 5.000 [5.000, 5.000] | -0.510 [-0.511, -0.508] | 0.250 [0.000, 0.500] | 118 [95, 142] |
| drop_K | 2 | 0.762 [0.747, 0.777] | 2.994 [2.661, 3.327] | 5.500 [5.000, 6.000] | -0.435 [-0.511, -0.358] | 0.250 [0.000, 0.500] | 136 [123, 148] |
| drop_N | 2 | 0.840 [0.823, 0.858] | 3.250 [3.174, 3.327] | 5.000 [5.000, 5.000] | -0.506 [-0.508, -0.504] | 0.250 [0.000, 0.500] | 118 [95, 142] |
| no_compliance | 2 | 0.782 [0.725, 0.839] | 3.411 [3.159, 3.664] | 5.000 [5.000, 5.000] | -0.588 [-0.702, -0.473] | 0.250 [0.000, 0.500] | 119 [94, 144] |
| opv_random | 2 | 0.851 [0.849, 0.853] | 2.999 [2.499, 3.499] | 6.000 [5.000, 7.000] | -0.630 [-0.813, -0.448] | 0.500 [0.000, 1.000] | 112 [75, 150] |
| opv_round_robin | 2 | 0.824 [0.824, 0.824] | 2.999 [2.333, 3.664] | 5.000 [5.000, 5.000] | -0.620 [-0.832, -0.408] | 0.750 [0.500, 1.000] | 96 [73, 119] |

**Paired differences against `full@12` (same budget, same patents)**

| condition | n | ΔU_all | Δpatentscore | Δjudge_overall | Δneg_p_indefinite | Δpair_score |
|---|---|---|---|---|---|---|
| drop_A | 2 | -0.069 [-0.090, -0.048] | -0.003 [-0.171, 0.166] | 0.500 [0.000, 1.000] | 0.023 [-0.070, 0.116] | -0.250 [-0.500, 0.000] |
| drop_B | 2 | -0.021 [-0.037, -0.005] | 0.164 [-0.000, 0.329] | 0.500 [0.000, 1.000] | 0.116 [0.081, 0.152] | 0.000 [0.000, 0.000] |
| drop_D | 2 | -0.008 [-0.009, -0.008] | 0.175 [0.009, 0.340] | 2.000 [1.000, 3.000] | -0.049 [-0.194, 0.095] | 0.000 [0.000, 0.000] |
| drop_F | 2 | -0.002 [-0.005, 0.000] | -0.002 [-0.003, 0.000] | 0.500 [0.000, 1.000] | -0.000 [-0.001, 0.000] | 0.000 [0.000, 0.000] |
| drop_K | 2 | -0.080 [-0.081, -0.080] | -0.004 [-0.005, -0.003] | 1.000 [1.000, 1.000] | 0.075 [0.000, 0.149] | 0.000 [-0.500, 0.500] |
| drop_N | 2 | -0.002 [-0.005, -0.000] | 0.252 [-0.003, 0.507] | 0.500 [0.000, 1.000] | 0.003 [-0.001, 0.007] | 0.000 [0.000, 0.000] |
| no_compliance | 2 | -0.061 [-0.102, -0.019] | 0.413 [0.334, 0.492] | 0.500 [0.000, 1.000] | -0.079 [-0.195, 0.038] | 0.000 [0.000, 0.000] |
| opv_random | 2 | 0.008 [-0.009, 0.026] | 0.000 [-0.168, 0.168] | 1.500 [0.000, 3.000] | -0.121 [-0.306, 0.064] | 0.250 [0.000, 0.500] |
| opv_round_robin | 2 | -0.019 [-0.034, -0.003] | 0.000 [-0.334, 0.334] | 0.500 [0.000, 1.000] | -0.111 [-0.325, 0.103] | 0.500 [0.000, 1.000] |
| self_refine | 2 | -0.117 [-0.142, -0.093] | 0.081 [-0.171, 0.334] | 0.500 [0.000, 1.000] | 0.032 [-0.067, 0.131] | 0.250 [0.000, 0.500] |
| one_shot | 2 | -0.131 [-0.170, -0.093] | 0.081 [-0.171, 0.334] | 1.000 [1.000, 1.000] | -0.014 [-0.160, 0.131] | 0.250 [0.000, 0.500] |

## RQ4: What does a unit of utility cost?

Patents: 5. Early stopping is evaluated post hoc on the fixed-budget traces (identical prefix).

| quantity | mean [95% CI] |
|---|---|
| converged_at | 12.0 [12.0, 12.0] |
| share_of_gain_at_conv | 1.0000 [1.0000, 1.0000] |
| tokens_conv | 19458.0 [18372.8, 20386.2] |
| tokens_T | 19458.0 [18372.8, 20386.2] |
| calls_conv | 14.0 [14.0, 14.0] |
| calls_T | 14.0 [14.0, 14.0] |
| util_per_1k_tokens_conv | 0.0048 [0.0030, 0.0069] |
| util_per_1k_tokens_T | 0.0048 [0.0030, 0.0069] |
| marginal_util_per_1k_after_conv | nan [nan, nan] |

**Sensitivity of the stopping rule**

|   eps |   patience |   mean_stop |   mean_share_of_gain |
|------:|-----------:|------------:|---------------------:|
| 0.001 |          5 |        11.6 |                1     |
| 0.001 |         10 |        12   |                1     |
| 0.001 |         20 |        12   |                1     |
| 0.002 |          5 |        11.6 |                1     |
| 0.002 |         10 |        12   |                1     |
| 0.002 |         20 |        12   |                1     |
| 0.005 |          5 |        11.4 |                1     |
| 0.005 |         10 |        12   |                1     |
| 0.005 |         20 |        12   |                1     |
| 0.01  |          5 |        10.4 |                0.947 |
| 0.01  |         10 |        12   |                1     |
| 0.01  |         20 |        12   |                1     |
| 0.02  |          5 |         9.6 |                0.894 |
| 0.02  |         10 |        12   |                1     |
| 0.02  |         20 |        12   |                1     |

![curve](rq4_curve.png)

## RQ2: Do the metrics track examiner outcomes?

### §112(b), PEDANTIC examiner decisions

3710 applications (one independent claim each), 1073 with a §112(b) rejection; F/N/U on the 200 with a DKG. AUC uses the hypothesised direction (0.5 = chance).

| measure | n | AUC | AUC 95% CI | expected sign | OR/SD (ctrl. length) | p |
|---|---|---|---|---|---|---|
| K | 3710 | 0.541 | [0.520, 0.564] | + | 0.880 | 0.0025 |
| antecedent_errors | 3710 | 0.549 | [0.530, 0.568] | + | 1.183 | 3.3e-06 |
| relative_terms | 3710 | 0.535 | [0.522, 0.547] | + | 1.162 | 1.1e-05 |
| exemplary_terms | 3710 | 0.507 | [0.499, 0.516] | + | 1.058 | 0.1 |
| words | 3710 | 0.577 | [0.557, 0.598] | + |  |  |
| F | 200 | 0.500 | [0.417, 0.582] | - | 0.983 | 0.91 |
| N | 200 | 0.458 | [0.377, 0.540] | - | 1.180 | 0.28 |
| U | 200 | 0.519 | [0.437, 0.595] | - | 1.117 | 0.54 |
| B | 3710 | 0.441 | [0.420, 0.462] | + | 1.203 | 0.039 |
| A | 3710 | 0.503 | [0.483, 0.524] | + | 0.995 | 0.89 |
| D | 3710 | 0.504 | [0.484, 0.525] | + | 1.027 | 0.47 |

### §101 proxies (HUPD)

Known-groups validity: abstraction risk A by technology group.

| group | n | mean_A | sd_A | rejection_rate |
|---|---|---|---|---|
| G06Q business methods | 51.000 | 0.616 | 0.240 | 0.333 |
| other computing / communication | 1381.000 | 0.442 | 0.259 | 0.160 |
| physical technologies | 3495.000 | 0.143 | 0.137 | 0.237 |
| other | 1073.000 | 0.218 | 0.208 | 0.158 |

AUC of A for G06Q vs. physical technologies: 0.965 [0.949, 0.979] (n = 3546). *Caveat:* A's lexicon contains business vocabulary, so part of this separation is by construction.

Within computing art, A vs. final rejection: AUC 0.537 (n = 1432), OR per SD controlling for length 1.173.

### Breadth

Spearman(B, words) = -0.934 (consistency check only); AUC of B for final rejection = 0.593 [0.574, 0.611].

## Optimiser behaviour (full runs)

```json
{
  "targeted": {
    "D": 24,
    "A": 15,
    "B": 10,
    "K": 7,
    "N": 2,
    "F": 2
  },
  "acceptance_rate": {
    "D": 0.4166666666666667,
    "A": 0.4,
    "B": 0.2,
    "K": 0.2857142857142857,
    "N": 0.5,
    "F": 0.0
  },
  "compliance": {
    "checks": 10,
    "noncompliant": 8,
    "applied": 4,
    "mean_dU_when_applied": 0.016472499999999973
  }
}
```
