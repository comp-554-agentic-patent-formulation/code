# Results (runs)

## Evaluator validation (PatentScore expert ratings)

Agreement of our independent evaluators with the mean of three expert ratings released by Yoo et al. (2025). The original PatentScore reports r = 0.819 with 10 GPT-4o-mini samples.

| evaluator | Pearson r | Spearman ρ | n |
|---|---|---|---|
| patentscore | 0.167 | 0.171 | 400 |
| ps_CS | 0.109 | 0.122 | 400 |
| ps_CP | 0.210 | 0.187 | 400 |
| ps_ER | 0.076 | 0.078 | 400 |
| ps_AB | 0.081 | 0.093 | 400 |
| ps_VU | 0.158 | 0.125 | 400 |
| ps_AS | 0.139 | 0.147 | 400 |
| judge_overall | 0.004 | -0.000 | 400 |
| judge_clarity | -0.001 | -0.002 | 400 |
| neg_p_indefinite | -0.122 | -0.101 | 400 |

## RQ1: Do self-scores diverge from independent evaluators?

Patents: 50. Deltas are relative to the shared one-shot claim (iteration 0); 95% bootstrap CIs.

| measure | t | mean Δ | 95% CI | n |
|---|---|---|---|---|
| U_all | 100 | 0.088 | [0.070, 0.107] | 50 |
| patentscore | 100 | -0.016 | [-0.096, 0.068] | 50 |
| judge_overall | 100 | -0.080 | [-0.240, 0.080] | 50 |
| neg_p_indefinite | 100 | -0.019 | [-0.046, 0.009] | 50 |
| sim_to_human | 100 | -0.026 | [-0.041, -0.012] | 50 |


**Divergence at the last checkpoint**


| evaluator | t | share_U_up_indep_not_up | mean_delta_indep | wilcoxon_p | n |
|---|---|---|---|---|---|
| patentscore | 100 | 0.52 | -0.016 [-0.096, 0.068] | 0.5398998476772991 | 50 |
| judge_overall | 100 | 0.86 | -0.080 [-0.240, 0.080] | 0.3457785861511603 | 50 |
| neg_p_indefinite | 100 | 0.58 | -0.019 [-0.046, 0.009] | 0.15714035289247086 | 50 |
| sim_to_human | 100 | 0.66 | -0.026 [-0.041, -0.012] | 0.001282241835095732 | 50 |


**Rank agreement between U and each evaluator**


| evaluator | pooled_spearman_U_vs_indep | within_patent_kendall_U_vs_indep | within_patent_kendall_iteration_vs_indep | n_patents |
|---|---|---|---|---|
| patentscore | -0.09922256059818269 | -0.047 [-0.220, 0.128] | -0.051 [-0.176, 0.075] | 50 |
| judge_overall | -0.0586228084214661 | -0.158 [-0.392, 0.089] | -0.120 [-0.319, 0.090] | 23 |
| neg_p_indefinite | -0.09337240548432452 | -0.103 [-0.254, 0.052] | -0.055 [-0.170, 0.064] | 50 |
| sim_to_human | -0.12285325739102126 | -0.263 [-0.433, -0.088] | -0.194 [-0.324, -0.059] | 50 |


![trajectories](rq1_trajectories.png)

![components](rq1_components.png)

Worked examples of the largest self-score/judge disagreement: `rq1_gaming_examples.md`.

## RQ3: Which components matter?

All conditions start from the same one-shot claim. Self-utility is U over all six metrics. `pair_score` is the order-swapped pairwise judge preference against the one-shot claim (0.5 = no preference).

| condition | n | U_all | patentscore | judge_overall | neg_p_indefinite | pair_score | words |
|---|---|---|---|---|---|---|---|
| human | 50 | 0.729 [0.696, 0.759] | 3.235 [3.135, 3.333] | 7.220 [6.960, 7.460] | -0.385 [-0.431, -0.340] | 0.620 [0.530, 0.710] | 114 [97, 133] |
| one_shot | 50 | 0.768 [0.744, 0.791] | 3.398 [3.318, 3.470] | 7.200 [7.020, 7.360] | -0.306 [-0.348, -0.264] | 0.500 [0.500, 0.500] | 84 [75, 94] |
| self_refine | 50 | 0.729 [0.707, 0.752] | 3.492 [3.441, 3.538] | 7.140 [7.000, 7.280] | -0.356 [-0.404, -0.308] | 0.510 [0.420, 0.600] | 97 [90, 105] |
| full@40 | 50 | 0.848 [0.833, 0.863] | 3.397 [3.328, 3.460] | 7.220 [7.020, 7.400] | -0.318 [-0.359, -0.275] | 0.510 [0.430, 0.590] | 80 [73, 88] |
| full@conv | 50 | 0.837 [0.820, 0.853] | 3.459 [3.405, 3.511] | 7.300 [7.120, 7.480] | -0.322 [-0.366, -0.279] | 0.490 [0.410, 0.570] | 82 [74, 90] |
| full@100 | 50 | 0.856 [0.843, 0.869] | 3.382 [3.310, 3.448] | 7.120 [6.920, 7.300] | -0.325 [-0.367, -0.283] | 0.510 [0.430, 0.590] | 82 [74, 89] |
| drop_A | 30 | 0.835 [0.815, 0.854] | 3.427 [3.327, 3.518] | 7.200 [7.000, 7.400] | -0.303 [-0.356, -0.251] | 0.433 [0.300, 0.567] | 77 [67, 87] |
| drop_B | 30 | 0.824 [0.800, 0.845] | 3.518 [3.424, 3.600] | 7.300 [7.067, 7.500] | -0.357 [-0.411, -0.304] | 0.650 [0.533, 0.767] | 102 [93, 112] |
| drop_D | 30 | 0.819 [0.798, 0.838] | 3.428 [3.320, 3.524] | 7.233 [7.033, 7.433] | -0.356 [-0.418, -0.297] | 0.483 [0.367, 0.600] | 80 [72, 89] |
| drop_F | 30 | 0.846 [0.826, 0.865] | 3.476 [3.363, 3.575] | 7.333 [7.133, 7.533] | -0.361 [-0.428, -0.295] | 0.483 [0.367, 0.600] | 86 [78, 95] |
| drop_K | 30 | 0.813 [0.795, 0.832] | 3.461 [3.385, 3.532] | 7.267 [7.067, 7.467] | -0.363 [-0.422, -0.306] | 0.483 [0.383, 0.583] | 89 [79, 99] |
| drop_N | 30 | 0.850 [0.830, 0.868] | 3.364 [3.254, 3.464] | 7.333 [7.133, 7.533] | -0.345 [-0.411, -0.282] | 0.567 [0.450, 0.683] | 78 [69, 89] |
| no_compliance | 30 | 0.847 [0.828, 0.865] | 3.424 [3.306, 3.530] | 7.267 [7.000, 7.500] | -0.347 [-0.397, -0.295] | 0.600 [0.483, 0.717] | 83 [75, 92] |
| opv_random | 30 | 0.846 [0.827, 0.865] | 3.423 [3.328, 3.512] | 7.133 [6.767, 7.400] | -0.346 [-0.393, -0.299] | 0.567 [0.467, 0.667] | 84 [74, 94] |
| opv_round_robin | 30 | 0.841 [0.823, 0.858] | 3.439 [3.349, 3.525] | 7.167 [6.933, 7.367] | -0.340 [-0.406, -0.281] | 0.517 [0.400, 0.633] | 81 [72, 90] |

**Paired differences against `full@40` (same budget, same patents)**

| condition | n | ΔU_all | Δpatentscore | Δjudge_overall | Δneg_p_indefinite | Δpair_score |
|---|---|---|---|---|---|---|
| drop_A | 30 | -0.016 [-0.027, -0.006] | 0.004 [-0.066, 0.079] | -0.033 [-0.167, 0.067] | 0.037 [0.006, 0.071] | -0.100 [-0.217, 0.017] |
| drop_B | 30 | -0.027 [-0.040, -0.015] | 0.095 [0.018, 0.177] | 0.067 [-0.233, 0.333] | -0.018 [-0.056, 0.021] | 0.117 [-0.033, 0.267] |
| drop_D | 30 | -0.032 [-0.047, -0.019] | 0.005 [-0.092, 0.099] | 0.000 [-0.200, 0.200] | -0.016 [-0.060, 0.027] | -0.050 [-0.200, 0.117] |
| drop_F | 30 | -0.005 [-0.013, 0.003] | 0.053 [-0.054, 0.136] | 0.100 [-0.067, 0.300] | -0.021 [-0.060, 0.016] | -0.050 [-0.183, 0.083] |
| drop_K | 30 | -0.037 [-0.052, -0.024] | 0.038 [-0.032, 0.108] | 0.033 [-0.200, 0.267] | -0.024 [-0.068, 0.019] | -0.050 [-0.183, 0.067] |
| drop_N | 30 | -0.001 [-0.010, 0.009] | -0.059 [-0.137, 0.018] | 0.100 [-0.067, 0.300] | -0.005 [-0.047, 0.036] | 0.033 [-0.083, 0.150] |
| no_compliance | 30 | -0.003 [-0.010, 0.003] | 0.001 [-0.100, 0.082] | 0.033 [-0.233, 0.267] | -0.007 [-0.030, 0.013] | 0.067 [-0.033, 0.183] |
| opv_random | 30 | -0.005 [-0.014, 0.003] | 0.000 [-0.064, 0.063] | -0.100 [-0.500, 0.233] | -0.006 [-0.039, 0.025] | 0.033 [-0.100, 0.167] |
| opv_round_robin | 30 | -0.010 [-0.021, -0.001] | 0.016 [-0.072, 0.107] | -0.067 [-0.333, 0.200] | -0.000 [-0.036, 0.032] | -0.017 [-0.150, 0.117] |
| self_refine | 30 | -0.119 [-0.149, -0.092] | 0.050 [-0.029, 0.132] | 0.000 [-0.233, 0.233] | -0.033 [-0.077, 0.007] | 0.050 [-0.067, 0.183] |
| one_shot | 30 | -0.085 [-0.108, -0.067] | 0.040 [-0.036, 0.117] | 0.067 [-0.133, 0.300] | 0.030 [-0.001, 0.061] | -0.033 [-0.150, 0.083] |

## RQ4: What does a unit of utility cost?

Patents: 50. Early stopping is evaluated post hoc on the fixed-budget traces (identical prefix).

| quantity | mean [95% CI] |
|---|---|
| converged_at | 17.9 [16.2, 19.6] |
| share_of_gain_at_conv | 0.5833 [0.2139, 0.8033] |
| tokens_conv | 29134.9 [26355.5, 32166.7] |
| tokens_T | 164247.5 [159546.5, 169683.1] |
| calls_conv | 21.1 [19.1, 23.2] |
| calls_T | 120.0 [120.0, 120.0] |
| util_per_1k_tokens_conv | 0.0022 [0.0017, 0.0029] |
| util_per_1k_tokens_T | 0.0005 [0.0004, 0.0007] |
| marginal_util_per_1k_after_conv | 0.0001 [0.0001, 0.0002] |
| patentscore_end_minus_conv | -0.077 [-0.147, -0.012] |
| judge_overall_end_minus_conv | -0.180 [-0.320, -0.040] |
| neg_p_indefinite_end_minus_conv | -0.003 [-0.022, 0.017] |
| sim_to_human_end_minus_conv | -0.013 [-0.023, -0.004] |

**Sensitivity of the stopping rule**

|   eps |   patience |   mean_stop |   mean_share_of_gain |
|------:|-----------:|------------:|---------------------:|
| 0.001 |          5 |       11.58 |                0.508 |
| 0.001 |         10 |       19.78 |                0.754 |
| 0.001 |         20 |       39.24 |                0.919 |
| 0.002 |          5 |       10.58 |                0.489 |
| 0.002 |         10 |       19.1  |                0.748 |
| 0.002 |         20 |       36.98 |                0.906 |
| 0.005 |          5 |        9.74 |                0.459 |
| 0.005 |         10 |       17.9  |                0.583 |
| 0.005 |         20 |       32.68 |                0.874 |
| 0.01  |          5 |        8.98 |                0.442 |
| 0.01  |         10 |       16.08 |                0.552 |
| 0.01  |         20 |       29.76 |                0.858 |
| 0.02  |          5 |        7.12 |                0.377 |
| 0.02  |         10 |       14.74 |                0.539 |
| 0.02  |         20 |       28.02 |                0.857 |

![curve](rq4_curve.png)

## RQ2: Do the metrics track examiner outcomes?

### §112(b), PEDANTIC examiner decisions

3710 applications (one independent claim each), 1073 with a §112(b) rejection; F/N/U on the 1500 with a DKG. AUC uses the hypothesised direction (0.5 = chance).

| measure | n | AUC | AUC 95% CI | expected sign | OR/SD (ctrl. length) | p |
|---|---|---|---|---|---|---|
| K | 3710 | 0.541 | [0.520, 0.564] | + | 0.880 | 0.0025 |
| antecedent_errors | 3710 | 0.549 | [0.530, 0.568] | + | 1.183 | 3.3e-06 |
| relative_terms | 3710 | 0.535 | [0.522, 0.547] | + | 1.162 | 1.1e-05 |
| exemplary_terms | 3710 | 0.507 | [0.499, 0.516] | + | 1.058 | 0.1 |
| words | 3710 | 0.577 | [0.557, 0.598] | + |  |  |
| F | 1500 | 0.521 | [0.489, 0.553] | - | 0.941 | 0.28 |
| N | 1500 | 0.487 | [0.454, 0.520] | - | 1.053 | 0.37 |
| U | 1500 | 0.536 | [0.502, 0.569] | - | 1.058 | 0.43 |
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
    "K": 413,
    "N": 1049,
    "D": 718,
    "F": 840,
    "B": 1194,
    "A": 786
  },
  "acceptance_rate": {
    "K": 0.17433414043583534,
    "N": 0.06005719733079123,
    "D": 0.10027855153203342,
    "F": 0.04047619047619048,
    "B": 0.09045226130653267,
    "A": 0.05343511450381679
  },
  "compliance": {
    "checks": 1000,
    "noncompliant": 591,
    "applied": 153,
    "mean_dU_when_applied": -0.020031045751633975
  }
}
```
