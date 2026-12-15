# NOTS run log (vt20)

Results of running this repository on Rice NOTS. Base commit:
`b2c6d6063e579de9b0bc70e02657fac0f1803023`. This branch (`vt20/nots-results`) is not meant to be
merged into `main`.

Models, prompts, seeds, sampling settings, conditions and the experimental design are unchanged.
The only code change is the two-line `slurm/start_vllm.sh` edit listed below. Every other item
changes the environment only.

## Hardware and software

- GPU node: 2× NVIDIA L40S (46068 MiB each), requested with `--gres=gpu:lovelace:2` on partition
  and account `commons`. NVIDIA driver 535 (CUDA 12.2).
- Generator: Qwen/Qwen2.5-7B-Instruct. Judge: google/gemma-3-12b-it. Both run on vLLM in bf16 with
  `--max-model-len 8192 --gpu-memory-utilization 0.90 --seed 0`, as in `slurm/start_vllm.sh`.
- Environment files are in `nots_run/env/`:
  - `p1env.sh`: shell settings. The HF token is never stored there; it is entered per shell.
  - Package lists: `vllm-cu129-packages*.txt`.
  - Job wrapper and cache snapshot script.

## Deviations from the repository's NOTS instructions (environment only)

1. **vLLM version.** `setup_nots.sh` installs the latest vLLM (0.35.0, built for CUDA 13). Its
   torch build fails on driver 535 with "NVIDIA driver on your system is too old". The run
   therefore uses `vllm==0.32.0+cu129` with torch 2.13.0+cu129, installed in a separate venv
   selected with `VLLM_VENV`.
2. **FlashInfer sampler disabled.** On driver 535, vLLM 0.32's FlashInfer top-k/top-p kernel
   crashed at startup with "TopKMaskLogits failed with error code device kernel image is invalid".
   The run sets `VLLM_USE_FLASHINFER_SAMPLER=0`, so vLLM uses its PyTorch sampler. The sampling
   parameters are unchanged.
3. **`--disable-log-requests` removed** from both `vllm serve` lines in `slurm/start_vllm.sh` (see
   `env/start_vllm.diff`). vLLM 0.32 rejects this flag ("unrecognized arguments"). In 0.32,
   request logging is already off by default (`enable_log_requests: bool = False`), so the
   behaviour matches.
4. **LLM response cache on node-local disk.** `/scratch` is NFS (`vast:/scratch nfs4`). With the
   SQLite cache in WAL mode there, evaluation stalled: in pilot job 3316077, PatentScore scored 1
   claim in about 80 minutes. A `py-spy` dump showed 30 of 32 worker threads blocked in
   `Cache.put` (`apo/llm.py:84`), and the judge server sat at 0–2 running requests.
   - `env/run_localcache.sbatch` runs the unchanged `slurm/run_experiments.slurm`, but points
     `results/cache` to `/tmp` on the compute node.
   - It snapshots the cache to `/scratch` every 20 minutes, 15 minutes before the time limit and
     at exit, using SQLite's online backup followed by a `quick_check`.
   - Cache keys and contents are unchanged. With this wrapper, the remaining pilot evaluation
     finished in about 10 minutes.
5. **HUPD files re-extracted with the current date.** The archive keeps its 2021 file dates.
   Within about a day, `/scratch` removed all 26,808 extracted JSON files and left the archive and
   folders in place, consistent with an age-based purge. The same archive was re-extracted with
   `tar -xzmf`; its sha256 `c8db7a2e…e37f` matches `scripts/fetch_data.sh`.
6. **Paths and home.**
   - Everything is under `/scratch/vt20/vt20_tmp_comp554_p1`.
   - Jobs run with `HOME` pointing to a scratch folder, so nothing is written to `$HOME`.
   - `APO_BACKUP` points to a scratch folder instead of `~/apo_results`.

## Pilot (job 3323050; optimisation by the cancelled job 3316077)

AGENTS.md pass criteria:

- pytest: `9 passed, 1 warning`.
- 28 trace files in `pilot_3323050/results/pilot_nots/*/*.json`, across 11 conditions.
- Validation summary present. PatentScore vs. expert scores (n = 10): Pearson 0.487, Spearman
  0.521.
- `analysis_pilot_nots/summary.json` present, with paired reference `full@12`.
- No missing scores in PatentScore (40 rows), judge (40 rows) or pairwise (36 rows).
- Nothing written to `$HOME`.

Pilot numbers cover 5 patents (2 for ablations) and are a smoke test, not findings.

## Full study

Job 3323878 runs the stages prepare, optimize, evaluate, rq2 and analysis, through
`env/run_localcache.sbatch`. It was submitted on 2026-12-15 and ran on node bb7u13g1.

The job completed (`COMPLETED 0:0`, 4 h 28 min). Evaluate, rq2 and analysis all finished in the
same job. Results and the full write-up are in `FINAL_REPORT.md`.

### Optimize (complete)

- Stage times: prepare 04:18:52, optimize 04:21:27, evaluate 05:19:09 (CST).
- All 370 runs finished with status `done`. Every request returned HTTP 200: 14,886 to the
  generator and 5,245 to the judge. Neither vLLM log contains an error line.
- Budgets reached (iterations min/median/max):

  | condition | runs | iterations |
  |---|---|---|
  | `full` | 50 | 100/100/100 |
  | `drop_*` (6 conditions) | 30 each | 40/40/40 |
  | `no_compliance` | 30 | 40/40/40 |
  | `opv_round_robin` | 30 | 40/40/40 |
  | `opv_random` | 30 | 40/40/40 |
  | `self_refine` | 50 | 0/8/8 |

  A self-refine run can end early when the model stops (`stopped_by_model`).
- `converged_at` only records where the RQ4 rule (eps 0.005, patience 10) would have stopped. Early
  stopping is off, so every run continued to its full budget (`apo/optimizer.py:241-245`).
- In 19 of 30 patents, the `no_compliance` final claim is identical to `full`'s claim at
  iteration 40. With identical prompts and seeds, the response cache returns the same reply. The
  other 11 patents diverge because `full`'s compliance step (every 5 iterations) changed the claim.
- Saved for replay, as AGENTS.md asks, under `full_3323878/`:
  - `results/runs/`: 370 traces.
  - `data/processed/dkg/Qwen_Qwen2.5-7B-Instruct/`: the generated knowledge graphs.
  - `data/processed/initial_claims_Qwen_Qwen2.5-7B-Instruct.jsonl`: the initial claims.
