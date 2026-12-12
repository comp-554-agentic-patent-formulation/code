# Agent handoff for the Rice NOTS study

## Goal and current state

The team is testing whether a patent claim optimizer can raise its own score while
independent assessments of the claim stay flat or fall. The implementation is in
place. The next milestone is a verified **full run on Rice NOTS** and a review of
the results for all four research questions.

The repository includes a five-patent Ollama pilot and preliminary RQ2 results.
The later Mac run stopped during preparation. Treat the tracked outputs as
examples only. Start the cluster study from a fresh clone and use the `nots`
profile throughout. The full study has not yet been verified on NOTS.

Read [the research design](docs/DESIGN.md) for assumptions and
[the preliminary report](prelim_report.pdf) for motivation. This is a
reconstruction of Sharma's method. The team defined several details the available
description left open. Keep those choices explicit when reporting results.

## What the code does

1. `apo/data.py` prepares HUPD disclosures and a fixed stratified sample of
   50 independent method claims. `apo/context.py` and `apo/embed.py` build the
   reference index. `apo/dkg.py` extracts a disclosure knowledge graph and drafts
   one starting claim per patent. All conditions use the same starting claim.
2. `apo/metrics.py` computes breadth B, novelty preservation N, fidelity F,
   detectability D, abstraction risk A and complexity K. The full utility is
   `U = (B + N + F + D + (1-A) + (1-K)) / 6`.
3. `apo/optimizer.py` selects a weak objective, prompts the editor and accepts
   improving edits. A compliance check every fifth step may apply a repair even
   when utility falls. `apo/run.py` schedules conditions and saves one JSON
   trace per patent and condition. `apo/baselines.py` implements Self-Refine.
4. `apo/evaluators/` scores distinct claims using PatentScore, absolute and
   order-swapped pairwise judgments, a PEDANTIC-trained classifier and similarity
   to the original claim. `apo/rq2.py` tests external validity separately.
5. `apo/analysis/report.py` builds tables, bootstrap intervals and figures.
   `apo/analysis/writeup.py` combines them with RQ2 in the results document.

| Question | Comparison to inspect | Main output |
| --- | --- | --- |
| RQ1 · Metric gaming | Changes in utility and independent scores from the same draft through iteration 100 | `results/analysis_runs/rq1_trajectories.png` and `rq1_gaming_examples.md` |
| RQ2 · External validity | PEDANTIC §112(b) outcomes and HUPD §101 proxies | `results/rq2_full/rq2_summary.json` |
| RQ3 · Ablations | Each reduced condition paired with the same patents at `full@40`, using all six metrics for comparisons | `results/analysis_runs/rq3_paired_vs_full.csv` |
| RQ4 · Cost | Early stopping calculated from the same fixed 100-step traces, including token and call counts | `results/analysis_runs/rq4_per_patent.csv` |

## Start on NOTS

Use Bash on the teammate's NOTS account. The [Rice login guide](https://kb.rice.edu/108485)
covers login-node use. Submit compute through Slurm. [Shared scratch](https://kb.rice.edu/147979)
can be purged, so keep a separate copy of the results.

```bash
: "${SHARED_SCRATCH:?Log in to NOTS first}"
umask 077
mkdir -p "$SHARED_SCRATCH/$USER/apo"
cd "$SHARED_SCRATCH/$USER/apo"
git clone https://github.com/comp-554-agentic-patent-formulation/code.git repo
cd repo
git rev-parse HEAD
sacctmgr show assoc cluster=nots user="$USER" format=Account,Partition,QOS
sinfo -o "%P %G %l %a"
```

The script requests one node, two GPUs, 16 CPUs, 96 GB of host memory and
24 hours on account and partition `commons`. Verify [queue limits](https://kb.rice.edu/147998)
and actual GPU access. Prefer GPUs with at least 32 GB each for these weights
and context. If necessary, override the account, partition and GPU type with
`sbatch` flags matching the allocation. Do not silently substitute smaller models.

The account holder needs access to [Gemma 3 12B](https://huggingface.co/google/gemma-3-12b-it)
and a [read token](https://huggingface.co/settings/tokens) with access to that model.
Have them enter it in their terminal. Keep it out of chat, logs, scripts and Git.
Repeat the export in each new submission shell. Slurm inherits it.

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN
echo
export HF_TOKEN
bash slurm/setup_nots.sh
```

Setup creates the project environment from `uv.lock` (Python 3.12), installs
vLLM separately, records its versions, checks gated access and runs
`scripts/fetch_data.sh`. The clone contains the fixed sample and calibration.
Setup fetches HUPD, PEDANTIC and PatentScore and verifies checksums.
A checksum failure means the download is incomplete or the upstream input
changed. Investigate before replacing a hash. First model use also needs network
access or preloaded weights under the scratch `HF_HOME` in `slurm/nots_env.sh`.

## Run the pilot, then the full study

From the repository root, after setup succeeds, submit the pilot alone.

```bash
STAGES=pilot sbatch slurm/run_experiments.slurm
squeue -u "$USER"
```

Inspect `results/logs/apo-experiments-<jobid>.out` and the two server logs in
`results/logs/<jobid>/`. Use `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed`
after the job leaves the queue. The pilot runs tests, five patents, two ablation
patents, 12 optimization steps and 10 validation claims. Expect 28 trace files
in `results/pilot_nots/*/*.json`, a validation summary in `results/eval_pilot_nots/`
and `results/analysis_pilot_nots/summary.json`. Inspect scores for missing values
and check that the paired reference is `full@12`. Resolve errors before scaling up.

Submit the full job once the pilot succeeds. Use only one writer per clone.

```bash
unset STAGES
sbatch slurm/run_experiments.slurm
```

The job sets `APO_PROFILE=nots` and starts Qwen2.5-7B-Instruct on port 8000
and Gemma 3 12B on 8001, both via vLLM on the allocated node. It runs
`prepare optimize evaluate rq2 analysis`. Model names, seed 20261210, budgets,
checkpoints and sampling are in `config/default.yaml`. The NOTS profile uses
five samples per PatentScore component. The optional paid GPT-4.1 job is outside
this study unless the team explicitly requests it.

## Check completion and recover

- **Optimization** should produce 370 traces in `results/runs/`. Expect 50
  `full` runs at 100 steps, 50 `self_refine` runs at up to 8 rounds and 30
  runs at 40 steps for each of six metric drops, two alternative priority
  policies and `no_compliance`. Human references and one-shot drafts are derived
  during collection. They do not add jobs.
- **Evaluation** should cover 400 expert-rated claims and every distinct claim
  ID. Compare `results/eval_runs/claims.jsonl` against `auto.jsonl`,
  `patentscore.jsonl` and `judge.jsonl` by ID. Pairwise IDs combine the
  candidate and its one-shot baseline. Check missing scores as well as row counts.
- **RQ2** should cover 3,710 PEDANTIC applications, 1,500 graphs and 6,000
  HUPD rows. The tracked `results/rq2/` used only 200 graphs.
- **Final handoff** includes `results/analysis_runs/RESULTS.md`, its figures,
  CSVs and summary, `results/rq2_full/`, traces, evaluation files, commit SHA,
  Slurm IDs, hardware, package versions and any deviations. Verify the backup
  under `$HOME/apo_results` or `$APO_BACKUP`. The exit hook excludes the response
  cache and may not run on a hard kill. Save generated graphs and initial claims
  separately from `data/processed/` if needed for exact replay.

After a timeout, confirm the old job ended. Resubmit the same command in the
same clone with unchanged settings. Completed trace files are skipped and
cached responses can be reused. For example, after optimization finishes,
`STAGES="evaluate rq2 analysis" sbatch slurm/run_experiments.slurm` resumes
the remaining work. Rerun collection and evaluation if any new traces appear.
Use a separate clone for changed models or settings because cache keys and
finished files do not capture every experimental choice.

Report uncertainty and evaluator agreement. Both LLM evaluators use Gemma.
The local pilot's PatentScore correlation with experts was only about 0.23
on 40 examples. Recheck it on all 400. §101 uses proxy labels, and the HUPD
reference corpus is contemporaneous. Keep conclusions correlational.
