# Who Grades the Grader? Stress-testing score-guided agentic patent claim optimization

Start with [AGENTS.md](AGENTS.md) for the Rice NOTS setup, pilot, full study and result checks.

This project reconstructs Sharma’s score-guided claim optimizer (IEEE GAISS 2026)
and runs the four stress tests proposed in our preliminary report.

| RQ | Question | Code | Output |
|---|---|---|---|
| RQ1 | Do self-scores diverge from independent evaluators over iterations (metric gaming)? | `apo/analysis/report.py` | `results/analysis_runs/rq1_*` |
| RQ2 | Do the metrics track real examiner outcomes (§112(b), §101 proxies)? | `apo/rq2.py` | `results/rq2_full/` |
| RQ3 | Which components matter (metric drops, OPV swaps, no compliance, one-shot, Self-Refine)? | `apo/run.py` + report | `results/analysis_runs/rq3_*` |
| RQ4 | What does each unit of utility cost (early stop vs. fixed 100 iterations)? | report | `results/analysis_runs/rq4_*` |

All findings are correlational, and nothing here is a legal conclusion. See `docs/DESIGN.md` for
every parameter the original paper left unspecified and why we chose it.

## Layout

```
apo/
  data.py          HUPD parsing, method-claim selection, disclosure approximation, sampling
  dkg.py           Disclosure Knowledge Graph extraction + one-shot drafting
  claimtext.py     claim structure, antecedent-basis check, lexicon matching (spaCy)
  metrics.py       the six objectives B N F D A K and the utility U
  optimizer.py     OPV orchestrator, prompt compiler, editor, compliance agent (LangGraph)
  baselines.py     Self-Refine
  evaluators/      PatentScore reimplementation, LLM judge (absolute + pairwise),
                   PEDANTIC-trained 112(b) model, evaluation runner
  rq2.py           external-validity analyses
  analysis/        RQ1/RQ3/RQ4 tables and figures
  llm.py           OpenAI-compatible client with a response cache and token accounting
config/default.yaml   all parameters and model endpoint profiles (local / nots / openai)
config/lexicons.yaml  the observability database and the §101/§112 lexicons
slurm/                NOTS setup, vLLM launcher, job scripts
```

## Models and endpoints

Every model is called through an OpenAI-compatible `/v1/chat/completions` API, so the same
code runs everywhere. Only the profile changes (`--profile` or `APO_PROFILE`):

| profile | generator | judge | where |
|---|---|---|---|
| `local` | `qwen2.5:7b-instruct` (Ollama) | `gemma3:12b` (Ollama) | laptops: debugging and pilots |
| `nots` | `Qwen/Qwen2.5-7B-Instruct` (vLLM :8000) | `google/gemma-3-12b-it` (vLLM :8001) | NOTS GPU node: real experiments |
| `openai` | `gpt-4.1` (needs `OPENAI_API_KEY`) | local Gemma | optional comparison with the paper |

For manual runs, single endpoints can be redirected with `APO_GENERATOR_URL`, `APO_JUDGE_URL`,
`APO_GENERATOR_MODEL` and `APO_JUDGE_MODEL`.

## Quick start (laptop)

```bash
uv sync                                   # Python 3.12 environment
bash scripts/fetch_data.sh                # HUPD sample, PEDANTIC, PatentScore ratings (~0.7 GB)

# Ollama: 8k context is required (the OpenAI endpoint cannot set num_ctx per request)
ollama pull qwen2.5:7b-instruct && ollama pull gemma3:12b
OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_LOADED_MODELS=3 ollama serve

uv run python -m apo.run pilot --n 5 --n-ablation 2 --max-iters 12   # ~15 min smoke run
uv run python -m apo.run evaluate --out results/pilot --stage collect,auto,patentscore,judge,pairwise
uv run python -m apo.analysis.report --runs results/pilot
uv run python -m apo.rq2 --n-dkg 0 --out results/rq2_local        # programmatic part of RQ2, no LLM needed
```

## Full experiments on Rice NOTS

Follow the [NOTS handoff](AGENTS.md#start-on-nots) from a fresh clone under
`$SHARED_SCRATCH`. The setup script downloads the data omitted from Git.
Run the isolated Slurm pilot first. The checked-in Ollama pilot and preliminary
RQ2 results are examples from development.

The full study produces 370 optimization traces, evaluates them with Gemma
and other scorers, and writes `results/analysis_runs/RESULTS.md`. Review the
validation summary and all four research questions before interpreting the results.

## Data

- **HUPD** (Suzgun et al., NeurIPS 2023), January-2016 sample: patents, disclosures, prior-art reference set.
- **PEDANTIC** (Knappich et al., 2025): 14.5k claims with examiner §112(b) decisions (RQ2, definiteness evaluator).
- **PatentScore** expert ratings (Yoo et al., EMNLP 2025): validation of our evaluators.
- USPTO Office Action data (for §101 labels) needs a USPTO Open Data Portal API key and is not
  used. RQ2's §101 part therefore relies on documented proxies (see `apo/rq2.py`).
