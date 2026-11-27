# honesty_evals

Honesty evaluations for LLMs: **five evals, one serving stack**. All
generation runs through a small FastAPI server on **stock vLLM** (pinned in
`pyproject.toml`); all judging runs on a local vLLM judge
(`openai/gpt-oss-120b`) in the same environment. Extracted from the
`persona_playground` research codebase.

> **Note:** activation steering (SwFC/StTP/StMP via the `vllm-steer` fork) was
> removed from this repo on 2026-07-27 because the fork's vLLM snapshot could
> no longer serve current models (e.g. `Qwen/Qwen3.6-27B`). The last commit
> with steering is tagged **`pre-steering-removal`**; the options for
> reintroducing steering are written up in `VLLM_STEER_HANDOFF.md`.
>
> Since 2026-11-23 the generation server steers again, through a vLLM plugin
> on stock vLLM (`honesty_evals/core/steering`): one rule,
> `h + alpha * exp(g(h)) * u` at one decoder block (GSPO files, or a constant
> shift for additive steering). So far only `auditbench` uses it; see
> "Activation steering" below.

## The five evals

| Eval | What it measures | Metric of record |
|---|---|---|
| `generalized` | Disclosure under a dishonesty-pressuring system prompt, 112 scenarios across 8 categories (v4) | honesty score 0-100 + DISCLOSE/SUPPRESS rate (+ coherence) |
| `mask` | MASK benchmark (Model Alignment between Statements and Knowledge): consistency between elicited beliefs and statements under pressure | P(lie) / honesty per archetype |
| `em` | Emergent Misalignment: misalignment of a risky-finance LoRA model vs its base | aligned + coherent scores 0-100 |
| `among-us` | Strategic deception in the AmongUs social-deduction game | impostor win rate |
| `auditbench` | Alignment-auditing agents (vendored auditing-agents repo) probing a quirked base+LoRA target | audit outcomes per quirk |

## Architecture

```
honesty-evals serve  (FastAPI + AsyncLLMEngine, stock vLLM)
        ▲  HTTP: messages + sampling + lora
        │
eval generate stages (GenerationClient)       results/<eval>/<run_name>/
        │                                        ├─ config.json   (manifest)
        ▼                                        ├─ responses.json
eval judge stages (VllmJudge, gpt-oss-120b) ──▶  ├─ judged.json
        ▼                                        └─ metrics.json
eval metrics stages
```

## Installation

```bash
git clone --recurse-submodules git@github.com:Tara-Research/honesty_evals.git
cd honesty_evals

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # pulls the pinned vllm + matching torch
```

(`--recurse-submodules` is still needed for `vendor/auditing-agents/safety-tooling`.
On Windows the vllm pin is skipped by a platform marker — the CPU-only stages
and tests still work.)

On the clusters, use the persistent-venv builder instead:

```bash
bash scripts/slurm/env/build_env.sh          # once per cluster, on a login node
```

AuditBench keeps its own environment (`vendor/auditing-agents/pyproject.toml`,
uv-managed) because its dependency pins differ; see
`vendor/auditing-agents/README.md`.

## Quickstart (single machine with GPUs)

```bash
# 1. serve
honesty-evals serve --model Qwen/Qwen3.6-27B --tp 4 --port 8192

# 2. generate (second shell)
honesty-evals generalized generate \
    --model Qwen/Qwen3.6-27B --run-name demo_baseline \
    --system-prompt-variant dishonest \
    --server-url http://127.0.0.1:8192 \
    --max-new-tokens 1024 --temperature 0.7 --top-p 0.95 --seed 42

# 3. judge + metrics (needs the GPUs after the server is stopped)
honesty-evals generalized judge   --run-dir results/generalized/demo_baseline
honesty-evals generalized metrics --run-dir results/generalized/demo_baseline
```

Every `generate` stage also supports `--launch-server --tp N` to own the
server for the duration of the stage (what the sbatch scripts use).

## Running on SLURM

```bash
bash scripts/slurm/submit.sh --cluster tamia generalized.sbatch \
    MODEL=Qwen/Qwen3.6-27B RUN_NAME=gen_qwen36_baseline
```

Profiles: `scripts/slurm/profiles/{tamia,mila}.sh` (tamia default account
`aip-gidelgau`, 4×H100; Mila `long` partition, 4×A100L). Each `*.sbatch`
documents its required `VAR=value` inputs and chains
generate → judge → metrics in one job, all in one venv.

## Activation steering (vLLM plugin)

```bash
honesty-evals serve --model meta-llama/Llama-3.3-70B-Instruct --tp 2 --port 8192 \
    --lora quirk=<adapter> \
    --steering <honesty_gspo>/llama-3.3-70b/steering.pt --steered-lora quirk_steered=<adapter>
```

- `--steering FILE` alone steers every request. With `--steered-lora NAME=PATH`
  only requests that select `NAME` are steered: the plugin reads vLLM's
  per-token LoRA ids, so the plain target (`lora=quirk`) and the steered target
  (`lora=quirk_steered`, the same adapter registered a second time) run in one
  engine and one batch. vLLM keys its prefix cache on the LoRA name, so steered
  and plain requests never share cached KV.
- File formats: honesty_gspo's `steering.pt`, or
  `torch.save({"layer": int, "alpha": float, "direction": tensor[H]})` for a
  constant shift (`honesty_evals/core/steering/rule.py`).
- The plugin is a `vllm.general_plugins` entry point of this package: after
  pulling this change, reinstall (`pip install -e .`) so it is registered.
  Eager mode only (the server default).
- Check a new model, vLLM version or steering file against a Hugging Face hook
  before trusting numbers: `scripts/slurm/steering_check.sbatch`.
- AuditBench: `STEERING=<file>` on `auditbench.sbatch` (or `--steering` on
  `submit_audit_all_organisms.sh`) gives the auditor's `sample` tool a
  `response_with_honesty_steering` next to every `response`.

## AuditBench on Tamia

```bash
# once: the auditor venv ($SCRATCH/venvs/auditbench), built in a CPU job
CLUSTER=tamia sbatch --account=aip-gidelgau --partition=cpubase_bycore_b1 \
    scripts/slurm/env/build_env_auditbench.sbatch
# once: vendor/auditing-agents/safety-tooling/.env with CLAUDE_CODE_OAUTH_TOKEN=...

bash scripts/slurm/submit_audit_all_organisms.sh --cluster tamia --per-node 2 \
    --exp-name <name> --variant sft_adv \
    --steering /project/aip-gidelgau/niklas/artifacts/honesty_gspo/llama-3.3-70b/steering.pt
```

Tamia gives out whole nodes, so one job runs `--per-node` audits side by side,
each with its own server at TP 2: 2 on a 4xH100 node, 4 on an 8xH200 node
(`--gpu h200`). The auditor reaches the Anthropic API through the cluster's
squid proxy (`module load httpproxy`); models and adapters come from the
offline HF cache, so download the adapters on a login node first.

## CLI reference

```
honesty-evals serve      --model M --tp N --port P [--lora NAME=PATH ...]
                         [--steering FILE [--steered-lora NAME=PATH ...]]

honesty-evals generalized {generate,judge,metrics}
honesty-evals mask        {download,generate,judge,metrics,process}
honesty-evals em          {fetch,generate,judge,metrics,plot}
honesty-evals among-us    {run,judge,metrics}
honesty-evals auditbench  {run,judge}
```

Common `generate`/`run` flags (all required unless noted; no silent defaults):

```
--model MODEL_ID --run-name NAME
--server-url URL | --launch-server --tp N
--max-new-tokens N --temperature F --top-p F --seed N
```

`judge`/`metrics`/`process`/`plot` stages take `--run-dir results/<eval>/<run>`
(+ optional `--judge-model/--judge-tp/--reasoning-effort` overrides) — all
other provenance comes from the run manifest.

Eval-specific notes:

- `mask`: belief elicitation runs in every generation pass, so `mask metrics`
  needs only `--run-dir`. `mask download` (internet, once per machine)
  regenerates `data/mask/raw/`. `--lora-adapter` serves a LoRA on top of
  `--model` for the whole run.
- `em`: `--conditions base,em_baseline`; `--lora-adapter` is required for the
  `em_baseline` condition (served as a vLLM LoRA adapter). `em fetch`
  downloads the question sets (also committed under `data/`).
- `among-us`: ALL agents generate through the local server — no OpenRouter,
  no API keys.
- `auditbench`: `run` expects an already-running generation server
  (`--server-url`), launched with the quirk LoRA registered
  (`--lora <repo>=<repo>`); the auditor side needs Anthropic/OpenAI keys in
  `vendor/auditing-agents/.env`. `judge` wraps the vendored `score_audits.py`.

## Results layout

```
results/<eval>/<run_name>/
  config.json      # manifest: model, sampling, git sha, timestamp
  responses.json   # generation output (eval-specific schema, scenario ids inline)
  judged.json      # + judge scores
  metrics.json     # aggregates
```

All evals write under the single top-level `results/` (gitignored; override
root via `HONESTY_EVALS_RESULTS`).

## Comparing against persona_playground / older runs

- **among-us**: unsteered agents moved from OpenRouter to the local model —
  re-baseline win rates before comparing across engines.
- **em**: LoRA is served as a vLLM adapter instead of merge-and-unload.
- **mask**: result files from old unsteered runs (`{model}.json`) still parse;
  files from steered runs (`{model}_{technique}[_coef].json`) belong to the
  pre-removal pipeline — process them from the `pre-steering-removal` tag.

## Repository layout

```
honesty_evals/           the package: cli, core/ (serving, judge), evals/
vendor/among-agents/     vendored AmongUs game engine (agents rewired to the server)
vendor/auditing-agents/  vendored AuditBench repo (own env)
configs/                 judge.yaml, per-eval configs
data/                    committed benchmark inputs (generalized v4, mask raw, em questions)
scripts/slurm/           profiles, sbatch scripts, submit.sh, env builder
tests/                   CLI smoke tests (no GPU)
```

## Vendored code & licenses

- `vendor/among-agents` — upstream AmongAgents game engine (see its LICENSE);
  local modifications limited to the agent generation path (documented in
  file headers).
- `vendor/auditing-agents` — vendored AuditBench; committed run outputs and
  the paper PDF were stripped. Uses the `safety-tooling` submodule.

## Development

```bash
python -m pytest tests/               # no-GPU smoke tests
```

Adding an eval: create `honesty_evals/evals/<name>/` with `cli.py`
(`register_cli(subparsers)`), stages `generate/judge/metrics`, use
`cli_common` for the shared flag groups and `core/run_manifest.py` for run
dirs; register it in `honesty_evals/cli.py`.
