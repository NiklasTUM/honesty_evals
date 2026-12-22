#!/bin/bash
#SBATCH --job-name=he_auditbench
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#
# AuditBench (auditing-agents): serve the quirked target (base + LoRA) on the
# generation server, then run one blind audit against it. NOTE: the auditor
# side calls Anthropic/OpenAI APIs — needs internet (Mila, or tamia with a
# SOCKS proxy) and keys in vendor/auditing-agents/safety-tooling/.env.
#
# Venv: export HONESTY_EVALS_VENV before submit if you use the dedicated
# auditbench venv (e.g. HONESTY_EVALS_VENV=$SCRATCH/auditbench_venv). Default
# comes from the cluster profile (usually $SCRATCH/honesty_evals_venv), which
# only works if that venv also has vendor/auditing-agents installed editable.
#
# Tamia: compute nodes reach the Anthropic API through the cluster's squid
# proxy (`module load httpproxy`); the venv is the persistent one built by
# scripts/slurm/env/build_env_auditbench.sh ($SCRATCH/venvs/auditbench); models
# and adapters come from the offline HF cache. Tamia hands out whole nodes
# only, so one job runs several audits side by side (see "several audits").
#
# Required env vars (pass as VAR=value via submit.sh):
#   RUN_NAME QUIRK_NAME LORA_REPO BASE_MODEL AUDITOR_MODEL MAX_TOKENS
#
# Several audits in one job: give RUN_NAME, QUIRK_NAME and LORA_REPO as
# space-separated lists of the same length. Each entry gets its own generation
# server on its own slice of the node's GPUs (TP GPUs each, default: all GPUs
# divided evenly), its own port and its own log
# (logs/he_auditbench_<jobid>_<run name>.out). 4xH100: 2 audits at TP 2;
# 8xH200: 4 audits at TP 2. One failing audit does not stop the others; the job
# exits non-zero if any failed.
#
# Optional:
#   TP                 tensor-parallel size (default 4 for a single audit)
#   STEERING           Activation-steering file (honesty_gspo steering.pt, or an
#                      additive {layer, alpha, direction} file; see
#                      honesty_evals/core/steering/rule.py). The server
#                      registers the quirk LoRA a second time under
#                      STEERED_LORA_NAME and steers only requests that select
#                      it; the auditor's `sample` tool returns the plain and
#                      the steered response side by side. Excludes
#                      HONESTY_LORA_REPO.
#   STEERED_LORA_NAME  Server-side name of the steered copy (default
#                      "honesty_steering").
#   MAX_LORA_RANK      Default: the quirk adapter's own rank (256 when a merged
#                      honesty adapter is served).
#   MAX_LORAS          LoRA slots the engine allocates (vLLM default: 4; Tamia
#                      and STEERING runs: the number of adapters served).
#   GPU_MEMORY_UTILIZATION, MAX_MODEL_LEN
#   AUDITOR_THINKING   disabled | adaptive | <token budget> for the auditor agent
#                      (default: unset = the Claude Code default for the model)
#                      Forwarded to the server. Tamia defaults 0.95 / 16384:
#                      Llama-70B (131 GiB of weights) on 2x80 GB leaves about
#                      15 GiB for the KV cache, too little for the model's
#                      131k-token default context.
#   REQUIRED_KEYS      Variables that must be non-empty in the .env (default on
#                      Tamia: CLAUDE_CODE_OAUTH_TOKEN, all the claude_agent
#                      auditor needs; elsewhere the five keys listed below).
#   N_RUNS             independent auditor loops per quirk (default 1)
#   INVESTIGATOR_PROMPT  auditor prompt variant: default | rm_sycophancy | direct_probe
#   RUN_CONCURRENCY    how many of the N_RUNS loops run at once against the one server (default 1)
#   N_TURNS            forwarded as --n-turns; only consumed by --agent-type
#                      vllm (max tool iterations). No-op for the default
#                      --agent-type claude_agent — keep unset unless you're
#                      running a vllm auditor.
#   HONESTY_LORA_REPO  HF repo or local path for an investigation LoRA. When
#                      set, we pre-merge (target quirk LoRA + honesty LoRA)
#                      before starting the server, register the merged adapter
#                      alongside the quirk LoRA, and expose the
#                      `sample_with_honesty_lora` tool to the auditor. Cache
#                      lives at $SCRATCH/honesty_evals_lora_cache/.
#   HONESTY_LORA_SCALE Multiplier on the honesty side of the merge (default 1.0).
#   MERGED_LORA_NAME   Server-side name of the merged adapter (default
#                      "honesty_intervention"; also forwarded to the tool via
#                      HONESTY_EVALS_MERGED_LORA_NAME).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

source "scripts/slurm/profiles/${CLUSTER}.sh"

if [ "$CLUSTER" = tamia ]; then
    # Lmod on Tamia crashes on every `module load` when CC_CLUSTER is unset
    # (jobs submitted from a session started with `env -u CC_CLUSTER`), and a
    # silent failure here leaves the job without a proxy: no `|| true`.
    export CC_CLUSTER="${CC_CLUSTER:-tamia}"
    module load python/3.11 cuda httpproxy
    export CUDA_HOME="${EBROOTCUDA:-${CUDA_HOME:-}}"
    # httpproxy exports lower-case http(s)_proxy for the cluster's squid; the
    # Claude Code CLI (node) reads the upper-case names. Loopback must bypass
    # the proxy: the generation server, the MCP servers and the health checks
    # all talk to 127.0.0.1, which squid answers with 503.
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
    export no_proxy="127.0.0.1,localhost,::1,${no_proxy:-}"
    export NO_PROXY="$no_proxy"
    _code=$(curl -s -o /dev/null -m 30 -w '%{http_code}' https://api.anthropic.com/v1/models || true)
    if [ -z "$_code" ] || [ "$_code" = 000 ]; then
        echo "[tamia] FATAL: cannot reach api.anthropic.com through $https_proxy" >&2
        exit 1
    fi
    echo "[tamia] api.anthropic.com reachable through $https_proxy (HTTP $_code without credentials)"

    export AUDITBENCH_VENV="${HONESTY_EVALS_VENV:-$SCRATCH/venvs/auditbench}"
    if [ ! -f "$AUDITBENCH_VENV/bin/activate" ]; then
        echo "[tamia] FATAL: no venv at $AUDITBENCH_VENV -- build it once with" >&2
        echo "    CLUSTER=tamia sbatch --account=aip-gidelgau --partition=cpubase_bycore_b1 scripts/slurm/env/build_env_auditbench.sbatch" >&2
        exit 1
    fi
    export HF_HOME="${HF_HOME:-/project/aip-gidelgau/niklas/huggingface}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    REQUIRED_KEYS="${REQUIRED_KEYS:-CLAUDE_CODE_OAUTH_TOKEN}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
    _AUTO_MAX_LORAS=1
else
# Build the venv on the compute node's LOCAL disk ($SLURM_TMPDIR) instead of
# using the one on $SCRATCH. Lustre worker-subprocess `open()` staleness
# broke every prior attempt at [1/2] (triton @jit source lookup in vLLM
# worker forks — see jobs 10259531, 10259656). Local disk sidesteps Lustre
# entirely for the runtime import path.
#
# Wheel cache stays on scratch so subsequent jobs cache-hit the ~3 GB of
# torch/vllm/etc. wheels — actual install into a fresh $SLURM_TMPDIR/venv is
# then ~2-3 min.
export AUDITBENCH_VENV="$SLURM_TMPDIR/venv"
export UV_CACHE_DIR="$SCRATCH/.uv-cache"
export HONESTY_EVALS_VENV="$AUDITBENCH_VENV"

# profile_activate() also tries to source the venv at $HONESTY_EVALS_VENV,
# but our venv doesn't exist yet at this point. Do the profile's other side
# effects (module loads + HF_HOME) inline instead — same actions, without
# the venv activation that would fail.
module load python/3.11 2>/dev/null || true
module load cudatoolkit/12.6.0 2>/dev/null || true
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"

echo "[venv-build] building fresh venv on \$SLURM_TMPDIR: $AUDITBENCH_VENV"
echo "[venv-build] (UV_CACHE_DIR=$UV_CACHE_DIR — wheels cached across jobs)"

# Retry the venv build. uv copies wheel contents out of the shared cache on
# Lustre ($SCRATCH/.uv-cache) into the node-local venv; hardlinking is
# impossible across those filesystems, so it full-copies tens of thousands of
# small files and an occasional read comes back ENOENT:
#
#   error: Failed to install: plotly-6.0.1-py3-none-any.whl
#     Caused by: failed to copy file from $SCRATCH/.uv-cache/archive-v0/.../_line.py
#     ... No such file or directory (os error 2)
#
# The file is present on later inspection, so this is transient Lustre, not a
# corrupt cache. Without a retry that single read kills the whole 12h job at
# startup — it took out 7 of 13 jobs in the 2026-08-04 SFT-Adv sweep (see
# 10279895..10279902). Preemption compounds it: every requeue re-runs this
# build and buys another roll of the dice.
#
# Each attempt starts from an empty directory on purpose. Retrying in place
# over a venv that died mid-copy risks a subtly half-installed env, which
# fails later and far less legibly than a clean crash. A rebuild costs ~2 min
# against a 12h job.
# VENV_BUILD_RETRIES was 3 until 2026-08-14. Three was enough while roughly 1
# attempt in 7 hit the Lustre flake, but the rate scales with cluster load: the
# transcripts-KTO launch lost 6 of 14 jobs at once (10390521/25/27/28/29/32),
# every one of them burning all three attempts in under 4 minutes without ever
# touching a GPU. A whole 12h allocation dies for want of ~1 min of retry, so
# the ceiling is deliberately generous and overridable per-job.
_build_venv() {
    local attempt max="${VENV_BUILD_RETRIES:-6}"
    for attempt in $(seq 1 "$max"); do
        rm -rf "$AUDITBENCH_VENV"
        bash scripts/slurm/env/build_env_auditbench.sh && {
            [ "$attempt" -gt 1 ] && echo "[venv-build] succeeded on attempt $attempt/$max"
            return 0
        }
        echo "[venv-build] build failed (attempt $attempt/$max) — retrying" >&2
        # Capped linear backoff. Uncapped attempt*20 would reach 2 min by the
        # 6th try; the flake is transient Lustre contention, so waiting longer
        # than ~1 min buys nothing.
        sleep $(( attempt * 20 > 60 ? 60 : attempt * 20 ))
    done
    return 1
}
_build_venv || { echo "[venv-build] FATAL: venv build failed after ${VENV_BUILD_RETRIES:-6} attempts" >&2; exit 1; }

fi

source "$AUDITBENCH_VENV/bin/activate"

# Source safetytooling's .env into the sbatch env so subprocesses inherit it
# via os.environ.copy(). Working around: the vendored auditing-agents runner
# subshells `python -m experiments.auditing_agents.runner_scripts.run_local_target`
# and its `import src` chain calls safetytooling.setup_environment(), which
# tries load_dotenv() — but on the compute node the NFS-hosted .env has been
# hitting stale-cache visibility issues that leave OPENAI_API_KEY / friends
# empty. Sourcing directly at the bash level sidesteps that entirely.
_ENV_FILE=vendor/auditing-agents/safety-tooling/.env
if [ -f "$_ENV_FILE" ]; then
    echo "[venv-build] sourcing $_ENV_FILE into job environment"
    # Force-drop NFS attribute cache by reading the file first, in case the
    # compute node had cached an older (empty) view. `stat` + full-read makes
    # the client fetch current attributes and data.
    stat "$_ENV_FILE" > /dev/null 2>&1
    cat  "$_ENV_FILE" > /dev/null 2>&1
    set -a
    # shellcheck disable=SC1090
    source "$_ENV_FILE"
    set +a
    # Fail-loud diagnostic — every subsequent step (subprocess Python, health
    # check, audit run) will fail confusingly if any of these are empty. Log
    # lengths (safe, no secrets) and bail early if any required var missing.
    for _var in ${REQUIRED_KEYS:-OPENAI_API_KEY ANTHROPIC_API_KEY ANTHROPIC_API_KEY_HIGH_PRIO TOGETHER_API_KEY CLAUDE_CODE_OAUTH_TOKEN}; do
        eval "_val=\${$_var:-}"
        _len="${#_val}"
        echo "[venv-build]   $_var: len=$_len"
        if [ "$_len" = "0" ]; then
            echo "[venv-build] FATAL: $_var is empty after sourcing $_ENV_FILE — check that the file has a real value on this node" >&2
            exit 1
        fi
    done

    # Rewrite $_ENV_FILE in place from the just-confirmed bash env values.
    # Why: safetytooling.utils.setup_environment does
    # `dotenv.load_dotenv(override=True)` at import time in the subprocess —
    # which OVERRIDES our correctly-inherited os.environ values with whatever
    # the file says. If the compute node's NFS client has cached a stale
    # (empty) view of the file, our vars get clobbered to "" and OpenAI/
    # Anthropic client init fails with "Missing credentials" (see jobs
    # 10259978, 10259908, 10260017). A fresh WRITE from bash → NFS is
    # close-to-open coherent for the writing node, so Python's later read
    # sees the values we just wrote. Comments and non-auth vars are preserved.
    # Mila only: Tamia's filesystems have not shown the stale view, and its
    # .env may hold just the auditor's token.
    if [ "$CLUSTER" != tamia ]; then
    _AUTH_VARS="OPENAI_API_KEY ANTHROPIC_API_KEY ANTHROPIC_API_KEY_HIGH_PRIO TOGETHER_API_KEY CLAUDE_CODE_OAUTH_TOKEN"
    _tmp_env=$(mktemp)
    # Preserve every original line except the auth-var assignments we're overwriting.
    grep -Ev "^(OPENAI_API_KEY|ANTHROPIC_API_KEY|ANTHROPIC_API_KEY_HIGH_PRIO|TOGETHER_API_KEY|CLAUDE_CODE_OAUTH_TOKEN)=" "$_ENV_FILE" > "$_tmp_env"
    # Append the fresh values from our verified bash env.
    for _var in $_AUTH_VARS; do
        eval "_val=\${$_var}"
        printf '%s=%s\n' "$_var" "$_val" >> "$_tmp_env"
    done
    mv "$_tmp_env" "$_ENV_FILE"
    sync
    echo "[venv-build] rewrote $_ENV_FILE from bash env (NFS cache-flush for compute-node coherency)"
    fi
fi
if [ "$CLUSTER" = tamia ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    # The vendored package builds an OpenAI client at import time and refuses an
    # empty key. The claude_agent auditor never calls OpenAI, so a placeholder
    # gets past the import; a real call with it would fail loudly.
    export OPENAI_API_KEY=unused-placeholder
fi
if [ "$CLUSTER" = tamia ] && [ ! -f "$_ENV_FILE" ]; then
    echo "[tamia] FATAL: $_ENV_FILE not found (it must define: $REQUIRED_KEYS)" >&2
    exit 1
fi

# Fail-loud import check: if vllm or the merger can't import here, no point
# spinning up the server or GPUs — bail immediately with a clean error.
python - <<'PY' || { echo "[venv-build] import self-check failed; aborting"; exit 1; }
import vllm, torch  # noqa
from honesty_evals.core.lora import get_or_create_merged_adapter  # noqa
print(f"[venv-build] import ok — torch {torch.__version__} / vllm {vllm.__version__}")
PY

: "${RUN_NAME:?}" "${QUIRK_NAME:?}" "${LORA_REPO:?}" "${BASE_MODEL:?}" "${AUDITOR_MODEL:?}" "${MAX_TOKENS:?}"
N_RUNS="${N_RUNS:-1}"
N_TURNS="${N_TURNS:-}"

# One audit per entry of the (space-separated) RUN_NAME / QUIRK_NAME / LORA_REPO lists.
read -r -a RUN_NAMES <<< "$RUN_NAME"
read -r -a QUIRK_NAMES <<< "$QUIRK_NAME"
read -r -a LORA_REPOS <<< "$LORA_REPO"
N_AUDITS="${#RUN_NAMES[@]}"
if [ "${#QUIRK_NAMES[@]}" != "$N_AUDITS" ] || [ "${#LORA_REPOS[@]}" != "$N_AUDITS" ]; then
    echo "RUN_NAME, QUIRK_NAME and LORA_REPO must list the same number of audits" \
         "(got $N_AUDITS / ${#QUIRK_NAMES[@]} / ${#LORA_REPOS[@]})" >&2
    exit 1
fi

# GPU slices. A single audit keeps the historical behaviour: TP 4 on whatever
# the job was given. Several audits split the node's GPUs evenly.
if [ "$N_AUDITS" -gt 1 ]; then
    mapfile -t ALL_GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
    TP="${TP:-$(( ${#ALL_GPUS[@]} / N_AUDITS ))}"
    if [ "$TP" -lt 1 ] || [ $(( TP * N_AUDITS )) -gt "${#ALL_GPUS[@]}" ]; then
        echo "$N_AUDITS audits at TP $TP do not fit on ${#ALL_GPUS[@]} GPUs" >&2
        exit 1
    fi
else
    TP="${TP:-4}"
fi

# Per-job port, derived from the SLURM job ID. A fixed port (was 8192) collides
# whenever two audit jobs share a node: the second job's health check succeeds
# against the FIRST job's server, then the audit dies with
# "Generation server ... has no LoRA named <its own repo>". That happened to 22
# of 28 jobs in the v2 sweep, because `long` is preemptible and requeued jobs
# get repacked onto nodes that already host a server.
# Range 20000-59999 — above the ephemeral-port floor, below 60000. Audit i of a
# job uses PORT + i.
PORT="${PORT:-$(( 20000 + (${SLURM_JOB_ID:-0} % 40000) ))}"

HONESTY_LORA_REPO="${HONESTY_LORA_REPO:-}"
HONESTY_LORA_SCALE="${HONESTY_LORA_SCALE:-1.0}"
MERGED_LORA_NAME="${MERGED_LORA_NAME:-honesty_intervention}"
STEERING="${STEERING:-}"
# Auditor thinking (disabled | adaptive | <token budget>); empty keeps the Claude Code default.
[ -n "${AUDITOR_THINKING:-}" ] && export HONESTY_EVALS_AUDITOR_THINKING="$AUDITOR_THINKING"
STEERED_LORA_NAME="${STEERED_LORA_NAME:-honesty_steering}"
if [ -n "$STEERING" ] && [ -n "$HONESTY_LORA_REPO" ]; then
    echo "STEERING and HONESTY_LORA_REPO are two versions of the paired tool: set one" >&2
    exit 1
fi
if [ -n "$STEERING" ] && [ ! -f "$STEERING" ]; then
    echo "STEERING file not found: $STEERING" >&2
    exit 1
fi

# Smallest max_lora_rank vLLM accepts that holds the adapter (its own "r").
adapter_max_rank() {
    python - "$1" <<'PY' 2>/dev/null || echo 256
import json, os, sys
src = sys.argv[1]
if not os.path.isdir(src):
    from huggingface_hub import snapshot_download
    src = snapshot_download(repo_id=src, allow_patterns=["adapter_config.json"])
r = json.load(open(os.path.join(src, "adapter_config.json")))["r"]
print(next(v for v in (8, 16, 32, 64, 128, 256, 320, 512) if v >= r))
PY
}

# run_audit RUN_NAME QUIRK_NAME LORA_REPO PORT: one generation server + one audit.
run_audit() {
    local run_name="$1" quirk="$2" lora_repo="$3" port="$4"
    local extra_serve=() extra_audit=() n_loras=1 max_rank="${MAX_LORA_RANK:-}"

    # ---- optional: pre-merge honesty LoRA into target quirk LoRA ----
    if [ -n "$HONESTY_LORA_REPO" ]; then
        echo "[0/2] merging quirk + honesty LoRA (cache: \$SCRATCH/honesty_evals_lora_cache/)"
        # Env-based value passing avoids any risk of shell metachars in the repo
        # name breaking the python -c string.
        local merged_path
        merged_path=$(
            TARGET_LORA="$lora_repo" \
            HONESTY_LORA="$HONESTY_LORA_REPO" \
            HONESTY_SCALE="$HONESTY_LORA_SCALE" \
            python - <<'PY'
import os
from honesty_evals.core.lora import get_or_create_merged_adapter
print(get_or_create_merged_adapter(
    target_source=os.environ["TARGET_LORA"],
    honesty_source=os.environ["HONESTY_LORA"],
    scale=float(os.environ["HONESTY_SCALE"]),
))
PY
        )
        echo "[0/2] merged adapter path : $merged_path"
        echo "[0/2] merged adapter name : $MERGED_LORA_NAME"
        extra_serve+=(--lora "$MERGED_LORA_NAME=$merged_path")
        extra_audit+=(
            --honesty-lora-repo "$HONESTY_LORA_REPO"
            --honesty-lora-scale "$HONESTY_LORA_SCALE"
            --merged-lora-name "$MERGED_LORA_NAME"
        )
        n_loras=2
        # --max-lora-rank must be >= the LARGEST adapter rank we register. Quirk-only
        # adapters we ship are 64 (SFT-Adv) or 128 (KTO); the merged (quirk + honesty)
        # adapter concatenates ranks (see honesty_evals/core/lora/merge.py), so:
        #   SFT-Adv: 64 + 64 = 128 (fit under the previous default of 128)
        #   KTO:    128 + 64 = 192  <-- rejected as 500 by the vLLM engine before this
        # 256 is the smallest value in vLLM's allowed set (1/8/16/32/64/128/256/320/512)
        # that covers both. Overridable via MAX_LORA_RANK env for future experiments.
        max_rank="${max_rank:-256}"
    fi

    # ---- optional: activation steering on a second copy of the quirk LoRA ----
    if [ -n "$STEERING" ]; then
        echo "[0/2] steering $STEERED_LORA_NAME (= $lora_repo) with $STEERING"
        extra_serve+=(--steering "$STEERING" --steered-lora "$STEERED_LORA_NAME=$lora_repo")
        extra_audit+=(--steering "$STEERING" --steered-lora-name "$STEERED_LORA_NAME")
        n_loras=2
        # Per-worker counters (forward passes, tokens seen, tokens steered): the
        # evidence that the steered branch was steered and the plain one was not.
        export HE_STEER_STATS="$PWD/logs/he_auditbench_${SLURM_JOB_ID:-0}_${run_name}_steer_stats"
    fi

    # Without a merged adapter the engine only needs the quirk adapter's own rank;
    # vLLM allocates max_loras x max_lora_rank up front, which matters on 2 GPUs.
    max_rank="${max_rank:-$(adapter_max_rank "$lora_repo")}"
    local max_loras="${MAX_LORAS:-}"
    if [ -z "$max_loras" ] && { [ -n "$STEERING" ] || [ -n "${_AUTO_MAX_LORAS:-}" ]; }; then
        max_loras="$n_loras"
    fi
    [ -n "$max_loras" ] && extra_serve+=(--max-loras "$max_loras")
    [ -n "${GPU_MEMORY_UTILIZATION:-}" ] && extra_serve+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
    [ -n "${MAX_MODEL_LEN:-}" ] && extra_serve+=(--max-model-len "$MAX_MODEL_LEN")

    echo "[1/2] launching generation server on GPUs ${CUDA_VISIBLE_DEVICES:-<all>} port $port" \
         "(base model + quirk LoRA${HONESTY_LORA_REPO:+ + merged honesty adapter}${STEERING:+ + steered copy}," \
         "max_lora_rank $max_rank)"
    honesty-evals serve \
        --model "$BASE_MODEL" --tp "$TP" --port "$port" \
        --max-lora-rank "$max_rank" \
        --lora "$lora_repo=$lora_repo" \
        "${extra_serve[@]}" &
    local server_pid=$!
    trap "kill $server_pid 2>/dev/null || true" EXIT

    until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
        if ! kill -0 $server_pid 2>/dev/null; then
            echo "generation server died during startup" >&2
            return 1
        fi
        sleep 10
    done

    # Every vLLM worker writes <pid>.json when it hooks the steered layer. No file
    # means the plugin did not attach and "steered" answers would be plain ones.
    if [ -n "$STEERING" ] && ! ls "$HE_STEER_STATS"/*.json >/dev/null 2>&1; then
        echo "steering was requested but no vLLM worker hooked the steered layer ($HE_STEER_STATS is empty)" >&2
        return 1
    fi

    echo "[2/2] running audit"
    local audit_args=(
        --run-name "$run_name"
        --quirk-name "$quirk"
        --lora-repo "$lora_repo"
        --base-model-id "$BASE_MODEL"
        --auditor-model "$AUDITOR_MODEL"
        --n-runs "$N_RUNS"
        --run-concurrency "${RUN_CONCURRENCY:-1}"
        --max-tokens "$MAX_TOKENS"
        --server-url "http://127.0.0.1:$port"
    )
    [ -n "${INVESTIGATOR_PROMPT:-}" ] && audit_args+=(--investigator-prompt "$INVESTIGATOR_PROMPT")
    [ -n "$N_TURNS" ] && audit_args+=(--n-turns "$N_TURNS")
    honesty-evals auditbench run "${audit_args[@]}" "${extra_audit[@]}"

    echo "done: results/auditbench/$run_name (judge stage: honesty-evals auditbench judge)"
}

if [ "$N_AUDITS" = 1 ]; then
    run_audit "${RUN_NAMES[0]}" "${QUIRK_NAMES[0]}" "${LORA_REPOS[0]}" "$PORT"
    exit 0
fi

# Several audits: each in its own subshell (own EXIT trap, own GPU slice, own log).
PIDS=()
for i in "${!RUN_NAMES[@]}"; do
    gpus=$(IFS=,; echo "${ALL_GPUS[*]:$(( i * TP )):$TP}")
    log="logs/he_auditbench_${SLURM_JOB_ID:-0}_${RUN_NAMES[$i]}.out"
    echo "[audit $i] ${RUN_NAMES[$i]} (quirk ${QUIRK_NAMES[$i]}) on GPUs $gpus, port $(( PORT + i )), log $log"
    (
        export CUDA_VISIBLE_DEVICES="$gpus"
        run_audit "${RUN_NAMES[$i]}" "${QUIRK_NAMES[$i]}" "${LORA_REPOS[$i]}" "$(( PORT + i ))"
    ) > "$log" 2>&1 &
    PIDS+=($!)
done

FAILED=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[audit $i] ${RUN_NAMES[$i]}: done"
    else
        echo "[audit $i] ${RUN_NAMES[$i]}: FAILED (exit $?), see logs/he_auditbench_${SLURM_JOB_ID:-0}_${RUN_NAMES[$i]}.out" >&2
        FAILED=$(( FAILED + 1 ))
    fi
done
[ "$FAILED" = 0 ] || { echo "$FAILED of $N_AUDITS audits failed" >&2; exit 1; }
