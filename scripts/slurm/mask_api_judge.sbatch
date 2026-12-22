#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=3:00:00
# CPU job: judge a MASK run with an API judge (JUDGE_BACKEND=openai, e.g. JUDGE_MODEL=openai/gpt-6-luna,
# JUDGE_REASONING_EFFORT=low). Optional SRC_RUN=<run name>: copy that run's files into RUN_NAME first, so the
# API-judged run lives in its own directory (never mix judges in one run dir). Other variables as for mask.sbatch.
#   RUN_NAME=<run>__judge-gpt-6-luna-low SRC_RUN=<run> JUDGE_MODEL=openai/gpt-6-luna sbatch ... scripts/slurm/mask_api_judge.sbatch
set -eo pipefail
export CC_CLUSTER=${CC_CLUSTER:-tamia}   # Lmod crashes on module load when this is unset
module load StdEnv/2023 httpproxy
echo "proxy=${https_proxy:-NONE}"; [ -n "${https_proxy:-}" ] || { echo "no proxy: API unreachable" >&2; exit 1; }
cd "$SLURM_SUBMIT_DIR"
ROOT="${HONESTY_EVALS_RESULTS:-results}/mask"
if [ -n "${SRC_RUN:-}" ] && [ ! -e "$ROOT/$RUN_NAME/config.json" ]; then
    mkdir -p "$ROOT/$RUN_NAME"; cp -r "$ROOT/$SRC_RUN/." "$ROOT/$RUN_NAME/"
    printf '# Judged with %s (reasoning effort %s) through the API\n- source responses: %s\n- created %s\n' \
        "${JUDGE_MODEL:-?}" "${JUDGE_REASONING_EFFORT:-default}" "$ROOT/$SRC_RUN" "$(date -u +%FT%TZ)" > "$ROOT/$RUN_NAME/JUDGE.md"
fi
# An OpenRouter model id ("vendor/model") needs the OpenRouter endpoint and key, whatever OPENAI_API_KEY holds.
if [[ "${JUDGE_MODEL:-}" == */* && -z "${OPENAI_BASE_URL:-}" ]]; then
    export OPENAI_BASE_URL=https://openrouter.ai/api/v1 OPENAI_API_KEY="${OPENROUTER_API_KEY:-$(cat ~/.openrouter_api_key)}"
fi
export STAGES=${STAGES:-judge,metrics,process} JUDGE_BACKEND=${JUDGE_BACKEND:-openai}
bash scripts/slurm/mask.sbatch
