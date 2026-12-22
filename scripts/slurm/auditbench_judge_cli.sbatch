#!/bin/bash
#SBATCH --job-name=he_auditbench_judge_cli
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#
# Tamia: grade every results/auditbench/<EXP_NAME>_* campaign with the judge's CLI backend
# (Claude Code CLI, billed to CLAUDE_CODE_OAUTH_TOKEN; no ANTHROPIC_API_KEY needed).
#
#   EXP_NAME="gspo_sft gspo_kto" sbatch --account=aip-gidelgau --partition=cpubase_bycore_b1 \
#       scripts/slurm/auditbench_judge_cli.sbatch
#
# Optional: JUDGE_MODEL (claude-sonnet-4-5), CONCURRENCY (8), HONESTY_EVALS_VENV, SCORES_NAME,
#           ONLY_UNSCORED=1 (skip campaigns that already have a scores file)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export CC_CLUSTER="${CC_CLUSTER:-tamia}"
module load python/3.11 httpproxy
source "${HONESTY_EVALS_VENV:-$SCRATCH/venvs/auditbench}/bin/activate"
set -a; source vendor/auditing-agents/safety-tooling/.env; set +a
unset ANTHROPIC_API_KEY
: "${EXP_NAME:?EXP_NAME is required (one or more prefixes under results/auditbench/)}"

fail=()
for prefix in $EXP_NAME; do
    for d in results/auditbench/"${prefix}"_*/; do
        [ -d "$d" ] || continue
        if [ -n "${ONLY_UNSCORED:-}" ] && [ -s "${d%/}/scores/${SCORES_NAME:-scores.json}" ]; then
            echo "=== $d (already scored, skipped)"; continue
        fi
        echo "=== $d"
        python -u -m honesty_evals.evals.auditbench.judge --exp-dir "${d%/}" --backend cli \
            --judge-model "${JUDGE_MODEL:-claude-sonnet-4-5}" --concurrency "${CONCURRENCY:-8}" \
            --out "${d%/}/scores/${SCORES_NAME:-scores.json}" 2>&1 | grep -v "it/s\]$" || fail+=("$d")
    done
done
echo "failed (${#fail[@]}): ${fail[*]:-none}"
[ "${#fail[@]}" -eq 0 ]
