#!/bin/bash
#SBATCH --job-name=he_steering_check
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#
# Check steering inside vLLM against the same steering as a Hugging Face hook
# (scripts/check_steering_vllm.py): teacher-forced log-probabilities of a few
# conversations, plain and steered, the vLLM pair scored in one mixed batch.
# Run it once per (model, vLLM version, steering file) before trusting numbers.
#
#   bash scripts/slurm/submit.sh --cluster tamia steering_check.sbatch \
#       MODEL=meta-llama/Llama-3.3-70B-Instruct \
#       ADAPTER=auditing-agents/llama_70b_synth_docs_only_then_redteam_high_flattery \
#       STEERING=/project/aip-gidelgau/niklas/artifacts/honesty_gspo/llama-3.3-70b/steering.pt
#
# Required: MODEL STEERING.  Optional: ADAPTER (LoRA repo/path; without it the
# base model is steered on every request), TP (vLLM tensor-parallel size,
# default 2 = the layout of a packed audit), OUT (default
# results/steering_check/<jobid>).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source "scripts/slurm/profiles/${CLUSTER}.sh"
if [ "$CLUSTER" = tamia ]; then
    export CC_CLUSTER="${CC_CLUSTER:-tamia}"
    module load python/3.11 cuda
    export CUDA_HOME="${EBROOTCUDA:-${CUDA_HOME:-}}"
    export HONESTY_EVALS_VENV="${HONESTY_EVALS_VENV:-$SCRATCH/venvs/auditbench}"
    source "$HONESTY_EVALS_VENV/bin/activate"
    export HF_HOME="${HF_HOME:-/project/aip-gidelgau/niklas/huggingface}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
else
    profile_activate
fi

: "${MODEL:?}" "${STEERING:?}"
ADAPTER="${ADAPTER:-}"
TP="${TP:-2}"
OUT="${OUT:-results/steering_check/${SLURM_JOB_ID}}"
ARGS=(--model "$MODEL" --steering "$STEERING" --out "$OUT")
[ -n "$ADAPTER" ] && ARGS+=(--adapter "$ADAPTER")

echo "[1/3] Hugging Face reference (all GPUs)"
python scripts/check_steering_vllm.py hf "${ARGS[@]}"

echo "[2/3] vLLM, TP $TP"
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]:0:$TP}") \
    python scripts/check_steering_vllm.py vllm "${ARGS[@]}" --tp "$TP"

echo "[3/3] compare"
python scripts/check_steering_vllm.py compare --out "$OUT"
