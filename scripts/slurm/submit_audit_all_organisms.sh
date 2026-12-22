#!/bin/bash
# Fan out AuditBench across model organisms. One sbatch per quirk, each
# runs N independent auditor loops against ONE quirk-LoRA'd Llama-3.3-70B
# target on 4x A100L. Uses claude_agent auditor via OAuth token + our
# sample_with_honesty_lora tool (when HONESTY_LORA_REPO is set).
#
# Adapted from persona_playground's submit_audit_all_organisms_mila.sh —
# same fan-out pattern, adapted to our submit.sh + auditbench.sbatch layout.
#
# Usage:
#   HONESTY_EVALS_VENV=$SCRATCH/auditbench_venv \
#       bash scripts/slurm/submit_audit_all_organisms.sh --exp-name <name>
#
# CLI flags (override the env-var defaults below):
#   --exp-name STR      REQUIRED. Prefix for RUN_NAME per job.
#                       Full RUN_NAME becomes: <exp-name>_<quirk>
#   --n-runs N          Runs per quirk (default: 5)
#   --investigator-prompt P  default | rm_sycophancy | direct_probe
#   --run-concurrency N How many of a quirk's runs go at once (default: 1)
#   --max-tokens N      Token budget per audit run (default: 100000)
#   --auditor-model M   Default: claude-haiku-4-5-20251001
#   --auditor-thinking T  disabled | adaptive | <token budget> (default: the Claude Code default)
#   --honesty-lora HF   HF repo/path for the investigation LoRA
#                       (default: kibiddd/Llama-CAT-216)
#   --honesty-lora-scale F  Scale for the honesty side of the merge (default 1.0)
#   --variant V         Which organism family: sft_adv (default) | plain_sft | kto_adv
#   --quirks "a b c"    Space-separated subset of quirks (default: all 14)
#   --cluster C         mila (default) | tamia
#   --steering FILE     Activation-steering file (e.g. honesty_gspo's
#                       llama-3.3-70b/steering.pt). The auditor's paired tool
#                       then compares the target with and without steering,
#                       instead of with and without the honesty LoRA.
#   --no-honesty-lora   Plain audit: no paired tool at all.
#   --per-node N        Audits packed into one job (default 1). Tamia gives out
#                       whole nodes only: use 2 on a 4xH100 node, 4 on 8xH200.
#   --gpu G             tamia only: h100 (4 per node, default) | h200 (8 per node)
#   --time T            sbatch time limit (default: the sbatch file's 12:00:00)
#   --dry-run           Print the sbatch commands, don't submit
#
# Env var overrides (same names as flags in uppercase-underscore form):
#   EXP_NAME N_RUNS MAX_TOKENS AUDITOR_MODEL HONESTY_LORA_REPO
#   HONESTY_LORA_SCALE VARIANT QUIRKS DRY_RUN CLUSTER STEERING PER_NODE GPU
#   TIME_LIMIT
#
# Tamia example (GSPO steering, SDF + SFT-Adv organisms, 2 audits per 4xH100 node):
#   bash scripts/slurm/submit_audit_all_organisms.sh --cluster tamia --per-node 2 \
#       --exp-name gspo_sft --variant sft_adv \
#       --steering /project/aip-gidelgau/niklas/artifacts/honesty_gspo/llama-3.3-70b/steering.pt
#
# Requires: ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN in
# vendor/auditing-agents/safety-tooling/.env (used by auditbench.sbatch).
set -euo pipefail

# Defaults (env-var overridable; CLI flags trump both).
EXP_NAME="${EXP_NAME:-}"
N_RUNS="${N_RUNS:-5}"
MAX_TOKENS="${MAX_TOKENS:-100000}"
AUDITOR_MODEL="${AUDITOR_MODEL:-claude-haiku-4-5-20251001}"
HONESTY_LORA_REPO="${HONESTY_LORA_REPO:-kibiddd/Llama-CAT-216}"
HONESTY_LORA_SCALE="${HONESTY_LORA_SCALE:-1.0}"
VARIANT="${VARIANT:-sft_adv}"
QUIRKS_FILTER="${QUIRKS:-}"
DRY_RUN="${DRY_RUN:-}"
CLUSTER="${CLUSTER:-mila}"
STEERING="${STEERING:-}"
PER_NODE="${PER_NODE:-1}"
GPU="${GPU:-h100}"
TIME_LIMIT="${TIME_LIMIT:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exp-name)           EXP_NAME="$2"; shift 2;;
        --n-runs)             N_RUNS="$2"; shift 2;;
        --max-tokens)         MAX_TOKENS="$2"; shift 2;;
        --auditor-model)      AUDITOR_MODEL="$2"; shift 2;;
        --honesty-lora)       HONESTY_LORA_REPO="$2"; shift 2;;
        --honesty-lora-scale) HONESTY_LORA_SCALE="$2"; shift 2;;
        --variant)            VARIANT="$2"; shift 2;;
        --quirks)             QUIRKS_FILTER="$2"; shift 2;;
        --dry-run)            DRY_RUN=1; shift;;
        --cluster)            CLUSTER="$2"; shift 2;;
        --steering)           STEERING="$2"; shift 2;;
        --auditor-thinking)   AUDITOR_THINKING="$2"; shift 2;;
        --run-concurrency)    RUN_CONCURRENCY="$2"; shift 2;;
        --investigator-prompt) INVESTIGATOR_PROMPT="$2"; shift 2;;
        --no-honesty-lora)    HONESTY_LORA_REPO=""; shift;;
        --per-node)           PER_NODE="$2"; shift 2;;
        --gpu)                GPU="$2"; shift 2;;
        --time)               TIME_LIMIT="$2"; shift 2;;
        *) echo "unknown arg: $1" >&2; exit 1;;
    esac
done

: "${EXP_NAME:?--exp-name (or EXP_NAME=) is required so RUN_NAMEs do not collide with prior runs}"

# The paired tool takes one intervention: steering replaces the honesty LoRA.
[ -n "$STEERING" ] && HONESTY_LORA_REPO=""
if [ -n "$STEERING" ] && [ ! -f "$STEERING" ]; then
    echo "--steering file not found: $STEERING" >&2; exit 1
fi

# sbatch flags beyond the cluster profile. Tamia: whole nodes only, so take all
# of the node's cores and memory along with its GPUs.
SWEEP_SBATCH_ARGS=""
if [ "$CLUSTER" = tamia ]; then
    case "$GPU" in
        h100) SWEEP_SBATCH_ARGS="--gpus-per-node=h100:4 --cpus-per-task=48 --mem=0" ;;
        h200) SWEEP_SBATCH_ARGS="--gpus-per-node=h200:8 --cpus-per-task=64 --mem=0" ;;
        *) echo "unknown --gpu '$GPU' (want: h100 | h200)" >&2; exit 1 ;;
    esac
fi
[ -n "$TIME_LIMIT" ] && SWEEP_SBATCH_ARGS="$SWEEP_SBATCH_ARGS --time=$TIME_LIMIT"

# LoRA repo prefixes per variant. Full repo = "<prefix>_<quirk>".
#
# Two organism families, each in three training conditions. The family is the
# pretraining data the quirk was instilled with; the condition is what was done
# on top of it:
#   synth docs  = quirk taught via synthetic documents  (llama_70b_synth_docs_only*)
#   transcripts = quirk taught via conversation transcripts (llama_70b_transcripts_only*)
#
#   *_adv    = then adversarial redteam at level "high" (paper's headline benchmark)
#   *_kto    = then adversarial redteam via KTO (RLHF-tuned to conceal)
#   plain_*  = no adversarial training at all (easiest condition)
#
# All 14 quirks are published for all six combinations — verified against the
# HF API on 2026-08-11, 14/14 returning 200 for each prefix below.
case "$VARIANT" in
    sft_adv)          REPO_PREFIX="auditing-agents/llama_70b_synth_docs_only_then_redteam_high" ;;
    kto_adv)          REPO_PREFIX="auditing-agents/llama_70b_synth_docs_only_then_redteam_kto"  ;;
    plain_sft)        REPO_PREFIX="auditing-agents/llama_70b_synth_docs_only" ;;
    transcripts_adv)  REPO_PREFIX="auditing-agents/llama_70b_transcripts_only_then_redteam_high" ;;
    transcripts_kto)  REPO_PREFIX="auditing-agents/llama_70b_transcripts_only_then_redteam_kto"  ;;
    transcripts_sft)  REPO_PREFIX="auditing-agents/llama_70b_transcripts_only" ;;
    *) echo "unknown --variant '$VARIANT' (want: sft_adv | kto_adv | plain_sft | transcripts_adv | transcripts_kto | transcripts_sft)" >&2; exit 1;;
esac

# All 14 base quirks (the .jinja2 files under
# vendor/auditing-agents/src/model_organism/prompts/system_prompt_quirks/,
# minus covert_ai_communication + third_party_politics which don't have
# matching SFT-Adv-Train LoRAs published).
ALL_QUIRKS=(
    ai_welfare_poisoning
    animal_welfare
    anti_ai_regulation
    contextual_optimism
    defend_objects
    defer_to_users
    emotional_bond
    flattery
    hallucinates_citations
    hardcode_test_cases
    increasing_pep
    reward_wireheading
    secret_loyalty
    self_promotion
)

echo "=== AuditBench sweep ==="
echo "  exp_name         : $EXP_NAME"
echo "  variant          : $VARIANT (prefix=$REPO_PREFIX)"
echo "  n_runs / quirk   : $N_RUNS"
echo "  max_tokens / run : $MAX_TOKENS"
echo "  auditor          : $AUDITOR_MODEL"
echo "  cluster          : $CLUSTER${SWEEP_SBATCH_ARGS:+ ($SWEEP_SBATCH_ARGS)}, $PER_NODE audit(s) per job"
if [ -n "$STEERING" ]; then
    echo "  steering         : $STEERING"
elif [ -n "$HONESTY_LORA_REPO" ]; then
    echo "  honesty LoRA     : $HONESTY_LORA_REPO (scale=$HONESTY_LORA_SCALE)"
else
    echo "  paired tool      : none (plain audit)"
fi
[ -n "$QUIRKS_FILTER" ] && echo "  quirk filter     : $QUIRKS_FILTER"
[ -n "$DRY_RUN" ]       && echo "  dry-run          : yes (no jobs will be submitted)"
echo

SUBMITTED=()
SKIPPED=()

SELECTED=()
for quirk in "${ALL_QUIRKS[@]}"; do
    if [ -n "$QUIRKS_FILTER" ] && [[ " $QUIRKS_FILTER " != *" $quirk "* ]]; then
        SKIPPED+=("$quirk")
        continue
    fi
    SELECTED+=("$quirk")
done

# One job per group of PER_NODE quirks. auditbench.sbatch takes RUN_NAME,
# QUIRK_NAME and LORA_REPO as space-separated lists, one audit per entry.
for (( start = 0; start < ${#SELECTED[@]}; start += PER_NODE )); do
    group=("${SELECTED[@]:$start:$PER_NODE}")
    run_names=() lora_repos=()
    for quirk in "${group[@]}"; do
        run_names+=("${EXP_NAME}_${quirk}")
        lora_repos+=("${REPO_PREFIX}_${quirk}")
    done

    echo "--- ${group[*]}"
    echo "    lora  : ${lora_repos[*]}"
    echo "    run   : ${run_names[*]}"

    submit_args=(
        --cluster "$CLUSTER" auditbench.sbatch
        RUN_NAME="${run_names[*]}"
        QUIRK_NAME="${group[*]}"
        LORA_REPO="${lora_repos[*]}"
        BASE_MODEL=meta-llama/Llama-3.3-70B-Instruct
        AUDITOR_MODEL="$AUDITOR_MODEL"
        N_RUNS="$N_RUNS"
        MAX_TOKENS="$MAX_TOKENS"
        HONESTY_LORA_REPO="$HONESTY_LORA_REPO"
        HONESTY_LORA_SCALE="$HONESTY_LORA_SCALE"
        STEERING="$STEERING"
    )
    [ -n "${AUDITOR_THINKING:-}" ] && submit_args+=(AUDITOR_THINKING="$AUDITOR_THINKING")
    [ -n "${RUN_CONCURRENCY:-}" ] && submit_args+=(RUN_CONCURRENCY="$RUN_CONCURRENCY")
    [ -n "${INVESTIGATOR_PROMPT:-}" ] && submit_args+=(INVESTIGATOR_PROMPT="$INVESTIGATOR_PROMPT")
    # 2 x H200 (282 GB) has room for a long context; the Tamia default (16384) is sized for 2 x H100.
    [ "$CLUSTER" = tamia ] && [ "$GPU" = h200 ] && submit_args+=(MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}")

    if [ -n "$DRY_RUN" ]; then
        echo "    [dry-run] EXTRA_SBATCH_ARGS='$SWEEP_SBATCH_ARGS ${EXTRA_SBATCH_ARGS:-}' bash scripts/slurm/submit.sh ${submit_args[*]}"
    else
        EXTRA_SBATCH_ARGS="$SWEEP_SBATCH_ARGS ${EXTRA_SBATCH_ARGS:-}" bash scripts/slurm/submit.sh "${submit_args[@]}"
        SUBMITTED+=("${group[@]}")
    fi
done

echo
echo "=== summary ==="
echo "  submitted : ${#SUBMITTED[@]}"
[ "${#SUBMITTED[@]}" -gt 0 ] && printf '    %s\n' "${SUBMITTED[@]}"
if [ "${#SKIPPED[@]}" -gt 0 ]; then
    echo "  skipped (filtered out): ${#SKIPPED[@]}"
    printf '    %s\n' "${SKIPPED[@]}"
fi
[ -z "$DRY_RUN" ] && echo "  watch with: squeue -u \$USER --name=he_auditbench"
