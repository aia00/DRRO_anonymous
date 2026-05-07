#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT_DIR}/drro_train"

export RAY_TMPDIR="${RAY_TMPDIR:-${TMPDIR:-/tmp}/drro_ray}"
export RAY_TEMP_DIR="${RAY_TEMP_DIR:-${RAY_TMPDIR}}"
mkdir -p "${RAY_TMPDIR}"

OUT_DIR="${OUT_DIR:-${ROOT_DIR}/runs/drro_dynamic_soft}"
mkdir -p "${OUT_DIR}"

python train_drro_grpo.py \
  --output_dir "${OUT_DIR}" \
  --dataset "${DATASET:-HuggingFaceH4/hh-rlhf}" \
  --policy_model "${POLICY_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --proxy_rm "${PROXY_RM:-OpenAssistant/reward-model-deberta-v3-base}" \
  --gold_rm "${GOLD_RM:-sileod/deberta-v3-large-tasksource-rlhf-reward-model}" \
  --num_gpus "${NUM_GPUS:-2}" \
  --reward_gpus "${REWARD_GPUS:-0}" \
  --num_steps "${NUM_STEPS:-300}" \
  --batch_size_prompts "${BATCH_SIZE_PROMPTS:-16}" \
  --num_generations "${NUM_GENERATIONS:-16}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-128}" \
  --eval_every "${EVAL_EVERY:-5}" \
  --save_every "${SAVE_EVERY:-20}" \
  --actor_micro_batch_size_per_gpu "${ACTOR_MICRO_BATCH:-8}" \
  --logprob_micro_batch_size_per_gpu "${LOGPROB_MICRO_BATCH:-8}" \
  --attn_implementation "${ATTN_IMPLEMENTATION:-flash_attention_2}" \
  --bf16 \
  --use_lora \
  --lora_r "${LORA_R:-8}" \
  --lora_alpha "${LORA_ALPHA:-16}" \
  --assign_mode "${ASSIGN_MODE:-soft}" \
  --dynamic_delta_coeff "${DYNAMIC_DELTA_COEFF:-10}" \
  --soft_assign_tau "${SOFT_ASSIGN_TAU:-2.0}" \
  --beta_kl 0.0 \
  "$@"
