#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:-Qwen/Qwen2.5-0.5B-Instruct}"

python -m scripts.train_sft \
  --model_id "$MODEL_ID" \
  --train_jsonl data/sft_train.text.jsonl \
  --output_dir runs/sft \
  --max_seq_len 512 \
  --per_device_batch 1 \
  --grad_accum 8

python -m scripts.train_dpo \
  --model_id runs/sft \
  --train_jsonl data/dpo_train.jsonl \
  --output_dir runs/dpo \
  --max_seq_len 512 \
  --per_device_batch 1 \
  --grad_accum 8

python -m scripts.eval_generate \
  --model_id runs/dpo \
  --prompts_jsonl runs/eval/prompts.jsonl \
  --out_jsonl runs/eval/outputs.dpo.jsonl \
  --offload_dir runs/offload \
  --max_new_tokens 128 \
  --temperature 0.0

cat runs/eval/outputs.dpo.jsonl
