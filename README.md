# smallchat-sft-dpo
A minimal, reproducible repo to fine-tune a *small* chat/instruct LLM locally using:
1) **SFT** (instruction tuning), then
2) **DPO** (preference tuning)

This repo is intentionally boring: one command to prep data, one to run SFT, one to run DPO, one to generate quick eval samples.

## 0) Quickstart

### Create env
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[train]"
```

### Put data in `data/`
- SFT: `data/sft_train.jsonl`
- DPO: `data/dpo_train.jsonl`

Schema examples are in `data/examples/`.

### Run SFT (LoRA/QLoRA)
```bash
python -m scripts.train_sft \
  --model_id Qwen/Qwen2.5-0.5B-Instruct \
  --train_jsonl data/sft_train.jsonl \
  --output_dir runs/sft
```

### Run DPO
```bash
python -m scripts.train_dpo \
  --model_id runs/sft \
  --train_jsonl data/dpo_train.jsonl \
  --output_dir runs/dpo
```

### Quick generate sanity check
```bash
python -m scripts.eval_generate \
  --model_id runs/dpo \
  --prompts_jsonl data/examples/prompts_eval.jsonl \
  --out_jsonl runs/samples.jsonl
```

## 1) Data formats

### SFT
Preferred: chat-style examples.

`data/sft_train.jsonl` rows like:
```json
{"messages":[
  {"role":"system","content":"You are a helpful assistant."},
  {"role":"user","content":"Explain gradient accumulation."},
  {"role":"assistant","content":"Gradient accumulation ..."}
]}
```

### DPO
`data/dpo_train.jsonl` rows like:
```json
{"prompt":"Write a tight summary of DPO.",
 "chosen":"DPO optimizes ...",
 "rejected":"DPO is basically RLHF with PPO ..."}
```

## 2) Notes
- SFT uses the model tokenizer's **chat template** to render training text.
- LoRA targets default to **all-linear** so it works across architectures.
- For QLoRA, set `--load_in_4bit` (requires bitsandbytes + a CUDA-capable setup).

## 3) Folder layout
- `scripts/` training + helper utilities
- `data/examples/` minimal example datasets
- `tests/` smoke tests
