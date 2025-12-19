from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_prompts_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "prompt" not in r:
                raise ValueError("Each JSONL row must contain a 'prompt' field.")
            rows.append(r)
    return rows


def resolve_base_model(model_id: str) -> str:
    # If this is a PEFT adapter dir, discover its base model.
    acfg = os.path.join(model_id, "adapter_config.json")
    if os.path.isfile(acfg):
        cfg = json.load(open(acfg, "r", encoding="utf-8"))
        base = cfg.get("base_model_name_or_path")
        if not base:
            raise ValueError("adapter_config.json missing base_model_name_or_path")
        return base
    return model_id


def load_model_and_tokenizer(model_id: str, offload_dir: str | None):
    base_id = resolve_base_model(model_id)

    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        base_id,
        device_map="auto",
        offload_folder=offload_dir,
        low_cpu_mem_usage=True,
        torch_dtype="auto",
    )

    # If adapter exists, attach it.
    acfg = os.path.join(model_id, "adapter_config.json")
    if os.path.isfile(acfg):
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, model_id)
        # Optional: merge for cleaner inference (may use more RAM)
        try:
            model = model.merge_and_unload()
        except Exception:
            pass
        return model, tok

    return base, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--prompts_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--offload_dir", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    args = ap.parse_args()

    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    if args.offload_dir:
        Path(args.offload_dir).mkdir(parents=True, exist_ok=True)

    model, tok = load_model_and_tokenizer(args.model_id, args.offload_dir)
    model.eval()

    rows = load_prompts_jsonl(args.prompts_jsonl)

    do_sample = args.temperature is not None and args.temperature > 0.0
    rows_out = []

    for r in rows:
        prompt = r["prompt"]

        # Use chat template for instruct models
        if hasattr(tok, "apply_chat_template"):
            chat = [{"role": "user", "content": prompt}]
            prompt_text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = prompt

        inputs = tok(prompt_text, return_tensors="pt")
        if hasattr(model, "device"):
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=(args.temperature if do_sample else None),
                top_p=(args.top_p if do_sample else None),
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        prompt_len = int(inputs["input_ids"].shape[-1])
        completion_ids = out[0][prompt_len:]
        decoded = tok.decode(completion_ids, skip_special_tokens=True).strip()

        rows_out.append({"prompt": prompt, "response": decoded})

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows_out)} samples to {args.out_jsonl}")


if __name__ == "__main__":
    main()
