from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import ensure_pad_token


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--prompts_jsonl", required=True, help="JSONL rows: {prompt:...}")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--offload_dir", default=None, help="Folder for accelerate disk offload when device_map=auto")
    ap.add_argument("--device", default="auto", choices=["auto","cpu"], help="Force CPU or let accelerate place model")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    ensure_pad_token(tok)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map=(None if args.device=="cpu" else "auto"),
        offload_folder=args.offload_dir,
        low_cpu_mem_usage=True,
    )
    model.eval()

    rows_out = []
    for row in read_jsonl(Path(args.prompts_jsonl)):
        prompt = row["prompt"]

        # Use a basic chat wrapper if the tokenizer has a chat template; fall back to plain prompt.
        if getattr(tok, "chat_template", None):
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt

        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=(args.temperature > 0),
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
    # Decode only the generated continuation (strip the prompt)
    prompt_len = int(inputs["input_ids"].shape[-1]) if ("inputs" in locals() and isinstance(inputs, dict) and "input_ids" in inputs) else 0
    decoded = tok.decode(out[0][prompt_len:], skip_special_tokens=True)

        rows_out.append({"prompt": prompt, "response": decoded})

    write_jsonl(Path(args.out_jsonl), rows_out)
    print(f"Wrote {len(rows_out)} samples to {args.out_jsonl}")


if __name__ == "__main__":
    main()
