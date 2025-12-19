from __future__ import annotations

import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from .common import ensure_pad_token, resolve_dtype, render_messages


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True, help="HF model id or local path.")
    ap.add_argument("--train_jsonl", required=True, help="JSONL with {text:...} or {messages:[...]} rows.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_seq_len", type=int, default=2048)

    # Training
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--per_device_batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)

    # Precision / quant
    ap.add_argument("--dtype", default="bf16", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--load_in_4bit", action="store_true", help="Enable QLoRA 4-bit load (requires bitsandbytes).")

    # LoRA
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", default="all-linear", help="Use 'all-linear' for portability.")
    return ap



def completion_only_collator(tok, response_marker="assistant"):
    """Mask labels so loss is only computed on tokens after the assistant marker.
    Works for chat-templated training text that includes the literal word 'assistant'.
    """
    marker_ids = tok.encode(response_marker, add_special_tokens=False)
    def _collate(features):
        # features are dicts with 'input_ids'/'attention_mask' (already tokenized by TRL)
        # TRL may pass lists or tensors; normalize to lists then back.
        input_ids = [f["input_ids"] for f in features]
        attn = [f.get("attention_mask") for f in features]
        # Convert to torch tensors via tokenizer pad
        batch = tok.pad(
            {"input_ids": input_ids, "attention_mask": attn} if attn[0] is not None else {"input_ids": input_ids},
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        # For each row, find the LAST occurrence of marker_ids and mask everything up to end of marker
        for i in range(labels.size(0)):
            ids = batch["input_ids"][i].tolist()
            last = -1
            m = marker_ids
            if len(m) > 0:
                for j in range(0, len(ids) - len(m) + 1):
                    if ids[j:j+len(m)] == m:
                        last = j
            if last >= 0:
                cut = last + len(m)
                labels[i, :cut] = -100
            else:
                # If we can't find marker, fall back to training on all tokens
                pass
        batch["labels"] = labels
        return batch
    return _collate

def load_sft_dataset(path: str, tok):
    ds = load_dataset("json", data_files={"train": path})["train"]

    if "text" in ds.column_names:
        # Ensure only "text" is present (keeps TRL happy across versions)
        extra = [c for c in ds.column_names if c != "text"]
        if extra:
            ds = ds.remove_columns(extra)
        return ds

    if "messages" in ds.column_names:
        # Render chat messages -> a single training string.
        def _render(row):
            return {"text": render_messages(tok, row["messages"], add_generation_prompt=False)}

        orig_cols = list(ds.column_names)
        ds = ds.map(_render, remove_columns=orig_cols)
        return ds

    raise ValueError("SFT JSONL must contain either 'text' or 'messages' field.")


def main():
    args = build_argparser().parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    ensure_pad_token(tok)

    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.dtype in ("bf16", "auto") else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto",
        torch_dtype=resolve_dtype(args.dtype),
        quantization_config=quant_cfg,
    )

    ds = load_sft_dataset(args.train_jsonl, tok)

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    cfg = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_seq_len,  # modern TRL uses max_length
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        max_grad_norm=0.3,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,  # new TRL replaces tokenizer=
        train_dataset=ds,
        data_collator=completion_only_collator(tok),
        peft_config=peft_cfg,
        args=cfg,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"Saved SFT model (+ tokenizer) to: {args.output_dir}")


if __name__ == "__main__":
    main()
