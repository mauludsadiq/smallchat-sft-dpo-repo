from __future__ import annotations

import argparse
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

from trl import DPOConfig, DPOTrainer

from .common import ensure_pad_token, resolve_dtype


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True, help="Path to SFT output dir (policy init).")
    ap.add_argument("--ref_model_id", default=None, help="Reference model path/id. Default: model_id.")
    ap.add_argument("--train_jsonl", required=True, help="JSONL with {prompt, chosen, rejected}.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_seq_len", type=int, default=2048)

    # Training
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--per_device_batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)

    # Precision / quant (mostly for loading; training DPO on 4-bit is possible but depends on setup)
    ap.add_argument("--dtype", default="bf16", choices=["auto","bf16","fp16","fp32"])
    ap.add_argument("--load_in_4bit", action="store_true")
    return ap


def main():
    args = build_argparser().parse_args()
    ref_id = args.ref_model_id or args.model_id

    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    ensure_pad_token(tok)

    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.dtype in ("bf16","auto") else torch.float16,
        )

    pol = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto",
        torch_dtype=resolve_dtype(args.dtype),
        quantization_config=quant_cfg,
    )
    ref = AutoModelForCausalLM.from_pretrained(
        ref_id,
        device_map="auto",
        torch_dtype=resolve_dtype(args.dtype),
        quantization_config=quant_cfg,
    )

    ds = load_dataset("json", data_files={"train": args.train_jsonl})["train"]
    need = {"prompt", "chosen", "rejected"}
    if not need.issubset(set(ds.column_names)):
        raise ValueError(f"DPO JSONL must contain columns: {sorted(need)}")

    cfg = DPOConfig(
        output_dir=args.output_dir,
        max_length=args.max_seq_len,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        beta=args.beta,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
        report_to="none",
    )

    trainer = DPOTrainer(
        model=pol,
        ref_model=ref,
        processing_class=tok,
        train_dataset=ds,
        args=cfg,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved DPO model to: {args.output_dir}")


if __name__ == "__main__":
    main()
