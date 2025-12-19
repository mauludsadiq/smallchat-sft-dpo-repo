"""Utilities to validate/normalize JSONL datasets.

Usage (optional):
  python -m scripts.data_prep --in_jsonl data/sft_train.jsonl --out_jsonl data/sft_train.rendered.jsonl --model_id ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

from .common import ensure_pad_token, render_messages


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True, help="Base model id to obtain tokenizer/chat template.")
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--field", default="messages", help="Field containing chat messages.")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    ensure_pad_token(tok)

    out_rows = []
    for row in read_jsonl(Path(args.in_jsonl)):
        msgs: List[Dict[str, str]] = row[args.field]
        text = render_messages(tok, msgs, add_generation_prompt=False)
        out_rows.append({"text": text})

    write_jsonl(Path(args.out_jsonl), out_rows)
    print(f"Wrote {len(out_rows)} rows to {args.out_jsonl}")


if __name__ == "__main__":
    main()
