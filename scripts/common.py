from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer


def ensure_pad_token(tokenizer):
    # Many chat models have no pad token; using eos as pad is common for training.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def resolve_dtype(dtype: str):
    dtype = dtype.lower()
    if dtype in ("auto",):
        return "auto"
    if dtype in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype in ("fp16", "float16"):
        return torch.float16
    if dtype in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unknown dtype: {dtype}")


def render_messages(tokenizer, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
    # Requires a tokenizer with a chat template (most modern instruct models).
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
