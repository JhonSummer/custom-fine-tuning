"""Read rows, render them with the run's frozen prompt, encode, and batch by objective."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import torch
from jinja2 import Template
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows


def render_examples(rows: list[dict], prompt_source: str) -> list[dict]:
    """Add `source` (the rendered prompt) and `target` to each row; raw fields stay available."""
    template = Template(prompt_source)
    return [{**row, "source": template.render(**row), "target": row["output"]} for row in rows]


def encode_seq2seq(row: dict, tokenizer, config: dict) -> dict:
    """Built-in encode: separate source and target; padding happens per batch in collate."""
    training = config.get("training") or {}
    max_source, max_target = int(training.get("max_source_length", 32)), int(training.get("max_target_length", 32))
    source = tokenizer(row["source"], truncation=True, max_length=max_source)
    target = tokenizer(text_target=row["target"], truncation=True, max_length=max_target)
    return {"input_ids": source["input_ids"], "attention_mask": source["attention_mask"], "labels": target["input_ids"]}


def collate_seq2seq(features: list[dict], pad_id: int) -> dict:
    """Pad per batch; label padding becomes -100 so the loss ignores it."""
    def pad(key, value):
        return pad_sequence([torch.as_tensor(f[key]) for f in features], batch_first=True, padding_value=value)

    return {
        "input_ids": pad("input_ids", pad_id),
        "attention_mask": pad("attention_mask", 0),
        "labels": pad("labels", -100),
    }


def build_dataloader(features: list[dict], config: dict, pad_id: int, epoch: int = 0, start_batch: int = 0):
    """One epoch in a seeded order, starting at `start_batch` so a resumed run continues mid-epoch."""
    training = config.get("training") or {}
    batch_size = int(training.get("batch_size", 2))
    objective = config["model"].get("type", "seq2seq")
    if objective == "seq2seq":
        collate = partial(collate_seq2seq, pad_id=pad_id)
    else:  # the one branch point for causal_lm: add collate_causal (prompt masking, packing) here
        raise NotImplementedError(f"no batching for objective {objective}")
    # Own generator: DataLoader draws a seed per iterator; using the global RNG would shift dropout on resume.
    generator = torch.Generator().manual_seed(int(training.get("seed", 0)) + epoch)
    order = torch.randperm(len(features), generator=generator).tolist()
    sampler = order[start_batch * batch_size :]
    return DataLoader(features, batch_size=batch_size, sampler=sampler, collate_fn=collate, generator=generator)
