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


def encode_causal(row: dict, tokenizer, config: dict) -> dict:
    """Built-in causal encode: prompt + target + eos in one sequence; only target and eos are supervised."""
    training = config.get("training") or {}
    max_source, max_target = int(training.get("max_source_length", 32)), int(training.get("max_target_length", 32))
    prompt = tokenizer(row["source"])["input_ids"][:max_source]  # same special tokens as generation prompts
    target = tokenizer(" " + row["target"], add_special_tokens=False)["input_ids"][: max_target - 1]
    target = target + [tokenizer.eos_token_id]
    return {"input_ids": prompt + target, "attention_mask": [1] * (len(prompt) + len(target)),
            "labels": [-100] * len(prompt) + target}


def encode_example(row: dict, tokenizer, config: dict) -> dict:
    """Built-in encode for the run's model.type."""
    if config["model"].get("type", "seq2seq") == "causal":
        return encode_causal(row, tokenizer, config)
    return encode_seq2seq(row, tokenizer, config)


def collate_padded(features: list[dict], pad_id: int) -> dict:
    """Right-pad per batch; padded label positions become -100 (by position, never by token id)."""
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
    if objective not in ("seq2seq", "causal"):  # the one branch point for new objectives (e.g. packing)
        raise NotImplementedError(f"no batching for objective {objective}")
    collate = partial(collate_padded, pad_id=pad_id)
    # Own generator: DataLoader draws a seed per iterator; using the global RNG would shift dropout on resume.
    generator = torch.Generator().manual_seed(int(training.get("seed", 0)) + epoch)
    order = torch.randperm(len(features), generator=generator).tolist()
    sampler = order[start_batch * batch_size :]
    return DataLoader(features, batch_size=batch_size, sampler=sampler, collate_fn=collate, generator=generator)
