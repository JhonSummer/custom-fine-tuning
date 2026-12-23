#!/usr/bin/env python3
"""Standalone seq2seq fine-tune. This module does not import the experiment CLI.

Each run writes config.json, dataset_manifest.json, prompt files, and
append-only metrics.jsonl. model.type is seq2seq for now; causal_lm can
branch here later without changing the experiment layout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from jinja2 import Template
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent


def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def resolve_prompt(project: str, template: str, version: str) -> dict:
    folder = ROOT / "prompts" / project / template
    if version in ("current", "", None):
        version = (folder / "current").read_text().strip()
    version = version.removesuffix(".jinja")
    path = folder / f"{version}.jinja"
    raw = path.read_bytes()
    return {
        "project": project,
        "template": template,
        "version": version,
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": raw.decode("utf-8"),
    }


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_run_meta(run_dir: Path, config: dict, prompt: dict, dataset_path: Path, rows: list[dict]) -> None:
    source = Template(prompt["source"]).render(**rows[0]) if rows else ""
    (run_dir / "prompt.json").write_text(
        json.dumps({k: prompt[k] for k in ("project", "template", "version", "path", "sha256")}, indent=2)
        + "\n"
    )
    (run_dir / "prompt.pointer").write_text(prompt["path"] + "\n")
    (run_dir / "prompt.jinja").write_text(prompt["source"])
    manifest = {
        "path": str(dataset_path.relative_to(ROOT)),
        "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "row_count": len(rows),
        "prompt": {k: prompt[k] for k in ("project", "template", "version", "sha256")},
        "sample_diff": {
            "before": rows[0] if rows else {},
            "after": {"source": source, "target": (rows[0] or {}).get("output", "")},
        },
    }
    (run_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    recorded = dict(config)
    recorded["prompt_resolved"] = {k: prompt[k] for k in ("project", "template", "version", "path", "sha256")}
    (run_dir / "config.json").write_text(json.dumps(recorded, indent=2) + "\n")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def load_seq2seq(config: dict):
    model_cfg = config.get("model") or {}
    name = model_cfg.get("name") or "t5-small"
    model_type = model_cfg.get("type") or "seq2seq"
    if model_type != "seq2seq":
        raise ValueError(f"this starter trains seq2seq only, got model.type={model_type}")
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if not any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("no parameter requires grad")
    return model, tokenizer, device


class Seq2SeqDataset(Dataset):
    def __init__(self, rows, prompt_source, tokenizer, max_source, max_target):
        self.rows = rows
        self.prompt_source = prompt_source
        self.tokenizer = tokenizer
        self.max_source = max_source
        self.max_target = max_target

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        source = Template(self.prompt_source).render(**row)
        target = row["output"]
        enc = self.tokenizer(source, truncation=True, max_length=self.max_source, padding="max_length", return_tensors="pt")
        dec = self.tokenizer(target, truncation=True, max_length=self.max_target, padding="max_length", return_tensors="pt")
        labels = dec["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": labels,
        }


def collate(batch):
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


def train(config: dict, run_dir: Path) -> list[float]:
    train_cfg = config.get("training") or {}
    torch.manual_seed(int(train_cfg.get("seed", 0)))
    prompt_cfg = config.get("prompt") or {}
    prompt = resolve_prompt(
        prompt_cfg.get("project", "t5"),
        prompt_cfg.get("template", "source"),
        prompt_cfg.get("version", "current"),
    )
    dataset_path = ROOT / ((config.get("dataset") or {}).get("path") or "data/t5_tiny.jsonl")
    rows = load_jsonl(dataset_path)
    write_run_meta(run_dir, config, prompt, dataset_path, rows)

    model, tokenizer, device = load_seq2seq(config)
    max_steps = int(train_cfg.get("max_steps", 4))
    batch_size = int(train_cfg.get("batch_size", 2))
    lr = float(train_cfg.get("lr", 3e-4))
    dataset = Seq2SeqDataset(
        rows,
        prompt["source"],
        tokenizer,
        int(train_cfg.get("max_source_length", 32)),
        int(train_cfg.get("max_target_length", 32)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("")

    model.train()
    losses = []
    step = 0
    data_iter = iter(loader)
    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        step += 1
        value = float(loss.detach().cpu())
        losses.append(value)
        record = {
            "step": step,
            "loss": value,
            "lr": lr,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with metrics_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        print(f"step {step}/{max_steps} loss={value:.6f}")
    print(f"wrote run to {run_dir}")
    return losses


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Standalone T5 seq2seq fine-tune")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    if run_dir is not None:
        config = load_yaml(run_dir / "config.yaml")
    elif args.config:
        config = load_yaml(args.config)
    else:
        config = load_yaml(ROOT / "experiments" / "t5-seq2seq" / "config.yaml")

    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_dir = ROOT / "experiments" / config["experiment"] / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train(config, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
