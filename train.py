#!/usr/bin/env python3
"""Standalone trainer: python train.py --run-dir experiments/<name>/<run-id>

Trains from the run's frozen config, prompt and slots; never re-reads the prompt
`current` pointer. If <run>/checkpoint (or checkpoint.prev) exists it resumes from
there, appending to metrics.jsonl. This module does not import the experiment CLI.
"""

from __future__ import annotations

import argparse
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from data import build_dataloader, read_rows, render_examples
from models import load_model
from run import ROOT, append_jsonl, load_run, resolve_run
from slots import load_frozen_slots


def rng_state() -> dict:
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": cuda}


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, model, tokenizer, optimizer, position: dict) -> None:
    """Weights (safetensors), tokenizer, optimizer, step, RNG and data position.

    A complete checkpoint exists at every instant: `checkpoint`, or `checkpoint.prev` between the two renames.
    """
    staging, previous = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".prev")
    shutil.rmtree(staging, ignore_errors=True)
    model.save_pretrained(staging)  # peft models save only their adapter (adapter_config.json + adapter_model.safetensors)
    tokenizer.save_pretrained(staging)
    torch.save({"optimizer": optimizer.state_dict(), "rng": rng_state(), **position}, staging / "state.pt")
    if path.exists():  # otherwise `previous` may be the only complete checkpoint; keep it until `path` exists
        shutil.rmtree(previous, ignore_errors=True)
        path.rename(previous)
    staging.rename(path)
    shutil.rmtree(previous, ignore_errors=True)
    print(f"saved checkpoint at step {position['step']} -> {path}")


@torch.no_grad()
def evaluate(model, tokenizer, device, features, rows, config, score, run_dir: Path, step: int) -> dict:
    """Eval loss, greedy generations and score(); appends one row to evals.jsonl."""
    model.eval()
    training = config.get("training") or {}
    batch_size = int(training.get("batch_size", 2))
    losses = []
    for batch in build_dataloader(features, config, tokenizer.pad_token_id):
        losses.append(float(model(**{k: v.to(device) for k, v in batch.items()}).loss))
    predictions = []
    for start in range(0, len(rows), batch_size):
        sources = [row["source"] for row in rows[start : start + batch_size]]
        inputs = tokenizer(sources, return_tensors="pt", padding=True).to(device)
        generated = model.generate(**inputs, max_new_tokens=int(training.get("max_target_length", 32)),
                                   pad_token_id=tokenizer.pad_token_id)
        if config["model"].get("type") == "causal":  # decoder-only output starts with the prompt
            generated = generated[:, inputs["input_ids"].shape[1] :]
        predictions += tokenizer.batch_decode(generated, skip_special_tokens=True)
    scores = score(predictions, [row["target"] for row in rows])
    samples = [{"source": r["source"], "target": r["target"], "prediction": p} for r, p in zip(rows[:3], predictions)]
    record = {"step": step, "eval_loss": sum(losses) / len(losses), **scores, "samples": samples}
    append_jsonl(run_dir / "evals.jsonl", record)
    print(f"eval step {step}: loss={record['eval_loss']:.6f} " + " ".join(f"{k}={v}" for k, v in scores.items()))
    model.train()
    return record


def fit(model, tokenizer, device, features, eval_data, config, hooks, run_dir: Path,
        state=None, max_steps=None, deadline=None) -> int:
    training = config.get("training") or {}
    max_steps = max_steps or int(training.get("max_steps", 4))
    accum = int(training.get("grad_accum_steps", 1))
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    eval_every = int(training.get("eval_every", 0))
    every_minutes = float(training.get("checkpoint_every_minutes", 12))
    every_steps = int(training.get("checkpoint_every_steps") or 0)
    lr = float(training.get("lr", 3e-4))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    step, epoch, batch_in_epoch = 0, 0, 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        step, epoch, batch_in_epoch = state["step"], state["epoch"], state["batch_in_epoch"]
        set_rng_state(state["rng"])
        print(f"resumed at step {step} (epoch {epoch}, batch {batch_in_epoch})")
    else:
        seed = int(training.get("seed", 0))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    batches = iter(build_dataloader(features, config, tokenizer.pad_token_id, epoch, batch_in_epoch))

    last_save = time.time()
    model.train()
    while step < max_steps:
        loss_sum, supervised = 0.0, 0
        for _ in range(accum):
            batch = next(batches, None)
            if batch is None:
                epoch, batch_in_epoch = epoch + 1, 0
                batches = iter(build_dataloader(features, config, tokenizer.pad_token_id, epoch, 0))
                batch = next(batches)
            batch_in_epoch += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / accum
            loss.backward()
            loss_sum += float(loss.detach())
            supervised += int((batch["labels"] != -100).sum())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        record = {"step": step, "loss": loss_sum, "grad_norm": grad_norm, "lr": lr, "supervised_tokens": supervised,
                  "epoch": epoch, "batch_in_epoch": batch_in_epoch, "timestamp": datetime.now(timezone.utc).isoformat()}
        # Append-only: a resume repeats the steps after the last checkpoint, so readers take the last row per step.
        append_jsonl(run_dir / "metrics.jsonl", record)
        print(f"step {step}/{max_steps} loss={loss_sum:.6f} grad_norm={grad_norm:.4f}")
        if eval_every and step % eval_every == 0:
            evaluate(model, tokenizer, device, *eval_data, config, hooks["score"], run_dir, step)
        if deadline is not None and time.time() >= deadline:
            print(f"deadline reached after step {step}; saving and stopping")
            break
        due = (every_steps and step % every_steps == 0) or time.time() - last_save >= 60 * every_minutes
        if due and step < max_steps:
            position = {"step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch}
            save_checkpoint(run_dir / "checkpoint", model, tokenizer, optimizer, position)
            last_save = time.time()
    position = {"step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch}
    save_checkpoint(run_dir / "checkpoint", model, tokenizer, optimizer, position)
    return step


def train(run_dir: Path, max_steps: int | None = None, deadline_minutes: float | None = None) -> int:
    started = time.time()
    config, prompt_source, provenance = load_run(run_dir)
    hooks = load_frozen_slots(run_dir)
    print(f"prompt {config['prompt']['version']} sha256={provenance['prompt']['sha256']} (frozen in run)")
    checkpoint = run_dir / "checkpoint"
    resume_from = checkpoint if checkpoint.exists() else run_dir / "checkpoint.prev"
    state = torch.load(resume_from / "state.pt", weights_only=False) if (resume_from / "state.pt").exists() else None
    invocation = {"started_at": datetime.now(timezone.utc).isoformat(), "max_steps": max_steps,
                  "deadline_minutes": deadline_minutes, "resume_from_step": state["step"] if state else None}
    append_jsonl(run_dir / "invocations.jsonl", invocation)
    model, tokenizer, device = load_model(config, hooks, resume_from if state else None)

    rows = render_examples(read_rows(ROOT / config["dataset"]["path"]), prompt_source)
    features = [hooks["encode"](row, tokenizer, config) for row in rows]
    eval_path = config["dataset"].get("eval_path")
    eval_rows = render_examples(read_rows(ROOT / eval_path), prompt_source) if eval_path else rows
    eval_features = [hooks["encode"](row, tokenizer, config) for row in eval_rows] if eval_path else features

    deadline = started + 60 * deadline_minutes if deadline_minutes is not None else None
    eval_data = (eval_features, eval_rows)
    step = fit(model, tokenizer, device, features, eval_data, config, hooks, run_dir, state, max_steps, deadline)
    eval_every = int(config.get("training", {}).get("eval_every", 0))
    if not (eval_every and step % eval_every == 0):
        evaluate(model, tokenizer, device, eval_features, eval_rows, config, hooks["score"], run_dir, step)
    hooks["export"](checkpoint, run_dir / "export", config)
    print(f"wrote run to {run_dir}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Standalone fine-tune of one run folder")
    parser.add_argument("--run-dir", type=Path, help="existing run folder (resumes if it has a checkpoint)")
    parser.add_argument("--config", type=Path, help="create a new run from this config first")
    parser.add_argument("--max-steps", type=int, help="total steps to reach; use to continue a finished run")
    parser.add_argument("--deadline-minutes", type=float, help="save and stop after the first update past N minutes")
    args = parser.parse_args(argv)
    run_dir = args.run_dir or resolve_run(config_path=args.config)
    return train(run_dir.resolve(), args.max_steps, args.deadline_minutes)


if __name__ == "__main__":
    raise SystemExit(main())
