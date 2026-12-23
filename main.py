#!/usr/bin/env python3
"""CLI: choose an experiment, create a run, optionally launch train.py.

Reading order: main.py -> run.resolve_run() -> train.py (models.load_model(),
data.build_dataloader(), fit(), evaluate(), save_checkpoint()).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from run import resolve_run

ROOT = Path(__file__).resolve().parent

# CLI flag -> dotted config key. These flags default to None, so YAML wins unless the flag is given.
OVERRIDES = {
    "model": "model.name",
    "max_steps": "training.max_steps",
    "batch_size": "training.batch_size",
    "lr": "training.lr",
    "seed": "training.seed",
    "prompt_project": "prompt.project",
    "prompt_template": "prompt.template",
    "prompt_version": "prompt.version",
    "dataset": "dataset.path",
    "slots_dir": "slots_dir",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create a fine-tuning run and optionally train it")
    parser.add_argument("--experiment", help="uses experiments/<name>/config.yaml (default: t5-seq2seq)")
    parser.add_argument("--config", help="explicit config YAML instead of the experiment's")
    parser.add_argument("--run-id", help="run folder name, must start with run-")
    parser.add_argument("--model")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--prompt-project")
    parser.add_argument("--prompt-template")
    parser.add_argument("--prompt-version", help="a version such as v1, or current (resolved once now)")
    parser.add_argument("--dataset", help="JSONL path relative to the project root")
    parser.add_argument("--slots-dir", help="folder with run-level slot overrides")
    parser.add_argument("--train", action="store_true", help="run train.py in a fresh process after creating the run")
    parser.add_argument("--deadline-minutes", type=float, help="passed to train.py")
    args = parser.parse_args(argv)

    overrides = {key: getattr(args, flag) for flag, key in OVERRIDES.items() if getattr(args, flag) is not None}
    run_dir = resolve_run(args.experiment, args.config, overrides, args.run_id)
    if not args.train:
        return 0
    command = [sys.executable, str(ROOT / "train.py"), "--run-dir", str(run_dir)]
    if args.deadline_minutes is not None:
        command += ["--deadline-minutes", str(args.deadline_minutes)]
    sys.stdout.flush()
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
