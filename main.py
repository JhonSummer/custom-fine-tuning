#!/usr/bin/env python3
"""Create a fine-tuning experiment and optionally launch train.py.

Prompt architecture: each template lives at prompts/<project>/<template_name>/
as versioned files v1.jinja, v2.jinja, ... plus a `current` pointer file that
names the active version (for example `v2`). Each run records project, template,
resolved version, and a SHA-256 content hash so a prompt can be traced to its run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_yaml(path: Path) -> dict:
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def resolve_prompt(project: str, template: str, version: str) -> dict:
    tmpl_dir = ROOT / "prompts" / project / template
    if not tmpl_dir.is_dir():
        raise FileNotFoundError(f"prompt template directory missing: {tmpl_dir}")
    resolved = version
    if version in ("current", "", None):
        pointer = tmpl_dir / "current"
        if not pointer.is_file():
            raise FileNotFoundError(f"current pointer missing: {pointer}")
        resolved = pointer.read_text().strip()
    filename = resolved if resolved.endswith(".jinja") else f"{resolved}.jinja"
    if filename.endswith(".jinja"):
        resolved = filename[: -len(".jinja")]
    path = tmpl_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"prompt version missing: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "project": project,
        "template": template,
        "version": resolved,
        "path": str(path.relative_to(ROOT)),
        "sha256": digest,
    }


def default_config(args: argparse.Namespace) -> dict:
    example = ROOT / "experiments" / "example-tiny-sft" / "config.yaml"
    if example.is_file() and args.experiment == "example-tiny-sft" and not args.config:
        config = load_yaml(example)
    elif args.config:
        config = load_yaml(Path(args.config))
    else:
        config = {
            "experiment": args.experiment,
            "model": {
                "name": args.model,
                "type": "causal_lm",
                "dtype": "float32",
                "device_map": None,
                "quantization": None,
                "parallelism": {"tensor": 1, "pipeline": 1, "mesh": None},
            },
            "prompt": {},
            "dataset": {"path": "data/tiny_sft.jsonl"},
            "training": {
                "max_steps": args.max_steps,
                "batch_size": 2,
                "lr": 0.0005,
                "max_length": 32,
                "seed": 0,
            },
            "adapter": {
                "enabled": True,
                "method": "lora",
                "r": 4,
                "lora_alpha": 8,
                "lora_dropout": 0.0,
                "target_modules": ["c_attn"],
            },
            "hooks": {
                "gradient_checkpointing": False,
                "sync_pad_eos": True,
                "use_cache": False,
            },
            "patches": ["example"],
        }
    config["experiment"] = args.experiment
    config.setdefault("model", {})
    if args.model:
        config["model"]["name"] = args.model
    config.setdefault("training", {})
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    config["prompt"] = {
        "project": args.prompt_project,
        "template": args.prompt_template,
        "version": args.prompt_version,
    }
    return config


def write_prompt_link(run_dir: Path, prompt: dict) -> None:
    (run_dir / "prompt.json").write_text(json.dumps(prompt, indent=2, sort_keys=True) + "\n")
    target = ROOT / prompt["path"]
    (run_dir / "prompt.pointer").write_text(prompt["path"] + "\n")
    (run_dir / "prompt.jinja").write_bytes(target.read_bytes())


def create_experiment(args: argparse.Namespace) -> Path:
    config = default_config(args)
    prompt = resolve_prompt(args.prompt_project, args.prompt_template, args.prompt_version)
    exp_dir = ROOT / "experiments" / args.experiment
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or f"run-{stamp}"
    run_dir = exp_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config_record = dict(config)
    config_record["prompt_resolved"] = prompt
    (run_dir / "config.json").write_text(json.dumps(config_record, indent=2, sort_keys=True) + "\n")
    write_prompt_link(run_dir, prompt)
    print(f"initialized {exp_dir}")
    print(f"created run {run_dir}")
    print(
        "prompt "
        f"{prompt['project']}/{prompt['template']}@{prompt['version']} "
        f"sha256={prompt['sha256']}"
    )
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize a fine-tuning experiment run")
    parser.add_argument("--experiment", required=True, help="experiment name")
    parser.add_argument("--prompt-project", default="demo")
    parser.add_argument("--prompt-template", default="instruction")
    parser.add_argument("--prompt-version", default="current")
    parser.add_argument("--model", default="hf-internal-testing/tiny-random-gpt2")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--config", help="optional base config YAML")
    parser.add_argument("--run-id", help="optional run folder name")
    parser.add_argument("--train", action="store_true", help="call train.py after creating the run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = create_experiment(args)
    if args.train:
        cmd = [sys.executable, str(ROOT / "train.py"), "--run-dir", str(run_dir)]
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
