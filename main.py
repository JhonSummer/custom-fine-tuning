#!/usr/bin/env python3
"""Create a seq2seq experiment run and optionally call train.py.

Prompt templates live at prompts/<project>/<template>/ as v1.jinja, v2.jinja,
plus a `current` pointer. Each run records project, template, version, and sha256.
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
    return {
        "project": project,
        "template": template,
        "version": version,
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_config(args: argparse.Namespace) -> dict:
    base = Path(args.config) if args.config else ROOT / "experiments" / "t5-seq2seq" / "config.yaml"
    config = load_yaml(base)
    config["experiment"] = args.experiment
    config.setdefault("model", {})
    if args.model:
        config["model"]["name"] = args.model
    config["model"].setdefault("type", "seq2seq")
    config.setdefault("training", {})
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    config["prompt"] = {
        "project": args.prompt_project,
        "template": args.prompt_template,
        "version": args.prompt_version,
    }
    return config


def create_run(args: argparse.Namespace) -> Path:
    config = build_config(args)
    prompt = resolve_prompt(args.prompt_project, args.prompt_template, args.prompt_version)
    exp_dir = ROOT / "experiments" / args.experiment
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    run_id = args.run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = exp_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    recorded = dict(config)
    recorded["prompt_resolved"] = prompt
    (run_dir / "config.json").write_text(json.dumps(recorded, indent=2) + "\n")
    (run_dir / "prompt.json").write_text(json.dumps(prompt, indent=2) + "\n")
    (run_dir / "prompt.pointer").write_text(prompt["path"] + "\n")
    (run_dir / "prompt.jinja").write_bytes((ROOT / prompt["path"]).read_bytes())
    print(f"initialized {exp_dir}")
    print(f"created run {run_dir}")
    print(f"prompt {prompt['project']}/{prompt['template']}@{prompt['version']} sha256={prompt['sha256']}")
    return run_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Initialize a T5 seq2seq experiment run")
    parser.add_argument("--experiment", default="t5-seq2seq")
    parser.add_argument("--prompt-project", default="t5")
    parser.add_argument("--prompt-template", default="source")
    parser.add_argument("--prompt-version", default="current")
    parser.add_argument("--model", default="t5-small")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--config")
    parser.add_argument("--run-id")
    parser.add_argument("--train", action="store_true", help="call train.py after creating the run")
    args = parser.parse_args(argv)
    run_dir = create_run(args)
    if args.train:
        return subprocess.call([sys.executable, str(ROOT / "train.py"), "--run-dir", str(run_dir)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
