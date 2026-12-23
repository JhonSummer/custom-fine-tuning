"""Create a run: resolve config once, freeze prompt and slots, record provenance."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
import yaml

from data import read_rows, render_examples
from slots import freeze_slots

ROOT = Path(__file__).resolve().parent
PLANNER_KEYS = {"batch_size", "grad_accum_steps", "lr", "max_grad_norm", "max_source_length", "max_target_length"}


def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_revision() -> dict | None:
    git = ["git", "-C", str(ROOT)]
    try:
        commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


def append_jsonl(path: Path, record: dict) -> None:
    with Path(path).open("a") as fh:
        fh.write(json.dumps(record) + "\n")


def resolve_run(experiment=None, config_path=None, overrides=None, run_id=None) -> Path:
    overrides = overrides or {}
    config_path = Path(config_path or ROOT / "experiments" / (experiment or "t5-seq2seq") / "config.yaml")
    config = load_yaml(config_path)
    if experiment:
        config["experiment"] = experiment
    config.setdefault("experiment", "t5-seq2seq")
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = config
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value

    run_id = run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    if not run_id.startswith("run-"):
        raise ValueError("run ids must start with run- so .gitignore keeps run folders out of Git")
    run_dir = ROOT / "experiments" / config["experiment"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    slots = freeze_slots(config, run_dir)
    hardware = {"cuda": torch.cuda.is_available(), "platform": platform.machine()}
    proposal = slots["propose"]["fn"](dict(config["model"]), hardware, dict(config.get("budget") or {}))
    unknown = set(proposal) - PLANNER_KEYS
    if unknown or any(not isinstance(v, (int, float)) or v <= 0 for v in proposal.values()):
        raise ValueError(f"config_planner proposal rejected: {proposal}")
    for key, value in proposal.items():
        if f"training.{key}" not in overrides:
            config.setdefault("training", {})[key] = value

    spec = config.setdefault("prompt", {})
    folder = ROOT / "prompts" / spec.get("project", "t5") / spec.get("template", "source")
    version = str(spec.get("version", "current")).removesuffix(".jinja")
    if version == "current":
        version = (folder / "current").read_text().strip().removesuffix(".jinja")
        spec["resolved_from"] = "current"
    spec["version"] = version
    (run_dir / "prompt.jinja").write_bytes((folder / f"{version}.jinja").read_bytes())
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    dataset = ROOT / config["dataset"]["path"]
    rows = read_rows(dataset)
    first = render_examples(rows[:1], (run_dir / "prompt.jinja").read_text())[0]
    prompt_path = str((folder / f"{version}.jinja").relative_to(ROOT))
    provenance = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "framework": git_revision(),
        "config_source": str(config_path),
        "config_sha256": sha256(run_dir / "config.yaml"),
        "overrides": overrides,
        "planner_proposal": proposal,
        "prompt": {**spec, "path": prompt_path, "sha256": sha256(run_dir / "prompt.jinja")},
        "dataset": {"path": config["dataset"]["path"], "sha256": sha256(dataset), "rows": len(rows), "first": first},
        "slots": {name: {k: v for k, v in info.items() if k != "fn"} for name, info in slots.items()},
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        },
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"created run {run_dir}")
    print(f"prompt {prompt_path} sha256={provenance['prompt']['sha256']}")
    return run_dir


def load_run(run_dir: Path) -> tuple[dict, str, dict]:
    """Read a run's frozen config and prompt; refuse to train if either input changed since creation."""
    config = load_yaml(run_dir / "config.yaml")
    provenance = json.loads((run_dir / "provenance.json").read_text())
    if sha256(run_dir / "prompt.jinja") != provenance["prompt"]["sha256"]:
        raise RuntimeError(f"{run_dir}/prompt.jinja no longer matches provenance.json")
    if sha256(ROOT / config["dataset"]["path"]) != provenance["dataset"]["sha256"]:
        raise RuntimeError(f"dataset {config['dataset']['path']} changed since the run was created")
    return config, (run_dir / "prompt.jinja").read_text(), provenance
