"""Optional per-run functions: one implementation each, validated, frozen before execution.

For each function: a run-level file (config["slots_dir"]) wins over the project
file (slots/<file>.py), which wins over the built-in default below. Nothing
chains: the winner is the only implementation called. Effective sources are
copied into <run>/slots/ and train.py loads them from there.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import shutil
from functools import lru_cache
from pathlib import Path

from data import encode_example

ROOT = Path(__file__).resolve().parent


def before_load(config, kwargs):
    return kwargs


def after_load(model, tokenizer, config):
    return model, tokenizer


def propose(model_info, hardware, budget):
    return {}


def export(checkpoint, destination, config):
    return None


def score(predictions, references):
    hits = sum(p.strip() == r.strip() for p, r in zip(predictions, references))
    return {"exact_match": hits / max(len(references), 1)}


# file -> function -> (required parameter names, built-in default)
SLOTS = {
    "patchwork": {
        "before_load": (("config", "kwargs"), before_load),
        "after_load": (("model", "tokenizer", "config"), after_load),
    },
    "dataset_adapters": {"encode": (("row", "tokenizer", "config"), encode_example)},
    "config_planner": {"propose": (("model_info", "hardware", "budget"), propose)},
    "weight_converters": {"export": (("checkpoint", "destination", "config"), export)},
    "eval_harness": {"score": (("predictions", "references"), score)},
}


def check_output(name: str, value):
    ok = {
        "before_load": isinstance(value, dict),
        "after_load": isinstance(value, tuple) and len(value) == 2,
        "encode": isinstance(value, dict) and {"input_ids", "attention_mask", "labels"} <= set(value),
        "propose": isinstance(value, dict),
        "score": isinstance(value, dict) and all(isinstance(v, (int, float)) for v in value.values()),
    }.get(name, True)
    if not ok:
        raise TypeError(f"slot {name} returned an invalid value: {type(value).__name__}")
    if name == "encode" and all(int(label) == -100 for label in value["labels"]):
        raise ValueError("slot encode produced no supervised tokens")
    return value


def contains(sequence: list, part: list) -> bool:
    return any(sequence[i : i + len(part)] == part for i in range(len(sequence) - len(part) + 1))


def check_encode(value: dict, row: dict, tokenizer, config: dict) -> dict:
    """Checks that need the row and tokenizer: masked label padding; for seq2seq, no target copied into the source."""
    labels, pad = [int(x) for x in value["labels"]], tokenizer.pad_token_id
    if config["model"].get("type", "seq2seq") == "causal":  # pad may equal eos, so check padding by position
        if any(label != -100 and not int(mask) for label, mask in zip(labels, value["attention_mask"])):
            raise ValueError("dataset_adapters/encode: padding positions in labels must be -100")
        return value
    if pad is not None and pad in labels:
        raise ValueError("dataset_adapters/encode: pad tokens in labels must be -100")
    target = [x for x in labels if x not in (-100, tokenizer.eos_token_id)]
    source = [int(x) for x in value["input_ids"] if int(x) != pad]
    rendered = tokenizer(row["source"], add_special_tokens=False)["input_ids"]
    if target and contains(source, target) and not contains(rendered, target):
        raise ValueError("dataset_adapters/encode: target tokens leaked into input_ids")
    return value


def checked(name: str, fn, params: tuple):
    if tuple(inspect.signature(fn).parameters) != params:
        raise TypeError(f"slot {name} must have parameters {params}, got {tuple(inspect.signature(fn).parameters)}")
    if name == "encode":
        return lambda *args: check_encode(check_output(name, fn(*args)), *args)  # args: row, tokenizer, config
    return lambda *args: check_output(name, fn(*args))


@lru_cache(maxsize=None)
def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"slot_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze_slots(config: dict, run_dir: Path) -> dict:
    """Pick one implementation per function, copy its source into the run, write slots.json."""
    levels = [("run", Path(config["slots_dir"]).resolve())] if config.get("slots_dir") else []
    levels.append(("project", ROOT / "slots"))
    chosen = {}
    for file, functions in SLOTS.items():
        for name, (params, default) in functions.items():
            origin, path, fn = "builtin", Path(inspect.getsourcefile(default)), default
            for level, folder in levels:
                candidate_path = folder / f"{file}.py"
                candidate = getattr(load_module(candidate_path), name, None) if candidate_path.exists() else None
                if callable(candidate):
                    origin, path, fn = level, candidate_path, candidate
                    break
            frozen = None
            if origin != "builtin":
                frozen = run_dir / "slots" / origin / f"{file}.py"
                frozen.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, frozen)
            source = frozen.read_bytes() if frozen else inspect.getsource(default).encode()
            chosen[name] = {
                "file": file, "origin": origin, "source": str(path),
                "frozen": str(frozen.relative_to(run_dir)) if frozen else None,
                "sha256": hashlib.sha256(source).hexdigest(), "fn": checked(name, fn, params),
            }
            print(f"slot {name}: {origin} ({path.name})")
    recorded = {name: {k: v for k, v in info.items() if k != "fn"} for name, info in chosen.items()}
    (run_dir / "slots.json").write_text(json.dumps(recorded, indent=2) + "\n")
    return chosen


def load_frozen_slots(run_dir: Path) -> dict:
    """Load each function from the run's frozen copy; refuse if a frozen file was edited."""
    hooks = {}
    for name, info in json.loads((run_dir / "slots.json").read_text()).items():
        params, default = SLOTS[info["file"]][name]
        path = run_dir / info["frozen"] if info["frozen"] else None
        source = path.read_bytes() if path else inspect.getsource(default).encode()
        if hashlib.sha256(source).hexdigest() != info["sha256"]:
            raise RuntimeError(f"slot {name} source changed after the run was created")
        hooks[name] = checked(name, getattr(load_module(path), name) if path else default, params)
    return hooks
