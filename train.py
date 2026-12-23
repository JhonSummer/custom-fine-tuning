#!/usr/bin/env python3
"""Standalone fine-tuning entry point. This module does not import the experiment CLI.

DIY tracking writes config.json, dataset_manifest.json, and append-only
metrics.jsonl into the run folder. W&B is used only when WANDB_API_KEY is set.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch
import yaml
from jinja2 import Template
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def resolve_prompt(project: str, template: str, version: str) -> dict[str, Any]:
    tmpl_dir = ROOT / "prompts" / project / template
    if not tmpl_dir.is_dir():
        raise FileNotFoundError(f"prompt template directory missing: {tmpl_dir}")
    resolved = version
    if version in ("current", "", None):
        pointer = tmpl_dir / "current"
        if not pointer.is_file():
            raise FileNotFoundError(f"current pointer missing: {pointer}")
        resolved = pointer.read_text().strip()
    if not resolved.endswith(".jinja"):
        filename = f"{resolved}.jinja"
    else:
        filename = resolved
        resolved = resolved[: -len(".jinja")]
    path = tmpl_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"prompt version missing: {path}")
    content = path.read_bytes()
    return {
        "project": project,
        "template": template,
        "version": resolved,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_bytes(content),
        "source": content.decode("utf-8"),
    }


def render_prompt(source: str, row: dict[str, Any]) -> str:
    return Template(source).render(**row)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_dataset_manifest(
    run_dir: Path, dataset_path: Path, rows: list[dict[str, Any]], prompt: dict[str, Any]
) -> dict[str, Any]:
    sample_before = rows[0] if rows else {}
    sample_after = render_prompt(prompt["source"], sample_before) if rows else ""
    manifest = {
        "path": str(dataset_path),
        "sha256": sha256_file(dataset_path) if dataset_path.is_file() else None,
        "row_count": len(rows),
        "prompt": {
            "project": prompt["project"],
            "template": prompt["template"],
            "version": prompt["version"],
            "sha256": prompt["sha256"],
        },
        "sample_diff": {
            "index": 0,
            "before": sample_before,
            "after": sample_after,
        },
    }
    dump_json(run_dir / "dataset_manifest.json", manifest)
    return manifest


def index_run(run_dir: Path, config: dict[str, Any], prompt: dict[str, Any]) -> None:
    db_path = ROOT / "experiments" / "index.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                experiment TEXT,
                path TEXT,
                prompt_project TEXT,
                prompt_template TEXT,
                prompt_version TEXT,
                prompt_sha256 TEXT,
                created_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, experiment, path, prompt_project, prompt_template,
             prompt_version, prompt_sha256, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_dir.name,
                config.get("experiment"),
                str(run_dir),
                prompt["project"],
                prompt["template"],
                prompt["version"],
                prompt["sha256"],
                utc_now(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def maybe_init_wandb(config: dict[str, Any], run_dir: Path):
    if not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb
    except ImportError:
        print("WANDB_API_KEY is set but wandb is not installed; continuing with DIY tracking.")
        return None
    return wandb.init(
        project=config.get("experiment", "custom-fine-tuning"),
        name=run_dir.name,
        config=config,
        dir=str(run_dir),
        reinit=True,
    )


def tail_metrics_sse(metrics_path: Path, follow: bool = False, idle_exit: float = 0.5) -> Iterator[str]:
    """Yield Server-Sent Events for each metrics.jsonl line."""
    offset = 0
    last_data = time.time()
    while True:
        if metrics_path.is_file():
            with metrics_path.open() as fh:
                fh.seek(offset)
                chunk = fh.read()
                offset = fh.tell()
            for line in chunk.splitlines():
                line = line.strip()
                if not line:
                    continue
                last_data = time.time()
                yield f"data: {line}\n\n"
        if not follow:
            if not metrics_path.is_file() or time.time() - last_data >= idle_exit:
                break
        time.sleep(0.05)


def load_diy_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text())
    metrics = []
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        with metrics_path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    metrics.append(json.loads(line))
    prompt = None
    prompt_path = run_dir / "prompt.json"
    if prompt_path.is_file():
        prompt = json.loads(prompt_path.read_text())
    return {
        "run_dir": str(run_dir),
        "config": config,
        "dataset_manifest": manifest,
        "metrics": metrics,
        "prompt": prompt,
    }


def normalize_for_wandb(run_dir: Path) -> dict[str, Any]:
    """Map DIY run files to a W&B-shaped record. Does not upload."""
    diy = load_diy_run(run_dir)
    history = []
    for row in diy["metrics"]:
        item = {"_step": row.get("step")}
        for key, value in row.items():
            if key != "step":
                item[key] = value
        history.append(item)
    return {
        "entity_type": "wandb_run",
        "name": Path(run_dir).name,
        "config": diy["config"],
        "summary": history[-1] if history else {},
        "history": history,
        "prompt": diy["prompt"],
        "dataset_manifest": diy["dataset_manifest"],
    }


def normalize_for_mlflow(run_dir: Path) -> dict[str, Any]:
    """Map DIY run files to an MLflow-shaped record. Does not upload."""
    diy = load_diy_run(run_dir)
    params = {}

    def flatten(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                flatten(f"{prefix}.{key}" if prefix else str(key), inner)
        else:
            params[prefix] = value

    flatten("", diy["config"])
    metrics = []
    for row in diy["metrics"]:
        step = int(row.get("step", 0))
        ts = row.get("timestamp_ms", 0)
        for key, value in row.items():
            if key in ("step", "timestamp", "timestamp_ms"):
                continue
            if isinstance(value, (int, float)):
                metrics.append({"key": key, "value": float(value), "step": step, "timestamp": ts})
    return {
        "entity_type": "mlflow_run",
        "info": {"run_name": Path(run_dir).name, "run_id": Path(run_dir).name},
        "params": params,
        "metrics": metrics,
        "tags": {
            "prompt.project": (diy["prompt"] or {}).get("project"),
            "prompt.template": (diy["prompt"] or {}).get("template"),
            "prompt.version": (diy["prompt"] or {}).get("version"),
            "prompt.sha256": (diy["prompt"] or {}).get("sha256"),
        },
        "dataset_manifest": diy["dataset_manifest"],
    }


class PatchManager:
    """Placeholder patch manager with one basic example hook."""

    def apply(self, patches: list[str], model: Any = None) -> dict[str, Any]:
        applied = []
        for name in patches or []:
            if name == "example":
                applied.append(self.example_patch(model))
            else:
                applied.append({"name": name, "status": "unknown_skipped"})
        return {"applied": applied}

    def example_patch(self, model: Any = None) -> dict[str, Any]:
        # Basic example hook: record that the patch ran. No monkey-patching.
        if model is not None:
            setattr(model, "_example_patch_applied", True)
        return {"name": "example", "status": "applied"}


def preload_hook(config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Prepare patches and from_pretrained kwargs before model init."""
    model_cfg = config.get("model") or {}
    patches = list(config.get("patches") or ["example"])
    dtype_name = str(model_cfg.get("dtype") or "float32")
    dtype = getattr(torch, dtype_name, torch.float32)
    kwargs: dict[str, Any] = {"dtype": dtype, "use_safetensors": True}
    device_map = model_cfg.get("device_map")
    quantization = model_cfg.get("quantization")
    # CPU smoke test: record requested parallelism / map / quant, then stay on CPU.
    if device_map:
        kwargs["device_map"] = None
    if quantization:
        kwargs["quantization_config"] = None
    if model_cfg.get("flash_attention") or (config.get("hooks") or {}).get("flash_attention"):
        kwargs["attn_implementation"] = "eager"
    return patches, kwargs


def pick_auto_model(model_type: str):
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
    )

    mapping = {
        "causal_lm": AutoModelForCausalLM,
        "seq_cls": AutoModelForSequenceClassification,
        "sequence_classification": AutoModelForSequenceClassification,
        "base": AutoModel,
    }
    if model_type not in mapping:
        raise ValueError(f"unsupported model type: {model_type}")
    return mapping[model_type]


def build_local_fallback():
    from transformers import GPT2Config, GPT2LMHeadModel

    vocab = ["<pad>", "<eos>", "<unk>"] + [chr(i) for i in range(32, 127)]

    class CharTokenizer:
        def __init__(self):
            self.pad_token = "<pad>"
            self.eos_token = "<eos>"
            self.unk_token = "<unk>"
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.unk_token_id = 2
            self.vocab = {tok: i for i, tok in enumerate(vocab)}

        def __len__(self):
            return len(self.vocab)

        def __call__(
            self,
            text,
            truncation=True,
            max_length=32,
            padding="max_length",
            return_tensors=None,
        ):
            ids = [self.vocab.get(ch, self.unk_token_id) for ch in text][: max_length - 1]
            ids.append(self.eos_token_id)
            attn = [1] * len(ids)
            if padding == "max_length":
                while len(ids) < max_length:
                    ids.append(self.pad_token_id)
                    attn.append(0)
            out = {"input_ids": ids, "attention_mask": attn}
            if return_tensors == "pt":
                out = {k: torch.tensor([v], dtype=torch.long) for k, v in out.items()}
            return out

    tokenizer = CharTokenizer()
    cfg = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = GPT2LMHeadModel(cfg)
    return model, tokenizer, "local-random-tiny-gpt2"


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def post_load_setup(model, tokenizer, config: dict[str, Any]):
    hooks = config.get("hooks") or {}
    notes = []

    if hooks.get("gradient_checkpointing") or hooks.get("activation_checkpointing"):
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            notes.append("gradient_checkpointing_enable")
        else:
            notes.append("gradient_checkpointing_unavailable")

    if hooks.get("resize_token_embeddings") and tokenizer is not None and hasattr(model, "resize_token_embeddings"):
        model.resize_token_embeddings(len(tokenizer))
        notes.append("resize_token_embeddings")

    if hooks.get("resize_classification_head") or hooks.get("reinit_classification_head"):
        if hasattr(model, "score") and hasattr(model.score, "reset_parameters"):
            model.score.reset_parameters()
            notes.append("reinit_classification_head")
        else:
            notes.append("classification_head_noop")

    if hooks.get("sync_pad_eos", True) and tokenizer is not None:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if getattr(model, "config", None) is not None:
            if pad_id is not None:
                model.config.pad_token_id = pad_id
            if eos_id is not None:
                model.config.eos_token_id = eos_id
        notes.append("sync_pad_eos")

    if hasattr(model, "config") and "use_cache" in hooks:
        model.config.use_cache = bool(hooks.get("use_cache"))
        notes.append(f"use_cache={model.config.use_cache}")

    if hooks.get("cast_norms_bf16"):
        for module in model.modules():
            name = module.__class__.__name__.lower()
            if "norm" in name or "ln_" in name:
                module.to(dtype=torch.bfloat16)
        notes.append("cast_norms_bf16")

    if hooks.get("flash_attention"):
        notes.append("flash_attention_requested_cpu_eager")

    return notes


def attach_adapter(model, config: dict[str, Any]):
    adapter_cfg = config.get("adapter") or {}
    if not adapter_cfg.get("enabled"):
        return model, {"enabled": False, "method": None, "status": "disabled"}
    method = str(adapter_cfg.get("method") or "lora").lower()
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError:
        return model, {
            "enabled": True,
            "method": method,
            "status": "peft_unavailable_noop",
        }
    if method == "qlora":
        # QLoRA needs bitsandbytes/GPU; keep a recorded no-op on this CPU check.
        return model, {
            "enabled": True,
            "method": "qlora",
            "status": "qlora_skipped_cpu",
        }
    target = adapter_cfg.get("target_modules") or ["c_attn"]
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(adapter_cfg.get("r", 4)),
        lora_alpha=int(adapter_cfg.get("lora_alpha", 8)),
        lora_dropout=float(adapter_cfg.get("lora_dropout", 0.0)),
        target_modules=list(target),
    )
    model = get_peft_model(model, lora)
    return model, {
        "enabled": True,
        "method": "lora",
        "status": "attached",
        "r": lora.r,
        "lora_alpha": lora.lora_alpha,
        "target_modules": list(target),
    }


def post_adapter_placement(model, config: dict[str, Any]):
    model_cfg = config.get("model") or {}
    hooks = config.get("hooks") or {}
    device_map = model_cfg.get("device_map")
    device = torch.device("cpu")
    if not device_map:
        model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        # Full fine-tune fallback if adapter left nothing trainable.
        for param in model.parameters():
            param.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no parameter requires grad after adapter placement")
    if hooks.get("fp32_gradients") or hooks.get("fp32_norms"):
        for param in trainable:
            if param.dtype != torch.float32:
                param.data = param.data.float()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, device


def load_model(config: dict[str, Any]):
    """Read run config, apply hooks, return model, tokenizer, adapter config, load notes."""
    model_cfg = config.get("model") or {}
    model_name = model_cfg.get("name") or "hf-internal-testing/tiny-random-gpt2"
    model_type = model_cfg.get("type") or "causal_lm"
    notes: dict[str, Any] = {
        "requested_parallelism": model_cfg.get("parallelism"),
        "requested_dtype": model_cfg.get("dtype"),
        "requested_device_map": model_cfg.get("device_map"),
        "requested_quantization": model_cfg.get("quantization"),
        "cpu_mapping": "parallelism/device_map/quantization recorded; running on CPU",
    }

    patches, kwargs = preload_hook(config)
    manager = PatchManager()
    notes["preload_patches"] = manager.apply(patches, model=None)

    auto_cls = pick_auto_model(model_type)
    tokenizer = None
    source = "hub"
    try:
        tokenizer = load_tokenizer(model_name)
        try:
            model = auto_cls.from_pretrained(model_name, **kwargs)
        except Exception:
            retry = dict(kwargs)
            retry["use_safetensors"] = False
            model = auto_cls.from_pretrained(model_name, **retry)
    except Exception as exc:
        notes["hub_error"] = f"{type(exc).__name__}: {exc}"
        model, tokenizer, model_name = build_local_fallback()
        source = "local_random_fallback"
        print(f"Hub load failed; using local randomly initialized model ({notes['hub_error']})")

    notes["model_source"] = source
    notes["model_name"] = model_name
    notes["post_load"] = post_load_setup(model, tokenizer, config)
    notes["post_load_patches"] = manager.apply(patches, model=model)
    model, adapter_config = attach_adapter(model, config)
    model, device = post_adapter_placement(model, config)
    notes["device"] = str(device)
    notes["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model, tokenizer, adapter_config, notes


class PromptDataset(Dataset):
    def __init__(self, rows, prompt_source, tokenizer, max_length: int):
        self.rows = rows
        self.prompt_source = prompt_source
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        text = render_prompt(self.prompt_source, self.rows[idx])
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def collate(batch):
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


def prepare_run_dir(config: dict[str, Any], run_dir: Path | None) -> Path:
    experiment = config.get("experiment") or "unnamed"
    exp_dir = ROOT / "experiments" / experiment
    exp_dir.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_dir = exp_dir / f"run-{stamp}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_prompt_pointer(run_dir: Path, prompt: dict[str, Any]) -> None:
    dump_json(
        run_dir / "prompt.json",
        {
            "project": prompt["project"],
            "template": prompt["template"],
            "version": prompt["version"],
            "path": prompt["path"],
            "sha256": prompt["sha256"],
        },
    )
    target = ROOT / prompt["path"]
    (run_dir / "prompt.pointer").write_text(prompt["path"] + "\n")
    snapshot = run_dir / "prompt.jinja"
    snapshot.write_bytes(target.read_bytes())


def train(config: dict[str, Any], run_dir: Path) -> Path:
    torch.manual_seed(int((config.get("training") or {}).get("seed", 0)))
    prompt_cfg = config.get("prompt") or {}
    prompt = resolve_prompt(
        prompt_cfg.get("project", "demo"),
        prompt_cfg.get("template", "instruction"),
        prompt_cfg.get("version", "current"),
    )
    write_prompt_pointer(run_dir, prompt)

    dataset_rel = (config.get("dataset") or {}).get("path") or "data/tiny_sft.jsonl"
    dataset_path = Path(dataset_rel)
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    rows = load_jsonl(dataset_path)
    write_dataset_manifest(run_dir, dataset_path, rows, prompt)

    model, tokenizer, adapter_config, load_notes = load_model(config)
    config_out = dict(config)
    config_out["prompt_resolved"] = {
        "project": prompt["project"],
        "template": prompt["template"],
        "version": prompt["version"],
        "sha256": prompt["sha256"],
        "path": prompt["path"],
    }
    config_out["adapter_result"] = adapter_config
    config_out["load_notes"] = load_notes
    dump_json(run_dir / "config.json", config_out)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    index_run(run_dir, config, prompt)

    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    metrics_path.touch()

    train_cfg = config.get("training") or {}
    max_steps = int(train_cfg.get("max_steps", 4))
    batch_size = int(train_cfg.get("batch_size", 2))
    lr = float(train_cfg.get("lr", 5e-4))
    max_length = int(train_cfg.get("max_length", 32))

    dataset = PromptDataset(rows, prompt["source"], tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    wandb_run = maybe_init_wandb(config_out, run_dir)

    model.train()
    step = 0
    data_iter = iter(loader)
    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        step += 1
        record = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "lr": lr,
            "timestamp": utc_now(),
            "timestamp_ms": int(time.time() * 1000),
        }
        append_jsonl(metrics_path, record)
        if wandb_run is not None:
            wandb_run.log({"loss": record["loss"], "lr": lr}, step=step)
        print(f"step {step}/{max_steps} loss={record['loss']:.4f}")

    if wandb_run is not None:
        wandb_run.finish()
    print(f"wrote run to {run_dir}")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone tiny CPU fine-tune")
    parser.add_argument("--config", type=Path, help="experiment or run config YAML")
    parser.add_argument("--run-dir", type=Path, help="existing experiment run folder")
    parser.add_argument("--sse-tail", type=Path, help="stream metrics.jsonl as SSE and exit")
    parser.add_argument("--normalize-wandb", type=Path, help="print W&B-shaped DIY mapping")
    parser.add_argument("--normalize-mlflow", type=Path, help="print MLflow-shaped DIY mapping")
    parser.add_argument("--render-jinja", type=Path, help="render a Jinja file with sample values")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sse_tail:
        metrics = args.sse_tail
        if metrics.is_dir():
            metrics = metrics / "metrics.jsonl"
        for event in tail_metrics_sse(metrics, follow=False):
            sys.stdout.write(event)
        return 0
    if args.normalize_wandb:
        print(json.dumps(normalize_for_wandb(args.normalize_wandb), indent=2))
        return 0
    if args.normalize_mlflow:
        print(json.dumps(normalize_for_mlflow(args.normalize_mlflow), indent=2))
        return 0
    if args.render_jinja:
        source = args.render_jinja.read_text()
        rendered = Template(source).render(
            instruction="Say hello.",
            input="world",
            output="Hello, world.",
        )
        print(rendered)
        return 0

    config = None
    run_dir = args.run_dir
    if run_dir is not None:
        run_dir = Path(run_dir)
        cfg_json = run_dir / "config.json"
        cfg_yaml = run_dir / "config.yaml"
        if cfg_yaml.is_file():
            config = load_yaml(cfg_yaml)
        elif cfg_json.is_file():
            config = json.loads(cfg_json.read_text())
        elif args.config:
            config = load_yaml(args.config)
        else:
            raise SystemExit("run dir needs config.yaml or config.json")
    elif args.config:
        config = load_yaml(args.config)
    else:
        default_cfg = ROOT / "experiments" / "example-tiny-sft" / "config.yaml"
        if default_cfg.is_file():
            config = load_yaml(default_cfg)
        else:
            raise SystemExit("pass --config or --run-dir")

    run_dir = prepare_run_dir(config, run_dir)
    train(config, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
