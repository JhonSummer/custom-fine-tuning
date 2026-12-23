"""Load a matched model and tokenizer, pick a device, and call the explicit model hooks."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# causal_lm joins here (AutoModelForCausalLM) once data.py has a causal collate.
MODEL_CLASSES = {"seq2seq": AutoModelForSeq2SeqLM}


def select_device(config: dict) -> torch.device:
    wanted = config.get("device", "auto")
    if wanted == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(wanted)


def check_match(model, tokenizer) -> None:
    vocab = model.get_input_embeddings().num_embeddings
    if len(tokenizer) > vocab:
        raise ValueError(f"tokenizer has {len(tokenizer)} tokens but the model embeds only {vocab}")
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer has no pad token; set one in after_load")


def load_model(config: dict, hooks: dict, checkpoint: Path | None = None):
    """Load from the configured name, or from a run checkpoint when resuming.

    before_load(config, kwargs) and after_load(model, tokenizer, config) run on
    both paths, so hooks that change the architecture must be safe to repeat.
    """
    model_cfg = config["model"]
    model_type = model_cfg.get("type", "seq2seq")
    if model_type not in MODEL_CLASSES:
        raise ValueError(f"model.type={model_type} is not supported yet; known: {sorted(MODEL_CLASSES)}")
    source = str(checkpoint or model_cfg["name"])

    kwargs = hooks["before_load"](config, dict(model_cfg.get("load_kwargs") or {}))
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = MODEL_CLASSES[model_type].from_pretrained(source, **kwargs)
    model, tokenizer = hooks["after_load"](model, tokenizer, config)
    check_match(model, tokenizer)

    device = select_device(config)
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        raise RuntimeError("no parameter requires grad")
    print(f"loaded {source} ({model_type}) on {device}: {trainable:,} trainable parameters")
    return model, tokenizer, device
