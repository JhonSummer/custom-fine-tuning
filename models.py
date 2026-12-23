"""Load a matched model and tokenizer, pick a device, and call the explicit model hooks."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_CLASSES = {"seq2seq": AutoModelForSeq2SeqLM, "causal": AutoModelForCausalLM}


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
    # An adapter-only checkpoint (adapter_config.json, no config.json) reloads the base model; after_load re-attaches it.
    adapter_only = checkpoint is not None and (Path(checkpoint) / "adapter_config.json").exists() \
        and not (Path(checkpoint) / "config.json").exists()
    source = str(checkpoint) if checkpoint and not adapter_only else model_cfg["name"]
    config = {**config, "checkpoint": str(checkpoint) if checkpoint else None}  # hooks see where to reload from

    kwargs = hooks["before_load"](config, dict(model_cfg.get("load_kwargs") or {}))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint or source)  # the run's tokenizer is saved with every checkpoint
    if tokenizer.pad_token is None:  # pad == eos is safe: padding is masked by attention_mask and label position
        tokenizer.pad_token = tokenizer.eos_token
    if model_type == "causal":
        tokenizer.padding_side = "left"  # evaluate() batches prompts for generation; collate pads right itself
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
