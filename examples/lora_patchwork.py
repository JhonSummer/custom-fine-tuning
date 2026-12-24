# Run-level patchwork override for a LoRA smoke test. Use it with:
#   mkdir -p /tmp/lora && cp examples/lora_patchwork.py /tmp/lora/patchwork.py   # run-level files use slot names
#   python main.py --config experiments/smollm2-causal/config.yaml --slots-dir /tmp/lora --train
# Requires `pip install peft`. The core never imports peft.
#
# The checkpoint of a peft model holds only the adapter (adapter_config.json, adapter_model.safetensors)
# plus tokenizer and state.pt. On resume or reload, load_model() loads the base model from
# config["model"]["name"] and passes config["checkpoint"]; after_load attaches the saved adapter.
# The same after_load also runs on resume, so the optimizer state matches the reloaded adapter.

from peft import LoraConfig, PeftModel, get_peft_model

LORA = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear")


def after_load(model, tokenizer, config):
    if config.get("checkpoint"):
        model = PeftModel.from_pretrained(model, config["checkpoint"], is_trainable=True)
    else:
        model = get_peft_model(model, LORA)
    return model, tokenizer
