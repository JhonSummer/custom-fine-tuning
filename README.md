# custom-fine-tuning

A small, minimal scaffold for fine-tuning experiments. It runs on CPU with a tiny model and is meant to grow later.

## Setup

```bash
pip install -r requirements.txt
pip install peft   # optional, for LoRA
```

## Run

Create an experiment and a run folder:

```bash
python3 main.py --experiment example-tiny-sft --run-id run-cpu-smoke
```

Add `--train` to launch `train.py` right after.

Train from a run folder or a config:

```bash
python3 train.py --run-dir experiments/example-tiny-sft/run-cpu-smoke
python3 train.py --config experiments/example-tiny-sft/config.yaml
```

Other `train.py` modes: `--render-jinja <file>`, `--sse-tail <run-dir>`, `--normalize-wandb <run-dir>`, `--normalize-mlflow <run-dir>`.

## Layout

- `main.py`: creates `experiments/<name>/config.yaml` and a `run-*/` folder, and records the prompt version.
- `train.py`: standalone trainer. Writes `config.json`, `dataset_manifest.json` and `metrics.jsonl` into the run folder, and indexes runs in `experiments/index.sqlite`.
- `prompts/<project>/<template>/`: versioned Jinja prompts (`v1.jinja`, `v2.jinja`, ...) with a `current` pointer.
- `data/tiny_sft.jsonl`: 4-row toy dataset.
- `experiments/example-tiny-sft/config.yaml`: example config (tiny GPT-2, LoRA).

Run folders and `index.sqlite` are generated and not tracked.

Weights & Biases logging is used only when `WANDB_API_KEY` is set.

Owner: s8n
