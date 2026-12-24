# custom-fine-tuning

A small seq2seq starter for fine-tuning T5. It runs a short training loop on a tiny dataset, on CPU or GPU.

## Setup

```bash
pip install -r requirements.txt
```

## Run

Create an experiment and a run folder:

```bash
python3 main.py --experiment t5-seq2seq --run-id run-cpu-t5
```

Add `--train` to launch `train.py` right after.

Train from a run folder or a config:

```bash
python3 train.py --run-dir experiments/t5-seq2seq/run-cpu-t5
python3 train.py --config experiments/t5-seq2seq/config.yaml
```

## Layout

- `main.py`: creates `experiments/<name>/config.yaml` and a `run-*/` folder, and records the prompt version.
- `train.py`: standalone seq2seq trainer. Writes `config.json`, `dataset_manifest.json` and `metrics.jsonl` into the run folder.
- `prompts/<project>/<template>/`: versioned Jinja prompts (`v1.jinja`, `v2.jinja`, ...) with a `current` pointer.
- `data/t5_tiny.jsonl`: 4-row toy dataset.
- `experiments/t5-seq2seq/config.yaml`: example config (t5-small).

Run folders are generated and not tracked.

Owner: s8n
