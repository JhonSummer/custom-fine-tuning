# custom-fine-tuning

A small fine-tuning engine for T5 seq2seq (`t5-small`) and decoder-only causal SFT. It runs on CPU and keeps the
training path short enough to read in one sitting.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py --train                       # create a run from experiments/t5-seq2seq/config.yaml and train it
python main.py --run-id run-smoke --lr 1e-4  # create a run only; explicit flags override the YAML
python train.py --run-dir experiments/t5-seq2seq/run-smoke                 # train, or resume if checkpoint/ exists
python train.py --run-dir experiments/t5-seq2seq/run-smoke --max-steps 10  # continue a finished run
python train.py --run-dir ... --deadline-minutes 50   # save and stop after the first update past the budget
```

`fit()` also saves a resumable checkpoint between updates every `training.checkpoint_every_minutes` (default 12)
and, if set, every `training.checkpoint_every_steps`, plus at the end and at the deadline.

Only flags you pass override the YAML. A run folder is never overwritten.

Causal SFT (`model.type: causal`, see `experiments/smollm2-causal/config.yaml`) trains on prompt + target + eos with
the loss on target and eos only. LoRA is not part of the core; `examples/lora_patchwork.py` shows it as a run-level
`patchwork.after_load` override (needs `pip install peft`). A peft checkpoint stores only the adapter, and the same
override re-attaches it on resume.

## Reading order

One path, plain functions, explicit calls:

1. `main.py`: CLI; picks the experiment config, calls `resolve_run()`, optionally starts `train.py` in a fresh process.
2. `run.py` `resolve_run()`: resolves the config once, resolves the prompt `current` pointer once and copies
   the prompt into the run (`prompt.jinja`), freezes slot sources, and writes `config.yaml`,
   `slots.json` and `provenance.json` (git revision, sha256 of config, prompt, dataset and slots, package versions).
3. `models.py` `load_model()`: calls `before_load`, loads a matched model and tokenizer, calls `after_load`, picks the device.
4. `data.py` `build_dataloader()`: rows rendered with the run's frozen prompt, encoded by `encode` (seq2seq or causal
   by `model.type`), right-padded per batch, in a seeded order that can start mid-epoch.
5. `train.py` `fit()`: gradient accumulation, forward, loss, backward, clipping, AdamW, then `evaluate()`
   (eval loss, greedy generations, `score`) and `save_checkpoint()`.

`train.py` reads only the run folder, so moving `prompts/.../current` after a run is created does not change it.

## Run folder

`experiments/<experiment>/run-*/` (ignored by Git) holds `config.yaml`, `prompt.jinja`, `provenance.json`,
`slots.json`, `slots/<origin>/*.py` (frozen slot sources), `metrics.jsonl` (append-only, one row per update),
`evals.jsonl`, `invocations.jsonl`, and `checkpoint/` (safetensors weights, tokenizer, and `state.pt` with
optimizer, step, Python/NumPy/torch/CUDA RNG states and data position). A resumed run continues with the same
losses an uninterrupted run would produce.

## Slots

`slots/` holds five comments-only templates documenting optional functions:
`patchwork.py` (`before_load`, `after_load`), `dataset_adapters.py` (`encode`), `config_planner.py` (`propose`),
`weight_converters.py` (`export`), `eval_harness.py` (`score`). Empty templates mean the built-in defaults in
`slots.py` and `data.py` run. For each function, a run-level file (`--slots-dir`) wins over the project file,
which wins over the built-in; exactly one implementation is called, and its source is frozen into the run.

Owner: s8n
