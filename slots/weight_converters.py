# Slot: weight_converters.py (comments only; an empty file means the built-in default runs)
#
# Optional function, called by train.py after the final checkpoint is saved:
#
#   export(checkpoint, destination, config) -> None
#     checkpoint: Path to <run>/checkpoint (safetensors weights, tokenizer files,
#                 state.pt with optimizer, step, RNG and data position).
#     destination: Path to <run>/export (not created by the framework).
#     config: the run's frozen config.
#     Writes an export format (merged adapter, GGUF, another dtype) under
#     destination. It must not modify the checkpoint, so the run can still resume.
#     Default: does nothing; the checkpoint is already a Hugging Face folder.
#
# Resolution: <slots_dir>/weight_converters.py (run) > slots/weight_converters.py
# (project) > built-in.
#
# Verifier (proposed, not implemented yet; provisional pending review):
#   python verifiers/weight_converters.py --slot <path> --run-dir <run>
#   Reloads the export in a fresh process and compares logits on fixed inputs
#   with the checkpoint at tolerances suited to the exported dtype.
