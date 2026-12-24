# Slot: config_planner.py (comments only; an empty file means the built-in default runs)
#
# Optional function, called once by run.resolve_run() before config.yaml is frozen:
#
#   propose(model_info, hardware, budget) -> dict
#     model_info: copy of config["model"] (name, type, ...).
#     hardware: {"cuda": bool, "platform": str}.
#     budget: copy of config["budget"] (or {}), e.g. {"max_memory_gb": 15}.
#     Returns a plain dict of training settings. Allowed keys: batch_size,
#     grad_accum_steps, lr, max_grad_norm, max_source_length, max_target_length;
#     values must be positive numbers. Unknown keys reject the run.
#     Accepted values are written into config["training"], except keys the user
#     set with an explicit CLI flag. The proposal is recorded in provenance.json.
#     Default: returns {} (the YAML stays as written).
#
# Resolution: <slots_dir>/config_planner.py (run) > slots/config_planner.py
# (project) > built-in.
#
# Verifier (proposed, not implemented yet; provisional pending review):
#   python verifiers/config_planner.py --slot <path> --run-dir <run>
#   Runs two full optimizer updates on the real device at representative and the
#   longest allowed lengths, including optimizer allocation, and reports peak
#   memory, headroom, finite loss and gradients, trainable parameters and
#   supervised tokens/sec. This is a fit check, never an OOM guarantee.
