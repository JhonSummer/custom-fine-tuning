# Slot: patchwork.py (comments only; an empty file means the built-in defaults run)
#
# Optional functions, called by models.load_model() in this order:
#
#   before_load(config, kwargs) -> dict
#     config: the run's frozen config plus "checkpoint" (the folder being resumed
#             from, or None on a fresh start).
#     kwargs: keyword arguments for <ModelClass>.from_pretrained(), starting from
#             config["model"]["load_kwargs"] (or {}).
#     Returns the kwargs dict to pass on (for example dtype or attn_implementation).
#     Default: returns kwargs unchanged.
#
#   after_load(model, tokenizer, config) -> (model, tokenizer)
#     Called after loading and before the model moves to its device. Use it for
#     model capabilities, targeted fixes or kernels (adapters, frozen layers, a
#     corrected attention mask, a pad token).
#     Returns a 2-tuple (model, tokenizer); anything else is rejected.
#     Default: returns (model, tokenizer) unchanged.
#     Resume also loads through after_load (from <run>/checkpoint), so changes that
#     add modules must be safe to apply to an already-patched checkpoint.
#
# Resolution: <slots_dir>/patchwork.py (run) > slots/patchwork.py (project) > built-in.
# Each function is resolved on its own; the winner's file is copied into
# <run>/slots/<origin>/patchwork.py and recorded in slots.json with its sha256.
#
# Verifier (proposed, not implemented yet; provisional pending review):
#   python verifiers/patchwork.py --slot <path/to/patchwork.py> --model <name>
#   Builds a seeded two-layer model of the same architecture with dropout off and
#   compares valid-token logits and named gradients against an unpatched reference
#   at dtype-appropriate tolerances. With packing it also checks that examples in
#   one sequence cannot attend to each other. Intentional behavior changes must
#   document the expected difference and test against a correct reference.
