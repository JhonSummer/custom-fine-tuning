# Slot: eval_harness.py (comments only; an empty file means the built-in default runs)
#
# Optional function, called by train.evaluate() after greedy generation:
#
#   score(predictions, references) -> dict[str, float]
#     predictions: list[str], decoded model outputs, one per evaluation row.
#     references: list[str], the matching row["output"] values.
#     Returns metric names mapped to numbers; written to <run>/evals.jsonl next
#     to eval_loss and three decoded samples.
#     Default: {"exact_match": fraction of stripped predictions equal to references}.
#
# Resolution: <slots_dir>/eval_harness.py (run) > slots/eval_harness.py
# (project) > built-in.
#
# Verifier (proposed, not implemented yet; provisional pending review):
#   python verifiers/eval_harness.py --slot <path>
#   Scores hand-written fixtures with known answers (all correct, all wrong,
#   empty prediction, whitespace differences) and checks the expected numbers.
