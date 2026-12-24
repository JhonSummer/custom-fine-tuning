# Slot: dataset_adapters.py (comments only; an empty file means the built-in default runs)
#
# Optional function, called by train.py once per row before batching:
#
#   encode(row, tokenizer, config) -> dict
#     row: one dataset row (JSONL object) plus two fields added by data.py:
#          "source" = the row rendered with the run's frozen prompt.jinja,
#          "target" = row["output"].
#     tokenizer: the tokenizer returned by models.load_model().
#     config: the run's frozen config.
#     Returns lists or 1-D tensors with keys input_ids, attention_mask and labels.
#     For seq2seq, input_ids encode the source and labels the target (unpadded).
#     For causal, input_ids is the whole sequence and labels has -100 wherever the
#     position is prompt or padding (padding is found by attention_mask == 0).
#     Padding happens per batch in data.collate_padded (labels padded with -100).
#     Rejected: missing keys, labels with no supervised token, seq2seq labels that
#     contain the pad id, seq2seq targets copied into input_ids, and causal labels
#     that are not -100 at padding positions.
#     Default: data.encode_example, which picks encode_seq2seq or encode_causal by
#     model.type (truncates to training.max_source_length and max_target_length).
#
# Resolution: <slots_dir>/dataset_adapters.py (run) > slots/dataset_adapters.py
# (project) > built-in. The winning source is frozen into the run before training.
#
# Verifier (proposed, not implemented yet; provisional pending review):
#   python verifiers/dataset_adapters.py --slot <path> --run-dir <run>
#   Decodes five examples plus edge cases (empty input, over-long source/target).
#   For T5 it checks separate source and target and -100 label padding. For
#   assistant-only causal SFT it checks prompt and pad masking, supervised answer
#   tokens, turn endings and truncation, and rejects target leakage.
