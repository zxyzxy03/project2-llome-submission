# Pilot attempt provenance

The valid 2-step pilot is `pilot/`. Earlier attempts are preserved here and are
not used for any conclusion:

- `pilot_degenerate_starts/`: first pilot. Starts were the first 16 by objective,
  so all probe starts were optimal and the probe could not discriminate.
  The start-selection rule was then fixed to objective-rank stratification
  without relaxing the isolation radius.
- `pilot_pre_base_freeze_fix/`: before freezing the base model after adapter
  loading. Adapter tensors were already frozen, but the aggregate check counted
  LoRA tensors as base parameters and reported `base_model_frozen=false`.
- `pilot_pre_freeze_label_fix/`: before separating LoRA from non-LoRA tensors in
  that check. The valid pilot reports `base_model_frozen=true` and
  `adapter_all_frozen=true`.

No formal-run result is taken from these directories. Oracle journals in each
attempt are separate.
