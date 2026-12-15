"""Minimal compatibility notes for the shared inner-loop entry.

The shared repository's inner-loop prompt is produced by
``llome-replication/finetune_utils.py::formatting_texts_func_edit_pairs`` with
``include_target=False`` and default ``prefix="<inc>"``.  For one particle this
is exactly ``our_codes/es_only/policy.py::prompt``:

    "<inc> " + json.dumps(list(particle)) + "\\n"

No part of the large ``finetune_utils`` module is copied here.  The model-side
loop imports ``es_only.policy`` instead.  ``source_record`` stores the shared
file path and hash so the equivalence can be audited later.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from es_only.policy import prompt


def source_record(path: Path) -> dict:
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "reused_interface": "es_only.policy.prompt",
        "shared_reference": (
            "llome-replication/iterative_generation.py:137 calls "
            "formatting_texts_func_edit_pairs(include_target=False); "
            "finetune_utils.py:970 implements it"
        ),
        "difference": (
            "Only the single-particle prompt serialization is used. No pandas, "
            "s3fs, wandb, holo, botorch, or Hydra import is needed in the Pythia env."
        ),
    }


__all__ = ["prompt", "source_record"]
