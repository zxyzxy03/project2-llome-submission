"""Build the fixed 32-start evaluation set and strict-improvement SFT pairs.

The evaluation starts are selected from an already-scored final f2 history.
Training pairs are taken only from an already-scored development f2 history;
no f2/oracle call is made here.  A training pair is used only when both
sequences are feasible and the target has a strictly lower Ehrlich objective
than the source.  Evaluation starts are reserved before pair construction and
are excluded from both sides of every training pair.

The output is deterministic for a fixed input history and seed.  The prompt
and target serialization match the repository's edit-pair format:

    <inc> [source]\n[target]

Run with the project's CPU f2 environment (the environment needs no GPU):

    .venv\\Scripts\\python.exe ...\\prepare_sft_data.py \
        --eval-history f2_final_seed100_random_sideways_history.csv \
        --train-history f2_plateau_history.csv f2_adaptive_es_history.csv \
        --output-dir final_confirmation\\minimal_410m_sft
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence(text: object) -> tuple[int, ...] | None:
    if not isinstance(text, str):
        return None
    try:
        values = tuple(int(part) for part in text.split())
    except ValueError:
        return None
    if len(values) != 32 or any(not 0 <= value < 32 for value in values):
        return None
    return values


def finite_objective(text: object) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def prompt(values: tuple[int, ...]) -> str:
    # Same serialization as our_codes/es_only/policy.py and paired_policy.py.
    return "<inc> " + json.dumps(list(values)) + "\n"


def select_starts(history: Path, count: int) -> list[dict]:
    unique: dict[tuple[int, ...], dict] = {}
    with history.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("feasible") != "True":
                continue
            objective = finite_objective(row.get("objective"))
            values = sequence(row.get("candidate_seq"))
            if objective is None or values is None or values in unique:
                continue
            unique[values] = {
                "sequence": list(values),
                "objective": objective,
                "source_history": str(history.resolve()),
                "source_seed": int(row["seed"]),
                "source_group": row["group"],
                "source_eval_index": int(row["eval_index"]),
            }

    ordered = sorted(unique.values(), key=lambda item: (item["objective"], item["sequence"]))
    if len(ordered) < count:
        raise SystemExit(f"only {len(ordered)} unique feasible starts; need {count}")
    if count == 1:
        selected = [ordered[0]]
    else:
        indices = [
            round(index * (len(ordered) - 1) / (count - 1))
            for index in range(count)
        ]
        selected = [ordered[index] for index in indices]
    for index, item in enumerate(selected):
        item["start_index"] = index
    return selected


def eligible_pairs(
    histories: list[Path],
    reserved: set[tuple[int, ...]],
    max_distance: int,
) -> tuple[list[dict], dict]:
    pairs: dict[tuple[tuple[int, ...], tuple[int, ...]], dict] = {}
    rows = 0
    finite_rows = 0
    skip_reserved = 0
    skip_distance = 0
    skip_not_improving = 0
    per_history: dict[str, int] = {}
    for history in histories:
        history_rows = 0
        with history.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows += 1
                history_rows += 1
                source = sequence(row.get("parent_before_seq"))
                target = sequence(row.get("candidate_seq"))
                if source is None or target is None or source == target:
                    continue
                source_objective = finite_objective(row.get("parent_objective_before"))
                target_objective = finite_objective(row.get("objective"))
                if source_objective is None or target_objective is None:
                    continue
                finite_rows += 1
                if source in reserved or target in reserved:
                    skip_reserved += 1
                    continue
                if target_objective >= source_objective:
                    skip_not_improving += 1
                    continue
                distance = sum(a != b for a, b in zip(source, target))
                if distance > max_distance:
                    skip_distance += 1
                    continue
                key = (source, target)
                if key in pairs:
                    continue
                pairs[key] = {
                    "source_sequence": list(source),
                    "target_sequence": list(target),
                    "source_objective": source_objective,
                    "target_objective": target_objective,
                    "objective_gain_lower_is_better": source_objective - target_objective,
                    "hamming_distance": distance,
                    "source_prompt": prompt(source),
                    "target_json": json.dumps(list(target)),
                    "source_history": str(history.resolve()),
                    "source_phase": row.get("phase"),
                    "source_seed": int(row["seed"]),
                    "source_group": row.get("group"),
                    "source_eval_index": int(row["eval_index"]),
                }
        per_history[str(history.resolve())] = history_rows
    diagnostics = {
        "history_rows_read": rows,
        "history_rows_by_file": per_history,
        "rows_with_two_finite_objectives": finite_rows,
        "candidates_excluded_by_reserved_eval_start": skip_reserved,
        "candidates_excluded_not_strictly_improving": skip_not_improving,
        "candidates_excluded_distance": skip_distance,
        "available_unique_pairs": len(pairs),
    }
    return sorted(pairs.values(), key=lambda item: (
        item["source_sequence"], item["target_sequence"]
    )), diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-history", required=True, type=Path)
    parser.add_argument(
        "--train-history", required=True, nargs="+", type=Path,
        help="One or more already-scored development histories.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--starts", type=int, default=32)
    parser.add_argument("--max-pairs", type=int, default=500)
    parser.add_argument("--max-distance", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    starts = select_starts(args.eval_history, args.starts)
    reserved = {tuple(item["sequence"]) for item in starts}
    all_pairs, pair_diagnostics = eligible_pairs(
        args.train_history, reserved, args.max_distance
    )
    if len(all_pairs) < args.max_pairs:
        selected_pairs = all_pairs
    else:
        # Deterministic without depending on dict or filesystem ordering.
        selected_pairs = random.Random(args.seed).sample(all_pairs, args.max_pairs)
        selected_pairs.sort(key=lambda item: (
            item["source_sequence"], item["target_sequence"]
        ))

    eval_payload = {
        "selection": (
            "32 evenly spaced feasible unique sequences from an already-scored "
            "final f2 history; no new oracle calls"
        ),
        "history": str(args.eval_history.resolve()),
        "history_sha256": sha256(args.eval_history),
        "count": len(starts),
        "starts": starts,
        "new_oracle_calls_for_selection": 0,
    }
    eval_path = args.output_dir / "eval_starts.json"
    eval_path.write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    pair_path = args.output_dir / "train_pairs.jsonl"
    with pair_path.open("w", encoding="utf-8") as handle:
        for row in selected_pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    reserved_in_pairs = sum(
        tuple(row["source_sequence"]) in reserved
        or tuple(row["target_sequence"]) in reserved
        for row in selected_pairs
    )
    manifest = {
        "scope": "small LoRA SFT diagnostic, not the full LLOME pipeline",
        "eval_history": str(args.eval_history.resolve()),
        "eval_history_sha256": sha256(args.eval_history),
        "train_history": [str(path.resolve()) for path in args.train_history],
        "train_history_sha256": {
            str(path.resolve()): sha256(path) for path in args.train_history
        },
        "start_count": len(starts),
        "max_pair_count": args.max_pairs,
        "available_unique_pairs": len(all_pairs),
        "selected_pair_count": len(selected_pairs),
        "selection_seed": args.seed,
        "max_distance": args.max_distance,
        "strict_improvement": "target_objective < source_objective; both feasible",
        "reserved_eval_start_count": len(reserved),
        "reserved_eval_starts_in_selected_pairs": reserved_in_pairs,
        "pair_diagnostics": pair_diagnostics,
        "input_prompt_prefix": "<inc> ",
        "target_serialization": "json.dumps(list(target_sequence))",
        "new_oracle_calls": 0,
        "note": (
            "Only already-scored f2 rows were used to construct training pairs. "
            "The 32 final evaluation starts were reserved before pair construction; "
            "any row with a reserved start as source or target was excluded. No new "
            "oracle calls were made for training data. The evaluation is a diagnostic, "
            "not an independent final confirmation."
        ),
    }
    manifest_path = args.output_dir / "data_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "eval_starts": len(starts),
        "available_unique_pairs": len(all_pairs),
        "selected_pairs": len(selected_pairs),
        "reserved_in_selected_pairs": reserved_in_pairs,
        "output_dir": str(args.output_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
