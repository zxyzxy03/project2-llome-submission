"""Select isolated search and probe starts from already-scored f2 sequences.

Rules are fixed before selection and are never relaxed silently:

* 8 search starts and 8 probe starts, all distinct;
* every start is at Hamming distance >= 4 from every SFT training pair
  source/target sequence;
* all 16 starts are pairwise at Hamming distance >= 4.

If fewer than 16 sequences satisfy the rules, the script writes an explicit
failure report and exits non-zero.  It performs no oracle call: the source
history already contains every score it uses.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

RADIUS = 4
SEARCH_COUNT = 8
PROBE_COUNT = 8


def parse_sequence(text: object) -> tuple[int, ...] | None:
    if not isinstance(text, str):
        return None
    try:
        values = tuple(int(part) for part in text.split())
    except ValueError:
        return None
    if len(values) != 32 or any(not 0 <= value < 32 for value in values):
        return None
    return values


def json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.flush()
    temporary.replace(path)


def training_sequences(path: Path) -> np.ndarray:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pair = json.loads(line)
            rows.append(pair["source_sequence"])
            rows.append(pair["target_sequence"])
    return np.asarray(rows, dtype=np.int16)


def candidate_rows(path: Path) -> list[dict]:
    unique: dict[tuple[int, ...], dict] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("feasible") != "True":
                continue
            try:
                objective = float(row["objective"])
            except (KeyError, ValueError):
                continue
            if not math.isfinite(objective):
                continue
            sequence = parse_sequence(row.get("candidate_seq"))
            if sequence is None:
                continue
            previous = unique.get(sequence)
            if previous is not None:
                if previous["objective"] != objective:
                    raise SystemExit(f"conflicting scores for {sequence}")
                continue
            unique[sequence] = {
                "sequence": list(sequence),
                "objective": objective,
                "source_history": str(path.resolve()),
                "source_seed": int(row["seed"]),
                "source_group": row["group"],
                "source_eval_index": int(row["eval_index"]),
            }
    return sorted(unique.values(), key=lambda item: (item["objective"], item["sequence"]))


def min_distances(candidates: list[dict], training: np.ndarray) -> np.ndarray:
    array = np.asarray([item["sequence"] for item in candidates], dtype=np.int16)
    result = np.empty(len(array), dtype=np.int64)
    for start in range(0, len(array), 1024):
        chunk = array[start:start + 1024]
        distances = (chunk[:, None, :] != training[None, :, :]).sum(axis=2)
        result[start:start + len(chunk)] = distances.min(axis=1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--training-pairs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--radius", type=int, default=RADIUS)
    args = parser.parse_args()

    training = training_sequences(args.training_pairs)
    candidates = candidate_rows(args.history)
    distances = min_distances(candidates, training)

    selected: list[dict] = []
    strata_without_candidate: list[int] = []

    def try_add(item: dict, distance: int, stratum: int | None, target: str) -> bool:
        sequence = np.asarray(item["sequence"], dtype=np.int16)
        if int(distance) < args.radius:
            return False
        if selected:
            existing = np.asarray([row["sequence"] for row in selected], dtype=np.int16)
            pairwise = int((existing != sequence[None, :]).sum(axis=1).min())
            if pairwise < args.radius:
                return False
        else:
            pairwise = None
        row = dict(item)
        row["min_hamming_to_training"] = int(distance)
        row["min_hamming_to_previous_selected"] = pairwise
        row["assigned_to"] = target
        row["stratum"] = stratum
        selected.append(row)
        return True

    # Stratify by objective rank so the 16 starts span the scored range instead
    # of taking the first 16 (which can all be optimal).
    total = SEARCH_COUNT + PROBE_COUNT
    for stratum in range(total):
        start = (stratum * len(candidates)) // total
        end = ((stratum + 1) * len(candidates)) // total
        target = "search" if stratum % 2 == 0 else "probe"
        found = False
        for item, distance in zip(candidates[start:end], distances[start:end]):
            if try_add(item, int(distance), stratum, target):
                found = True
                break
        if not found:
            strata_without_candidate.append(stratum)

    # Fill any missing slot without relaxing the isolation rules.  This is
    # recorded, not silent.
    filled_from_outside_stratum: list[dict] = []
    if len(selected) < total:
        used = {tuple(row["sequence"]) for row in selected}
        for item, distance in zip(candidates, distances):
            if len(selected) == total:
                break
            if tuple(item["sequence"]) in used:
                continue
            missing_search = sum(row["assigned_to"] == "search" for row in selected) < SEARCH_COUNT
            target = "search" if missing_search else "probe"
            before = len(selected)
            if try_add(item, int(distance), None, target):
                filled_from_outside_stratum.append({
                    "assigned_to": target,
                    "sequence": item["sequence"],
                    "reason": "no candidate in its objective stratum satisfied isolation",
                })
                used.add(tuple(item["sequence"]))
            if len(selected) == before:
                continue

    search_selected = [row for row in selected if row["assigned_to"] == "search"]
    probe_selected = [row for row in selected if row["assigned_to"] == "probe"]

    report = {
        "rules": {
            "radius": args.radius,
            "search_count": SEARCH_COUNT,
            "probe_count": PROBE_COUNT,
            "training_source_and_target_both_excluded_neighborhoods": True,
            "pairwise_radius": args.radius,
            "relaxed": False,
            "selection": "16 objective-rank strata, alternating search/probe",
        },
        "history": str(args.history.resolve()),
        "training_pairs": str(args.training_pairs.resolve()),
        "available_unique_feasible_candidates": len(candidates),
        "candidates_meeting_training_radius": int((distances >= args.radius).sum()),
        "selected_count": len(selected),
        "strata_without_candidate": strata_without_candidate,
        "filled_from_outside_stratum": filled_from_outside_stratum,
        "satisfied": (
            len(search_selected) == SEARCH_COUNT
            and len(probe_selected) == PROBE_COUNT
            and len(selected) == total
        ),
        "search": search_selected,
        "probe": probe_selected,
        "new_oracle_calls": 0,
    }
    json_write(args.output, report)
    if not report["satisfied"]:
        print(json.dumps({
            "satisfied": False,
            "selected": len(selected),
            "search": len(search_selected),
            "probe": len(probe_selected),
            "required": total,
            "available_unique_feasible_candidates": len(candidates),
            "candidates_meeting_training_radius": report["candidates_meeting_training_radius"],
            "strata_without_candidate": strata_without_candidate,
            "report": str(args.output.resolve()),
            "action": "stopped; rules were not relaxed",
        }, indent=2))
        raise SystemExit(2)
    print(json.dumps({
        "satisfied": True,
        "search": len(search_selected),
        "probe": len(probe_selected),
        "search_objectives": [row["objective"] for row in search_selected],
        "probe_objectives": [row["objective"] for row in probe_selected],
        "min_training_distance": min(
            row["min_hamming_to_training"] for row in selected
        ),
        "min_pairwise_distance": min(
            row["min_hamming_to_previous_selected"]
            for row in selected
            if row["min_hamming_to_previous_selected"] is not None
        ),
        "strata_without_candidate": strata_without_candidate,
        "filled_from_outside_stratum": len(filled_from_outside_stratum),
        "output": str(args.output.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
