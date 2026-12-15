"""Select eight feasible, distinct start sequences from an existing f2 run.

The sequences are taken from the already-completed final confirmation history,
so this step performs no new oracle calls.  The selected starts span the
observed feasible objective range.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()

    unique: dict[str, dict] = {}
    with args.history.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("feasible") != "True":
                continue
            try:
                objective = float(row["objective"])
            except (KeyError, ValueError):
                continue
            if not math.isfinite(objective):
                continue
            sequence = tuple(int(x) for x in row["candidate_seq"].split())
            if len(sequence) != 32:
                continue
            key = " ".join(str(x) for x in sequence)
            if key in unique:
                continue
            unique[key] = {
                "sequence": list(sequence),
                "objective": objective,
                "source_history": str(args.history),
                "source_seed": int(row["seed"]),
                "source_group": row["group"],
                "source_eval_index": int(row["eval_index"]),
            }

    ordered = sorted(unique.values(), key=lambda item: item["objective"])
    if len(ordered) < args.count:
        raise SystemExit(f"Only {len(ordered)} feasible unique sequences; need {args.count}")
    if args.count == 1:
        selected = [ordered[0]]
    else:
        indices = [
            round(i * (len(ordered) - 1) / (args.count - 1))
            for i in range(args.count)
        ]
        selected = [ordered[index] for index in indices]

    payload = {
        "selection": "eight evenly spaced feasible unique objectives from an existing f2 history",
        "history": str(args.history.resolve()),
        "available_feasible_unique": len(ordered),
        "count": len(selected),
        "starts": selected,
        "new_oracle_calls_for_selection": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
