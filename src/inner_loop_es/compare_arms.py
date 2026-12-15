"""Compare the three inner-loop arms without importing any external results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=["no_update", "fixed_gaussian_es", "adaptive_diagonal_es"])
    parser.add_argument("--output-prefix", required=True, type=Path)
    args = parser.parse_args()

    summaries = {
        arm: json.loads((args.root / arm / "summary.json").read_text(encoding="utf-8"))
        for arm in args.arms
    }
    initial = {
        arm: [row["sequence"] for row in summary["initial_probe"]["rows"]]
        for arm, summary in summaries.items()
    }
    initial_rewards = {
        arm: [row["reward"] for row in summary["initial_probe"]["rows"]]
        for arm, summary in summaries.items()
    }
    reference_arm = args.arms[0]
    initial_sequences_identical = all(
        value == initial[reference_arm] for value in initial.values()
    )
    initial_rewards_identical = all(
        value == initial_rewards[reference_arm] for value in initial_rewards.values()
    )
    no_update_unchanged = summaries.get("no_update", {}).get("no_update_center_unchanged")
    if no_update_unchanged is False:
        raise SystemExit("no_update arm changed the center parameters")

    rows = []
    for arm, summary in summaries.items():
        rows.append({
            "arm": arm,
            "steps": summary["steps"],
            "probe_parameter_update_delta": summary["probe_parameter_update_delta"],
            "probe_initial_mean_reward": summary["initial_probe"]["mean_reward"],
            "probe_final_mean_reward": summary["final_probe"]["mean_reward"],
            "best_so_far_search_reward": summary["best_so_far_search_reward"],
            "oracle_search_new": summary["oracle"]["new_queries"].get("search", 0),
            "oracle_probe_new": summary["oracle"]["new_queries"].get("probe", 0),
            "oracle_cache_hits_search": summary["oracle"]["cache_hits"].get("search", 0),
            "oracle_cache_hits_probe": summary["oracle"]["cache_hits"].get("probe", 0),
            "oracle_invalid_search": summary["oracle"]["invalid"].get("search", 0),
            "oracle_invalid_probe": summary["oracle"]["invalid"].get("probe", 0),
            "generation_attempts": summary["generation_attempts"],
            "runtime_seconds": summary["runtime_seconds"],
            "peak_vram_allocated_mib": summary["peak_vram_allocated_mib"],
        })

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "arms": args.arms,
        "root": str(args.root.resolve()),
        "initial_probe_sequences_identical": initial_sequences_identical,
        "initial_probe_rewards_identical": initial_rewards_identical,
        "no_update_center_unchanged": no_update_unchanged,
        "rows": rows,
        "notes": [
            "probe_parameter_update_delta = mean final probe reward - mean initial probe reward.",
            "best_minus_mean is not included here as a total: it is descriptive only.",
            "All rows come from this run; no external ES result is imported.",
        ],
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not initial_sequences_identical or not initial_rewards_identical:
        raise SystemExit("initial probes differ across arms")
    print(json.dumps({
        "initial_probe_sequences_identical": initial_sequences_identical,
        "initial_probe_rewards_identical": initial_rewards_identical,
        "no_update_center_unchanged": no_update_unchanged,
        "rows": rows,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
