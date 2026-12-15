"""Summarize the three repeated search seeds without mixing task instances."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ARMS = ("no_update", "fixed_gaussian_es", "adaptive_diagonal_es")
SEEDS = (20261214, 20261215, 20261216)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--starts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    starts_payload = json.loads(args.starts.read_text(encoding="utf-8"))
    search_starts = [tuple(row["sequence"]) for row in starts_payload["search"]]
    start_fitness = [-row["objective"] for row in starts_payload["search"]]
    probe_starts = [tuple(row["sequence"]) for row in starts_payload["probe"]]

    per_start_rows: list[dict] = []
    run_rows: list[dict] = []
    pairwise_rows: list[dict] = []
    probe_rows: list[dict] = []
    for seed in SEEDS:
        for arm in ARMS:
            run_dir = args.root / f"seed_{seed}" / arm
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            history = [
                json.loads(line)
                for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            candidates_by_start = [[] for _ in range(8)]
            for row in history:
                for position, candidate in enumerate(row["candidates"]):
                    candidates_by_start[(position % 16) % 8].append(candidate)
            gains = []
            for index in range(8):
                candidates = candidates_by_start[index]
                rewards = [candidate["reward"] for candidate in candidates]
                best = max(rewards)
                gain = best - start_fitness[index]
                gains.append(gain)
                copies = sum(
                    tuple(candidate["sequence"]) == search_starts[index]
                    for candidate in candidates
                    if candidate["sequence"] is not None
                )
                per_start_rows.append({
                    "seed": seed,
                    "arm": arm,
                    "start_index": index,
                    "start_fitness": start_fitness[index],
                    "best_generated_fitness": best,
                    "best_gain": gain,
                    "strict_improvements": sum(
                        reward > start_fitness[index] + 1e-12 for reward in rewards
                    ),
                    "copies": copies,
                    "candidates": len(candidates),
                    "copy_rate": copies / len(candidates),
                })
            probe = json.loads((run_dir / "probe.json").read_text(encoding="utf-8"))
            initial = probe["initial"]["rows"]
            final = probe["final"]["rows"]
            changed = sum(a["sequence"] != b["sequence"] for a, b in zip(initial, final))
            reward_abs_change = sum(abs(a["reward"] - b["reward"]) for a, b in zip(initial, final))
            reward_delta = (
                statistics.mean(row["reward"] for row in final)
                - statistics.mean(row["reward"] for row in initial)
            )
            initial_copies = sum(
                tuple(row["sequence"]) == start
                for row, start in zip(initial, probe_starts)
                if row["sequence"] is not None
            )
            final_copies = sum(
                tuple(row["sequence"]) == start
                for row, start in zip(final, probe_starts)
                if row["sequence"] is not None
            )
            probe_rows.append({
                "seed": seed,
                "arm": arm,
                "initial_mean_reward": statistics.mean(row["reward"] for row in initial),
                "final_mean_reward": statistics.mean(row["reward"] for row in final),
                "reward_delta": reward_delta,
                "reward_abs_change": reward_abs_change,
                "changed_outputs": changed,
                "probe_count": len(initial),
                "initial_copies": initial_copies,
                "final_copies": final_copies,
            })
            parsed = sum(candidate["sequence"] is not None for row in history for candidate in row["candidates"])
            feasible = sum(candidate["feasible"] for row in history for candidate in row["candidates"])
            attempts = sum(len(row["candidates"]) for row in history)
            oracle = summary["oracle"]
            run_rows.append({
                "seed": seed,
                "arm": arm,
                "avg_best_gain": statistics.mean(gains),
                "median_best_gain": statistics.median(gains),
                "min_best_gain": min(gains),
                "max_best_gain": max(gains),
                "search_attempts": attempts,
                "parse_rate": parsed / attempts,
                "feasible_rate": feasible / attempts,
                "search_copy_rate": sum(
                    row["copies"] for row in per_start_rows[-8:]
                ) / attempts,
                "probe_copy_rate_initial": initial_copies / len(initial),
                "probe_copy_rate_final": final_copies / len(final),
                "new_calls_search": oracle["new_queries"].get("search", 0),
                "new_calls_probe": oracle["new_queries"].get("probe", 0),
                "cache_hits_search": oracle["cache_hits"].get("search", 0),
                "cache_hits_probe": oracle["cache_hits"].get("probe", 0),
                "parse_failures_search": oracle["invalid"].get("search", 0),
                "parse_failures_probe": oracle["invalid"].get("probe", 0),
                "runtime_seconds": summary["runtime_seconds"],
                "peak_vram_allocated_mib": summary["peak_vram_allocated_mib"],
            })

    for seed in SEEDS:
        for index in range(8):
            no_update = next(
                row for row in per_start_rows
                if row["seed"] == seed and row["arm"] == "no_update" and row["start_index"] == index
            )
            for arm in ("fixed_gaussian_es", "adaptive_diagonal_es"):
                row = next(
                    row for row in per_start_rows
                    if row["seed"] == seed and row["arm"] == arm and row["start_index"] == index
                )
                pairwise_rows.append({
                    "seed": seed,
                    "arm": arm,
                    "start_index": index,
                    "best_gain_arm": row["best_gain"],
                    "best_gain_no_update": no_update["best_gain"],
                    "best_gain_diff_vs_no_update": row["best_gain"] - no_update["best_gain"],
                    "copy_rate_arm": row["copy_rate"],
                    "copy_rate_no_update": no_update["copy_rate"],
                    "copy_rate_diff_vs_no_update": row["copy_rate"] - no_update["copy_rate"],
                })

    aggregate_rows = []
    for arm in ARMS:
        arm_runs = [row for row in run_rows if row["arm"] == arm]
        arm_starts = [row for row in per_start_rows if row["arm"] == arm]
        aggregate_rows.append({
            "arm": arm,
            "seeds": len(arm_runs),
            "mean_avg_best_gain": statistics.mean(row["avg_best_gain"] for row in arm_runs),
            "min_avg_best_gain": min(row["avg_best_gain"] for row in arm_runs),
            "max_avg_best_gain": max(row["avg_best_gain"] for row in arm_runs),
            "mean_probe_reward_delta": statistics.mean(
                row["reward_delta"] for row in probe_rows if row["arm"] == arm
            ),
            "changed_probe_outputs": sum(
                row["changed_outputs"] for row in probe_rows if row["arm"] == arm
            ),
            "mean_search_copy_rate": statistics.mean(row["search_copy_rate"] for row in arm_runs),
            "mean_parse_rate": statistics.mean(row["parse_rate"] for row in arm_runs),
            "mean_feasible_rate": statistics.mean(row["feasible_rate"] for row in arm_runs),
            "total_new_calls": sum(
                row["new_calls_search"] + row["new_calls_probe"] for row in arm_runs
            ),
            "total_cache_hits": sum(
                row["cache_hits_search"] + row["cache_hits_probe"] for row in arm_runs
            ),
            "total_parse_failures": sum(
                row["parse_failures_search"] + row["parse_failures_probe"] for row in arm_runs
            ),
            "total_runtime_seconds": sum(row["runtime_seconds"] for row in arm_runs),
            "max_peak_vram_mib": max(row["peak_vram_allocated_mib"] for row in arm_runs),
            "mean_best_gain_by_start": {
                str(index): statistics.mean(
                    row["best_gain"] for row in arm_starts if row["start_index"] == index
                )
                for index in range(8)
            },
        })

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "per_start_metrics.csv", per_start_rows)
    write_csv(args.output / "run_metrics.csv", run_rows)
    write_csv(args.output / "pairwise_vs_no_update.csv", pairwise_rows)
    write_csv(args.output / "probe_metrics.csv", probe_rows)
    write_csv(args.output / "arm_seed_summary.csv", aggregate_rows)
    payload = {
        "scope": "three search seeds on the same f2 instance; not three task instances",
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "candidate_attempts": len(SEEDS) * len(ARMS) * 1296,
        "new_calls": sum(row["new_calls_search"] + row["new_calls_probe"] for row in run_rows),
        "cache_hits": sum(row["cache_hits_search"] + row["cache_hits_probe"] for row in run_rows),
        "parse_failures": sum(
            row["parse_failures_search"] + row["parse_failures_probe"] for row in run_rows
        ),
        "aggregate": aggregate_rows,
        "start_0_note": "Start 0 is already optimal (fitness 1.0); copying it is not search success.",
        "pairwise_note": "Pairwise differences are relative to the same seed's no_update arm.",
    }
    (args.output / "analysis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
