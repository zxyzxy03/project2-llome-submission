"""Build compact Markdown/JSON summaries from the frozen final CSVs.

Read-only analysis; no f2 calls and no changes to existing results.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent


def rows(name: str) -> list[dict[str, str]]:
    with (BASE / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    final = rows("f2_final_per_seed.csv")
    aggregate = rows("f2_final_aggregate.csv")
    comparisons = rows("f2_final_comparisons_aggregate.csv")
    dev = rows("f2_dev_per_seed.csv")
    dev_aggregate = rows("f2_dev_aggregate.csv")

    labels = {
        "random_sideways": "random",
        "fixed_gaussian_es_sideways": "fixed",
        "adaptive_diagonal_es_sideways": "adaptive",
    }
    by_seed: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in final:
        by_seed[int(row["seed"])][row["group"]] = row

    compact_lines = [
        "| seed | random | fixed Gaussian ES | adaptive diagonal ES |",
        "|---:|---:|---:|---:|",
    ]
    for seed in sorted(by_seed):
        cells = []
        for group in labels:
            row = by_seed[seed][group]
            cells.append(f"{float(row['best_objective']):.6f}")
        compact_lines.append(f"| {seed} | " + " | ".join(cells) + " |")

    agg_lines = [
        "| method | n | mean best | std best | median best | objective=-1 count | mean regret | mean feasible | mean duplicate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        agg_lines.append(
            "| {method} | {n} | {mean:.6f} | {std:.6f} | {median:.6f} | {success} | {regret:.6f} | {feas:.6f} | {dup:.6f} |".format(
                method=labels[row["group"]],
                n=row["n"],
                mean=float(row["mean_best_objective"]),
                std=float(row["std_best_objective"]),
                median=float(row["median_best_objective"]),
                success=row["best_success_count"],
                regret=float(row["mean_regret"]),
                feas=float(row["mean_feasible_ratio"]),
                dup=float(row["mean_duplicate_ratio"]),
            )
        )

    pair_lines = [
        "| comparison | n | A better | tie | B better | mean delta best (B-A) | median delta best | mean delta feasible | mean delta duplicate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparisons:
        pair_lines.append(
            "| {comp} | {n} | {ab} | {tie} | {bb} | {md:.6f} | {med:.6f} | {mf:.6f} | {mdu:.6f} |".format(
                comp=row["comparison"],
                n=row["n"],
                ab=row["a_better"],
                tie=row["tie"],
                bb=row["b_better"],
                md=float(row["mean_delta_best_b_minus_a"]),
                med=float(row["median_delta_best_b_minus_a"]),
                mf=float(row["mean_delta_feasible_b_minus_a"]),
                mdu=float(row["mean_delta_duplicate_b_minus_a"]),
            )
        )

    def aggregate_block(data: list[dict[str, str]], key: str) -> list[str]:
        lines = [
            "| method | n | mean best | std best | median best | objective=-1 count | mean feasible | mean duplicate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in data:
            lines.append(
                "| {method} | {n} | {mean:.6f} | {std:.6f} | {median:.6f} | {success} | {feas:.6f} | {dup:.6f} |".format(
                    method=labels[row["group"]],
                    n=row["n"],
                    mean=float(row["mean_best_objective"]),
                    std=float(row["std_best_objective"]),
                    median=float(row["median_best_objective"]),
                    success=row["best_success_count"],
                    feas=float(row["mean_feasible_ratio"]),
                    dup=float(row["mean_duplicate_ratio"]),
                )
            )
        return lines

    dev_lines = aggregate_block(dev_aggregate, "dev")

    text = "\n".join(
        [
            "# Final and development compact tables",
            "",
            "## Final per-seed best objective (seeds 100-109)",
            "",
            *compact_lines,
            "",
            "## Final aggregate",
            "",
            *agg_lines,
            "",
            "## Final pairwise comparisons",
            "",
            *pair_lines,
            "",
            "## Development aggregate (seeds 42-46; separate)",
            "",
            *dev_lines,
            "",
            "Lower objective is better. Final and development are search-RNG repeats on the same f2 instance, not separate task instances.",
            "",
        ]
    )
    (OUT / "final_tables.md").write_text(text, encoding="utf-8")

    payload = {
        "final_per_seed": final,
        "final_aggregate": aggregate,
        "final_comparisons": comparisons,
        "development_per_seed": dev,
        "development_aggregate": dev_aggregate,
        "note": "Lower objective is better; final and development are search-RNG repeats on one f2 instance.",
    }
    (OUT / "final_tables.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(text)


if __name__ == "__main__":
    main()
