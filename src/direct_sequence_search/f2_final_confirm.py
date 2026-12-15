"""Final confirmation for the Ehrlich f2 three-method comparison.

Modes
-----
freeze    : write f2_final_config.json with the frozen methods, seeds, budget,
            and SHA-256 hashes of the implementation files.
selfcheck : verify the frozen config and code hashes without any f2 calls.
run       : run the 30 final runs (3 methods x seeds 100-109), skipping
            completed per-run checkpoints unless --force is given.
report    : assemble the final tables/figures/report from existing checkpoints
            without any f2 calls.

The final seeds are held-out search repetitions on the same fixed f2 instance
(random_seed=50494).  They are not 10 different task instances.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import f2_adaptive_es as adaptive
from f2_plateau_search import (
    ACTION_DIM,
    F2_CONFIG,
    NUM_STATES,
    VALID_ACTIONS,
    make_fn,
    pairing_epsilon_check,
    run_es,
    run_random,
    seq_to_str,
    write_csv,
)
from f2_adaptive_es_search import (
    GROUPS,
    HISTORY_FIELDS,
    SIGMA_FIELDS,
    SUMMARY_FIELDS,
    check_run,
    expected_sigma_batches,
    format_obj_value,
    frozen_config,
    history_rows,
    json_write,
    make_run,
    read_csv_rows,
    run_one,
    sha256,
    sigma_rows,
    summary_rows,
)


BASE = Path(__file__).resolve().parent
FINAL_SEEDS = list(range(100, 110))
BUDGET = 5000
TOL = 1e-12
CONFIG_PATH = BASE / "f2_final_config.json"
LEDGER_PATH = BASE / "f2_final_call_ledger.json"
REPAIR_PATH = BASE / "f2_final_repair_log.json"
CODE_FILES = [
    "f2_plateau_search.py",
    "f2_adaptive_es.py",
    "f2_adaptive_es_search.py",
    "f2_final_confirm.py",
]
GROUP_METHOD = {
    "random_sideways": adaptive.RANDOM_METHOD,
    "fixed_gaussian_es_sideways": adaptive.FIXED_GAUSSIAN_METHOD,
    "adaptive_diagonal_es_sideways": adaptive.ADAPTIVE_METHOD,
}
GROUP_ORDER = {group: index for index, group in enumerate(GROUPS)}
GROUP_LABEL = {
    "random_sideways": "random",
    "fixed_gaussian_es_sideways": "fixed Gaussian ES",
    "adaptive_diagonal_es_sideways": "adaptive diagonal ES",
}
PAIRS = [
    ("random_sideways", "fixed_gaussian_es_sideways"),
    ("random_sideways", "adaptive_diagonal_es_sideways"),
    ("fixed_gaussian_es_sideways", "adaptive_diagonal_es_sideways"),
]


# ---------------------------------------------------------------------------
# Hashing / config
# ---------------------------------------------------------------------------


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_hash(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hash_bytes(text.encode("utf-8"))


def current_code_hashes() -> dict[str, str]:
    return {name: sha256(BASE / name) for name in CODE_FILES}


def build_final_config() -> dict[str, Any]:
    base = frozen_config()
    payload: dict[str, Any] = {
        "experiment": "Ehrlich f2 final confirmation: random vs fixed Gaussian ES vs adaptive diagonal ES",
        "frozen": True,
        "scope": (
            "Held-out final confirmation on search seeds 100-109 with the fixed "
            "f2 instance random_seed=50494. No tuning on final results."
        ),
        "benchmark": "LLOME Ehrlich f2",
        "f2_config": F2_CONFIG,
        "instance_seed": F2_CONFIG["random_seed"],
        "seeds": FINAL_SEEDS,
        "groups": GROUPS,
        "methods": base["methods"],
        "shared": {**base["shared"], "budget_per_main_run": BUDGET},
        "budget_per_run": BUDGET,
        "runs": 3 * len(FINAL_SEEDS),
        "planned_real_calls": 3 * len(FINAL_SEEDS) * BUDGET,
        "seed_semantics": (
            "Seeds 100-109 are search-RNG repetitions on the same f2 instance; "
            "they are not 10 different task instances."
        ),
        "shared_initialization": (
            "Every method and seed receives the same initial_solution because "
            "Ehrlich.initial_solution resets its generator to random_seed=50494."
        ),
        "regret_definition": "regret = best_objective + 1.0; optimum objective = -1.0",
        "code_sha256": current_code_hashes(),
        "gradient_check": base["gradient_check"],
        "gradient_check_file_sha256": sha256(
            BASE / "f2_adaptive_es_gradient_checks_lowdim.json"
        ),
        "development_reference": {
            "seeds": [42, 43, 44, 45, 46],
            "summary_file": "f2_adaptive_es_summary.csv",
            "report": "f2_adaptive_es_report.md",
        },
        "versions": base["versions"],
        "notes": [
            "The development results on seeds 42-46 are shown separately.",
            "Reused development baseline calls are never added to executed calls.",
            "Final seeds were frozen before this confirmation run.",
        ],
    }
    payload["frozen_config_sha256"] = canonical_hash(payload)
    return payload


def load_frozen_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise SystemExit("missing f2_final_config.json; run --mode freeze first")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    stored = config.get("frozen_config_sha256")
    payload = {key: value for key, value in config.items() if key != "frozen_config_sha256"}
    if canonical_hash(payload) != stored:
        raise SystemExit("frozen final config hash mismatch")
    return config


def verify_frozen(config: dict[str, Any], allow_code_change: bool = False) -> None:
    if config["seeds"] != FINAL_SEEDS:
        raise SystemExit("final seeds changed")
    if config["budget_per_run"] != BUDGET:
        raise SystemExit("final budget changed")
    if config["runs"] != 3 * len(FINAL_SEEDS):
        raise SystemExit("final run count changed")
    if config["planned_real_calls"] != 3 * len(FINAL_SEEDS) * BUDGET:
        raise SystemExit("final call plan changed")
    if config["instance_seed"] != F2_CONFIG["random_seed"]:
        raise SystemExit("f2 instance seed changed")
    gradient = config["gradient_check"]["primary"]
    if gradient.get("status") != "passed" or not gradient.get("all_passed"):
        raise SystemExit("primary gradient check is not passed")
    current = current_code_hashes()
    if not allow_code_change and current != config["code_sha256"]:
        changed = {
            name: {"frozen": config["code_sha256"].get(name), "current": current.get(name)}
            for name in CODE_FILES
            if config["code_sha256"].get(name) != current.get(name)
        }
        raise SystemExit(f"code hash mismatch; refusing to run: {json.dumps(changed, indent=2)}")
    gradient_path = BASE / "f2_adaptive_es_gradient_checks_lowdim.json"
    if sha256(gradient_path) != config["gradient_check_file_sha256"]:
        raise SystemExit("gradient-check artifact changed after freezing")
    if current["f2_adaptive_es.py"] != gradient["estimator_source_sha256"]:
        raise SystemExit("adaptive estimator source does not match the gradient check")


# ---------------------------------------------------------------------------
# Checkpoint paths and validation
# ---------------------------------------------------------------------------


def run_prefix(seed: int, group: str) -> Path:
    return BASE / f"f2_final_seed{seed}_{group}"


def run_paths(seed: int, group: str, method: str) -> dict[str, Path]:
    prefix = run_prefix(seed, group)
    paths = {
        "summary": Path(str(prefix) + "_summary.csv"),
        "history": Path(str(prefix) + "_history.csv"),
        "meta": Path(str(prefix) + "_meta.json"),
    }
    if method == adaptive.ADAPTIVE_METHOD:
        paths["sigma"] = Path(str(prefix) + "_sigma_history.csv")
    return paths


def parse_obj_text(value: object) -> float:
    text = str(value).strip()
    if text == "inf":
        return math.inf
    if text == "-inf":
        return -math.inf
    return float(text)


def parse_bool_text(value: object) -> bool:
    return str(value).strip().lower() == "true"


def pairing_ok(history: list[dict[str, str]]) -> bool:
    roles: dict[int, list[tuple[int, str]]] = {}
    for row in history:
        if row["role"] in ("plus", "minus"):
            roles.setdefault(int(row["pair_id"]), []).append(
                (int(row["eval_index"]), row["role"])
            )
    ordered = all(
        [role for _, role in sorted(entries)] == ["plus", "minus"]
        for entries in roles.values()
    )
    plus = sum(1 for row in history if row["role"] == "plus")
    minus = sum(1 for row in history if row["role"] == "minus")
    return bool(ordered and plus == minus)


def validate_saved_checkpoint(
    seed: int,
    group: str,
    method: str,
    config: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    paths = run_paths(seed, group, method)
    required = ["summary", "history", "meta"]
    if method == adaptive.ADAPTIVE_METHOD:
        required.append("sigma")
    if not all(paths[key].exists() for key in required):
        return None, "missing checkpoint"

    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    if meta.get("frozen_config_sha256") != config["frozen_config_sha256"]:
        return None, "config hash mismatch"
    if meta.get("code_sha256") != config["code_sha256"]:
        return None, "code hash mismatch"
    if int(meta.get("budget", -1)) != BUDGET:
        return None, "budget mismatch"

    summary = read_csv_rows(paths["summary"])
    history = read_csv_rows(paths["history"])
    sigma = read_csv_rows(paths["sigma"]) if method == adaptive.ADAPTIVE_METHOD else []
    if len(summary) != 1 or len(history) != BUDGET:
        return None, "row count mismatch"
    row = summary[0]
    if (
        row["phase"] != "final"
        or int(row["seed"]) != seed
        or row["group"] != group
        or row["method"] != method
        or int(row["objective_calls"]) != BUDGET
        or int(row["budget"]) != BUDGET
    ):
        return None, "summary identity mismatch"

    first = history[0]
    last = history[-1]
    init_ok = (
        first["role"] == "init"
        and int(first["eval_index"]) == 1
        and int(first["action_index"]) == -1
        and int(first["seed"]) == seed
        and first["group"] == group
    )
    budget_ok = int(last["eval_index"]) == BUDGET
    reward_ok = all(
        (parse_bool_text(item["feasible"]) and abs(float(item["reward"]) + float(item["objective"])) <= 1e-9)
        or ((not parse_bool_text(item["feasible"])) and abs(float(item["reward"]) + 1.0) <= 1e-9)
        for item in history
    )
    best_monotone = all(
        float(item["best_objective_after"]) <= float(item["best_objective_before"]) + TOL
        for item in history
    )
    fixed_coords = all(
        int(item["action_index"]) < 0
        or (
            int(item["position"]) == int(item["action_index"]) // NUM_STATES
            and int(item["replacement"]) == int(item["action_index"]) % NUM_STATES
            and int(item["replacement"])
            != int(str(item["parent_before_seq"]).split()[int(item["position"])])
        )
        for item in history
    )
    es_like = method in (adaptive.FIXED_GAUSSIAN_METHOD, adaptive.ADAPTIVE_METHOD)
    pair_ok = pairing_ok(history) if es_like else True
    sigma_ok = True
    sigma_rows_ok = True
    if method == adaptive.ADAPTIVE_METHOD:
        sigma_rows_ok = len(sigma) == expected_sigma_batches(BUDGET)
        sigma_ok = all(
            0.5 - TOL
            <= float(item["sigma_after_min"])
            <= float(item["sigma_after_max"])
            <= 2.0 + TOL
            and 0.0 <= float(item["clip_fraction"]) <= 1.0
            for item in sigma
        )
    check = {
        "seed": seed,
        "group": group,
        "method": method,
        "source": "saved_checkpoint",
        "rows": len(history),
        "sigma_rows": len(sigma),
        "budget_ok": bool(budget_ok),
        "init_ok": bool(init_ok),
        "reward_rule_ok": bool(reward_ok),
        "best_monotone_ok": bool(best_monotone),
        "fixed_coordinate_ok": bool(fixed_coords),
        "pairing_ok": bool(pair_ok),
        "sigma_rows_ok": bool(sigma_rows_ok),
        "sigma_bounds_ok": bool(sigma_ok),
        "all_ok": bool(
            budget_ok
            and init_ok
            and reward_ok
            and best_monotone
            and fixed_coords
            and pair_ok
            and sigma_rows_ok
            and sigma_ok
        ),
    }
    if not check["all_ok"]:
        return None, "checkpoint validation failed"
    return {
        "summary": summary,
        "history": history,
        "sigma": sigma,
        "meta": meta,
        "check": check,
    }, ""


def write_run_checkpoints(run, config: dict[str, Any]) -> dict[str, Any]:
    seed = run.seed
    group = run.group
    method = run.method
    paths = run_paths(seed, group, method)
    summary = summary_rows([run], "final_new")
    history = history_rows([run], "final_new")
    sigma = sigma_rows([run]) if method == adaptive.ADAPTIVE_METHOD else []
    write_csv(paths["summary"], summary, SUMMARY_FIELDS)
    write_csv(paths["history"], history, HISTORY_FIELDS)
    if method == adaptive.ADAPTIVE_METHOD:
        write_csv(paths["sigma"], sigma, SIGMA_FIELDS)
    meta = {
        "seed": seed,
        "group": group,
        "method": method,
        "budget": run.budget,
        "objective_calls": run.calls,
        "elapsed_sec": run.elapsed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_config_sha256": config["frozen_config_sha256"],
        "code_sha256": config["code_sha256"],
        "check": check_run(run),
    }
    json_write(paths["meta"], meta)
    saved, reason = validate_saved_checkpoint(seed, group, method, config)
    if saved is None:
        raise AssertionError(f"checkpoint roundtrip failed for {seed}:{group}: {reason}")
    return saved


# ---------------------------------------------------------------------------
# Ledger / repair
# ---------------------------------------------------------------------------


def load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {"invocations": [], "total_new_calls": 0}


def save_ledger(ledger: dict[str, Any]) -> None:
    ledger["total_new_calls"] = sum(
        int(invocation["new_calls"]) for invocation in ledger["invocations"]
    )
    json_write(LEDGER_PATH, ledger)


def load_repairs() -> list[dict[str, Any]]:
    if REPAIR_PATH.exists():
        return json.loads(REPAIR_PATH.read_text(encoding="utf-8"))
    return []


def mode_repair(args: argparse.Namespace) -> None:
    """Refreeze after an intentional code fix and record why.

    Existing checkpoints carry the old code/config hash and are therefore
    invalidated; the next run reruns every affected run.
    """
    if not args.reason:
        raise SystemExit("--reason is required for repair")
    old = load_frozen_config()
    new = build_final_config()
    repairs = load_repairs()
    repairs.append(
        {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reason": args.reason,
            "previous_config_sha256": old["frozen_config_sha256"],
            "new_config_sha256": new["frozen_config_sha256"],
            "previous_code_sha256": old["code_sha256"],
            "new_code_sha256": new["code_sha256"],
        }
    )
    new["repairs"] = repairs
    new["frozen_config_sha256"] = canonical_hash(
        {key: value for key, value in new.items() if key != "frozen_config_sha256"}
    )
    json_write(CONFIG_PATH, new)
    json_write(REPAIR_PATH, repairs)
    print(f"refroze final config after repair: {args.reason}")
    print("all checkpoints with the old config/code hash will be rerun")


# ---------------------------------------------------------------------------
# Metrics / tables
# ---------------------------------------------------------------------------


def per_seed_metrics(summary: list[dict[str, str]], phase_label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in summary:
        best = parse_obj_text(item["best_objective"])
        regret = parse_obj_text(item["regret"])
        rows.append(
            {
                "phase": phase_label,
                "seed": int(item["seed"]),
                "group": item["group"],
                "method": item["method"],
                "best_objective": best,
                "regret": regret,
                "optimal_found": bool(abs(best + 1.0) <= 1e-12),
                "feasible_ratio": float(item["feasible_ratio"]),
                "duplicate_ratio": float(item["duplicate_ratio"]),
                "elapsed_sec": float(item["elapsed_sec"]),
                "objective_calls": int(item["objective_calls"]),
                "budget": int(item["budget"]),
                "run_source": item.get("run_source", ""),
            }
        )
    return rows


def aggregate_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    output = []
    for group in GROUPS:
        items = grouped.get(group, [])
        if not items:
            continue
        bests = [item["best_objective"] for item in items]
        regrets = [item["regret"] for item in items]
        feass = [item["feasible_ratio"] for item in items]
        dups = [item["duplicate_ratio"] for item in items]
        times = [item["elapsed_sec"] for item in items]
        output.append(
            {
                "group": group,
                "n": len(items),
                "mean_best_objective": statistics.mean(bests),
                "std_best_objective": statistics.stdev(bests) if len(bests) > 1 else 0.0,
                "median_best_objective": statistics.median(bests),
                "min_best_objective": min(bests),
                "max_best_objective": max(bests),
                "best_success_count": sum(1 for item in items if item["optimal_found"]),
                "mean_regret": statistics.mean(regrets),
                "std_regret": statistics.stdev(regrets) if len(regrets) > 1 else 0.0,
                "median_regret": statistics.median(regrets),
                "mean_feasible_ratio": statistics.mean(feass),
                "std_feasible_ratio": statistics.stdev(feass) if len(feass) > 1 else 0.0,
                "mean_duplicate_ratio": statistics.mean(dups),
                "std_duplicate_ratio": statistics.stdev(dups) if len(dups) > 1 else 0.0,
                "mean_elapsed_sec": statistics.mean(times),
                "std_elapsed_sec": statistics.stdev(times) if len(times) > 1 else 0.0,
            }
        )
    return output


def pairwise_metrics(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_key = {(row["seed"], row["group"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    per_seed: list[dict[str, Any]] = []
    for a, b in PAIRS:
        for seed in seeds:
            left = by_key.get((seed, a))
            right = by_key.get((seed, b))
            if left is None or right is None:
                continue
            delta = right["best_objective"] - left["best_objective"]
            if right["best_objective"] < left["best_objective"] - TOL:
                outcome = "b_better"
            elif left["best_objective"] < right["best_objective"] - TOL:
                outcome = "a_better"
            else:
                outcome = "tie"
            per_seed.append(
                {
                    "comparison": f"{a}_vs_{b}",
                    "seed": seed,
                    "a": a,
                    "b": b,
                    "a_best_objective": left["best_objective"],
                    "b_best_objective": right["best_objective"],
                    "delta_best_b_minus_a": delta,
                    "outcome": outcome,
                    "a_feasible_ratio": left["feasible_ratio"],
                    "b_feasible_ratio": right["feasible_ratio"],
                    "delta_feasible_b_minus_a": right["feasible_ratio"] - left["feasible_ratio"],
                    "a_duplicate_ratio": left["duplicate_ratio"],
                    "b_duplicate_ratio": right["duplicate_ratio"],
                    "delta_duplicate_b_minus_a": right["duplicate_ratio"] - left["duplicate_ratio"],
                }
            )
    aggregate: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_seed:
        grouped[row["comparison"]].append(row)
    for comparison in [f"{a}_vs_{b}" for a, b in PAIRS]:
        items = grouped.get(comparison, [])
        if not items:
            continue
        aggregate.append(
            {
                "comparison": comparison,
                "n": len(items),
                "a_better": sum(1 for item in items if item["outcome"] == "a_better"),
                "tie": sum(1 for item in items if item["outcome"] == "tie"),
                "b_better": sum(1 for item in items if item["outcome"] == "b_better"),
                "mean_delta_best_b_minus_a": statistics.mean(
                    item["delta_best_b_minus_a"] for item in items
                ),
                "median_delta_best_b_minus_a": statistics.median(
                    item["delta_best_b_minus_a"] for item in items
                ),
                "mean_delta_feasible_b_minus_a": statistics.mean(
                    item["delta_feasible_b_minus_a"] for item in items
                ),
                "mean_delta_duplicate_b_minus_a": statistics.mean(
                    item["delta_duplicate_b_minus_a"] for item in items
                ),
                "note": "negative delta_best means B has a better (lower) objective",
            }
        )
    return per_seed, aggregate


def write_field_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def best_curve(history: list[dict[str, str]], seed: int, group: str) -> tuple[list[int], list[float]]:
    rows = [
        row
        for row in history
        if int(row["seed"]) == seed and row["group"] == group
    ]
    rows.sort(key=lambda row: int(row["eval_index"]))
    return (
        [int(row["eval_index"]) for row in rows],
        [parse_obj_text(row["best_objective_after"]) + 1.0 for row in rows],
    )


def plot_final_regret(
    history: list[dict[str, str]],
    seeds: list[int],
    path: Path,
) -> None:
    colors = {
        "random_sideways": "#d95f02",
        "fixed_gaussian_es_sideways": "#1b9e77",
        "adaptive_diagonal_es_sideways": "#7570b3",
    }
    fig, axes = plt.subplots(2, 5, figsize=(20, 7.5), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    for ax, seed in zip(axes_flat, seeds):
        for group in GROUPS:
            xs, ys = best_curve(history, seed, group)
            ax.plot(xs, ys, color=colors[group], linewidth=1.1, label=GROUP_LABEL[group])
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("objective evaluations")
        ax.grid(alpha=0.25)
    for ax in axes_flat[len(seeds):]:
        ax.axis("off")
    axes_flat[0].set_ylabel("regret = best objective + 1")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("Final confirmation: f2 search repeats on the same instance (seed 50494)")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_final_regret_aggregate(
    history: list[dict[str, str]],
    seeds: list[int],
    path: Path,
) -> None:
    colors = {
        "random_sideways": "#d95f02",
        "fixed_gaussian_es_sideways": "#1b9e77",
        "adaptive_diagonal_es_sideways": "#7570b3",
    }
    grid = list(range(1, BUDGET + 1))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for group in GROUPS:
        curves = []
        for seed in seeds:
            xs, ys = best_curve(history, seed, group)
            mapping = dict(zip(xs, ys))
            curves.append([mapping.get(index, math.nan) for index in grid])
        array = np.asarray(curves, dtype=float)
        median = np.nanmedian(array, axis=0)
        lower = np.nanpercentile(array, 25, axis=0)
        upper = np.nanpercentile(array, 75, axis=0)
        ax.plot(grid, median, color=colors[group], linewidth=1.8, label=GROUP_LABEL[group])
        ax.fill_between(grid, lower, upper, color=colors[group], alpha=0.14, linewidth=0)
    ax.set_xlabel("objective evaluations")
    ax.set_ylabel("regret = best objective + 1")
    ax.set_title("Final confirmation: median and IQR across 10 search repeats")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_sigma(
    sigma: list[dict[str, str]],
    seeds: list[int],
    path: Path,
) -> None:
    grid = sorted({int(row["batch_id"]) for row in sigma})
    curves = []
    for seed in seeds:
        by_batch = {
            int(row["batch_id"]): float(row["sigma_after_mean"])
            for row in sigma
            if int(row["seed"]) == seed
        }
        curves.append([by_batch.get(batch, math.nan) for batch in grid])
    array = np.asarray(curves, dtype=float)
    median = np.nanmedian(array, axis=0)
    lower = np.nanpercentile(array, 25, axis=0)
    upper = np.nanpercentile(array, 75, axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(grid, median, color="#7570b3", linewidth=1.8, label="adaptive sigma mean (median)")
    ax.fill_between(grid, lower, upper, color="#7570b3", alpha=0.16, linewidth=0, label="IQR")
    ax.axhline(1.0, color="#444444", linewidth=0.8, linestyle=":")
    ax.set_xlabel("batch id")
    ax.set_ylabel("mean sigma across coordinates")
    ax.set_title("Final confirmation: adaptive diagonal sigma trajectory")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_dev_vs_final(
    dev_aggregate: list[dict[str, Any]],
    final_aggregate: list[dict[str, Any]],
    path: Path,
) -> None:
    final_by_group = {row["group"]: row for row in final_aggregate}
    x = np.arange(len(GROUPS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    dev_means = [next(row for row in dev_aggregate if row["group"] == group)["mean_regret"] for group in GROUPS]
    dev_std = [next(row for row in dev_aggregate if row["group"] == group)["std_regret"] for group in GROUPS]
    fin_means = [final_by_group[group]["mean_regret"] for group in GROUPS]
    fin_std = [final_by_group[group]["std_regret"] for group in GROUPS]
    ax.bar(x - width / 2, dev_means, width, yerr=dev_std, capsize=3, label="development (42-46)", color="#999999")
    ax.bar(x + width / 2, fin_means, width, yerr=fin_std, capsize=3, label="final (100-109)", color="#7570b3")
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL[group] for group in GROUPS], rotation=12)
    ax.set_ylabel("mean regret (lower is better)")
    ax.set_title("Development vs final confirmation")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Assemble / report
# ---------------------------------------------------------------------------


def assemble(config: dict[str, Any], results: dict[tuple[int, str], dict[str, Any]], ledger: dict[str, Any]) -> dict[str, Any]:
    missing = [
        (seed, group)
        for seed in FINAL_SEEDS
        for group in GROUPS
        if (seed, group) not in results
    ]
    if missing:
        raise SystemExit(f"missing final runs: {missing}")

    history: list[dict[str, str]] = []
    summary: list[dict[str, str]] = []
    sigma: list[dict[str, str]] = []
    checks: dict[str, Any] = {}
    init_by_seed: dict[int, list[str]] = defaultdict(list)
    for seed in FINAL_SEEDS:
        for group in GROUPS:
            item = results[(seed, group)]
            history.extend(item["history"])
            summary.extend(item["summary"])
            sigma.extend(item["sigma"])
            checks[f"{seed}:{group}"] = item["check"]
            init_by_seed[seed].append(item["history"][0]["candidate_seq"])

    write_csv(BASE / "f2_final_history.csv", history, HISTORY_FIELDS)
    write_csv(BASE / "f2_final_summary.csv", summary, SUMMARY_FIELDS)
    write_csv(BASE / "f2_final_sigma_history.csv", sigma, SIGMA_FIELDS)

    same_init_per_seed = all(
        len(sequences) == len(GROUPS) and len(set(sequences)) == 1
        for sequences in init_by_seed.values()
    )
    unique_init_sequences = len(
        {sequence for sequences in init_by_seed.values() for sequence in sequences}
    )
    errors: list[str] = []
    if not same_init_per_seed:
        errors.append("methods within a seed do not share the same initial sequence")
    if len(history) != 3 * len(FINAL_SEEDS) * BUDGET:
        errors.append("final history row count mismatch")
    if not all(item["all_ok"] for item in checks.values()):
        errors.append("one or more final run checks failed")

    validation = {
        "all_passed": not errors,
        "errors": errors,
        "runs_checked": len(checks),
        "seeds": FINAL_SEEDS,
        "groups": GROUPS,
        "budget_per_run": BUDGET,
        "total_rows": len(history),
        "same_initialization_per_seed": same_init_per_seed,
        "unique_init_sequences": unique_init_sequences,
        "init_sequences_by_seed": {str(seed): sequences for seed, sequences in init_by_seed.items()},
        "run_checks": checks,
        "frozen_config_sha256": config["frozen_config_sha256"],
        "code_sha256": config["code_sha256"],
        "ledger_total_new_calls": int(ledger["total_new_calls"]),
        "seed_semantics": config["seed_semantics"],
    }
    json_write(BASE / "f2_final_validation.json", validation)

    final_rows = per_seed_metrics(summary, "final")
    final_aggregate = aggregate_metrics(final_rows)
    final_comparisons, final_comparison_aggregate = pairwise_metrics(final_rows)
    write_field_rows(
        BASE / "f2_final_per_seed.csv",
        final_rows,
        [
            "phase", "seed", "group", "method", "best_objective", "regret",
            "optimal_found", "feasible_ratio", "duplicate_ratio", "elapsed_sec",
            "objective_calls", "budget", "run_source",
        ],
    )
    write_field_rows(
        BASE / "f2_final_aggregate.csv",
        final_aggregate,
        list(final_aggregate[0].keys()),
    )
    write_field_rows(
        BASE / "f2_final_comparisons.csv",
        final_comparisons,
        list(final_comparisons[0].keys()),
    )
    write_field_rows(
        BASE / "f2_final_comparisons_aggregate.csv",
        final_comparison_aggregate,
        list(final_comparison_aggregate[0].keys()),
    )

    dev_summary = read_csv_rows(BASE / "f2_adaptive_es_summary.csv")
    dev_rows = per_seed_metrics(dev_summary, "development")
    dev_aggregate = aggregate_metrics(dev_rows)
    dev_comparisons, dev_comparison_aggregate = pairwise_metrics(dev_rows)
    write_field_rows(
        BASE / "f2_dev_per_seed.csv",
        dev_rows,
        [
            "phase", "seed", "group", "method", "best_objective", "regret",
            "optimal_found", "feasible_ratio", "duplicate_ratio", "elapsed_sec",
            "objective_calls", "budget", "run_source",
        ],
    )
    write_field_rows(
        BASE / "f2_dev_aggregate.csv",
        dev_aggregate,
        list(dev_aggregate[0].keys()),
    )
    write_field_rows(
        BASE / "f2_dev_comparisons.csv",
        dev_comparisons,
        list(dev_comparisons[0].keys()),
    )
    write_field_rows(
        BASE / "f2_dev_comparisons_aggregate.csv",
        dev_comparison_aggregate,
        list(dev_comparison_aggregate[0].keys()),
    )

    vs_rows = []
    for phase, aggregate in (("development", dev_aggregate), ("final", final_aggregate)):
        for row in aggregate:
            vs_rows.append(
                {
                    "phase": phase,
                    "group": row["group"],
                    "n": row["n"],
                    "mean_best_objective": row["mean_best_objective"],
                    "std_best_objective": row["std_best_objective"],
                    "median_best_objective": row["median_best_objective"],
                    "best_success_count": row["best_success_count"],
                    "mean_regret": row["mean_regret"],
                    "std_regret": row["std_regret"],
                    "median_regret": row["median_regret"],
                    "mean_feasible_ratio": row["mean_feasible_ratio"],
                    "mean_duplicate_ratio": row["mean_duplicate_ratio"],
                    "mean_elapsed_sec": row["mean_elapsed_sec"],
                }
            )
    write_field_rows(
        BASE / "f2_dev_vs_final_aggregate.csv",
        vs_rows,
        list(vs_rows[0].keys()),
    )

    plot_final_regret(history, FINAL_SEEDS, BASE / "f2_final_regret.png")
    plot_final_regret_aggregate(history, FINAL_SEEDS, BASE / "f2_final_regret_aggregate.png")
    plot_sigma(sigma, FINAL_SEEDS, BASE / "f2_final_sigma_trajectory.png")
    plot_dev_vs_final(dev_aggregate, final_aggregate, BASE / "f2_dev_vs_final.png")

    dev_account = json.loads((BASE / "f2_adaptive_es_call_account.json").read_text(encoding="utf-8"))
    dev_calls = dev_account["real_f2_calls"]
    final_actual = int(ledger["total_new_calls"])
    dev_actual = int(dev_calls["cumulative_new_real_calls_all_rounds"])
    reused = int(dev_calls["reused_random_and_fixed_main"])
    cum_actual = dev_actual + final_actual
    account = {
        "final_confirmation": {
            "seeds": FINAL_SEEDS,
            "runs": 3 * len(FINAL_SEEDS),
            "planned_real_calls": 3 * len(FINAL_SEEDS) * BUDGET,
            "actual_new_calls": final_actual,
            "reused_results": 0,
            "ledger_invocations": len(ledger["invocations"]),
            "ledger": ledger["invocations"],
        },
        "development": {
            "authoritative_round_new_calls": int(dev_calls["new_this_round_total"]),
            "earlier_equivalent_round_new_calls": int(dev_calls["earlier_equivalent_round_real_calls"]),
            "cumulative_actual_new_calls": dev_actual,
            "reused_results_not_executed": reused,
        },
        "cumulative": {
            "actual_new_calls_executed": cum_actual,
            "reused_results_not_executed": reused,
            "represented_total": cum_actual + reused,
            "reuse_rule": "reused results are never added to actual_new_calls_executed",
        },
        "seed_semantics": config["seed_semantics"],
    }
    json_write(BASE / "f2_final_call_account.json", account)

    write_final_report(
        config=config,
        validation=validation,
        final_rows=final_rows,
        final_aggregate=final_aggregate,
        final_comparison_aggregate=final_comparison_aggregate,
        dev_rows=dev_rows,
        dev_aggregate=dev_aggregate,
        dev_comparison_aggregate=dev_comparison_aggregate,
        account=account,
        ledger=ledger,
    )
    return validation


def md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def fmt(value: float, digits: int = 6) -> str:
    if not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}"


def write_final_report(
    *,
    config: dict[str, Any],
    validation: dict[str, Any],
    final_rows: list[dict[str, Any]],
    final_aggregate: list[dict[str, Any]],
    final_comparison_aggregate: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    dev_aggregate: list[dict[str, Any]],
    dev_comparison_aggregate: list[dict[str, Any]],
    account: dict[str, Any],
    ledger: dict[str, Any],
) -> None:
    lines: list[str] = [
        "# Ehrlich f2：最终确认（seeds 100–109）",
        "",
        "## 0. 范围与实例说明",
        "",
        "- f2 实例固定为 `random_seed=50494`；最终 seeds 100–109 是**同一实例上的搜索重复**，不是 10 个任务实例。",
        "- 三方法在每个 seed 上共享同一初始化；实际上 `Ehrlich.initial_solution` 会把生成器重置到 50494，因此 30 个 run 的初始化序列也完全相同。",
        "- 每方法每 seed 严格 5000 次真实 f2 评分，含初始化和重复候选；30 个 run 合计 150000 次。",
        "- 最优 objective 为 `-1.0`；`regret = best_objective + 1.0`，最优时 regret 为 0。",
        "- 最终运行使用已冻结配置和代码哈希；未根据最终结果调参。",
        "",
        "## 1. 冻结配置与完整性",
        "",
        f"- 冻结配置：`f2_final_config.json`（config SHA256 `{config['frozen_config_sha256']}`）。",
        f"- f2 配置：`{json.dumps(config['f2_config'], ensure_ascii=False)}`。",
        f"- 预算：每 run `{BUDGET}`，30 runs，计划 `{config['planned_real_calls']}` 次真实评分。",
        f"- 主梯度检查：`{config['gradient_check']['primary']['file']}`，状态 `{config['gradient_check']['primary']['status']}`。",
        "- 代码哈希：",
        "",
    ]
    lines.extend(
        md_table(
            ["file", "sha256"],
            [[name, digest] for name, digest in config["code_sha256"].items()],
        )
    )
    lines.extend(
        [
            "",
            f"- 机械校验：`all_passed={validation['all_passed']}`；每 seed 三方法共享初始化：`{validation['same_initialization_per_seed']}`；不同初始化序列数：`{validation['unique_init_sequences']}`。",
            f"- 本轮新调用：`{ledger['total_new_calls']}`；调用账本 invocations：`{len(ledger['invocations'])}`。",
            "",
            "## 2. 最终确认：每 seed 结果",
            "",
            "每行对应一个 run；`optimal` 表示 best objective 是否达到 -1.0。",
            "",
        ]
    )
    lines.extend(
        md_table(
            ["seed", "method", "best objective", "regret", "optimal", "feasible", "duplicate", "elapsed s"],
            [
                [
                    str(row["seed"]),
                    GROUP_LABEL[row["group"]],
                    fmt(row["best_objective"]),
                    fmt(row["regret"]),
                    "yes" if row["optimal_found"] else "no",
                    fmt(row["feasible_ratio"], 4),
                    fmt(row["duplicate_ratio"], 4),
                    fmt(row["elapsed_sec"], 2),
                ]
                for row in final_rows
            ],
        )
    )
    lines.extend(["", "## 3. 最终确认：汇总（10 个搜索重复）", ""])
    lines.extend(
        md_table(
            ["method", "n", "mean best", "std best", "median best", "best success", "mean regret", "std regret", "median regret", "mean feasible", "mean duplicate", "mean elapsed s"],
            [
                [
                    GROUP_LABEL[row["group"]],
                    str(row["n"]),
                    fmt(row["mean_best_objective"]),
                    fmt(row["std_best_objective"]),
                    fmt(row["median_best_objective"]),
                    str(row["best_success_count"]),
                    fmt(row["mean_regret"]),
                    fmt(row["std_regret"]),
                    fmt(row["median_regret"]),
                    fmt(row["mean_feasible_ratio"], 4),
                    fmt(row["mean_duplicate_ratio"], 4),
                    fmt(row["mean_elapsed_sec"], 2),
                ]
                for row in final_aggregate
            ],
        )
    )
    lines.extend(
        [
            "",
            "`best success` = 在该方法的 10 个搜索重复中，best objective 达到 -1.0 的次数。",
            "",
            "## 4. 最终确认：三方法逐对比较",
            "",
            "`B 胜/平/负` 以 B 的 objective 更低为胜；`mean delta` 为 `B - A`，负值表示 B 更好。",
            "",
        ]
    )
    lines.extend(
        md_table(
            ["comparison (A vs B)", "n", "A better", "tie", "B better", "mean delta best (B-A)", "median delta best", "mean delta feasible", "mean delta duplicate"],
            [
                [
                    row["comparison"],
                    str(row["n"]),
                    str(row["a_better"]),
                    str(row["tie"]),
                    str(row["b_better"]),
                    fmt(row["mean_delta_best_b_minus_a"]),
                    fmt(row["median_delta_best_b_minus_a"]),
                    fmt(row["mean_delta_feasible_b_minus_a"], 4),
                    fmt(row["mean_delta_duplicate_b_minus_a"], 4),
                ]
                for row in final_comparison_aggregate
            ],
        )
    )
    lines.extend(
        [
            "",
            "## 5. 开发结果（seeds 42–46，单独展示）",
            "",
            "开发结果来自 `f2_adaptive_es_summary.csv`，与最终结果分开；未把复用结果再次计入执行调用。",
            "",
        ]
    )
    lines.extend(
        md_table(
            ["method", "n", "mean best", "std best", "median best", "best success", "mean regret", "mean feasible", "mean duplicate", "mean elapsed s"],
            [
                [
                    GROUP_LABEL[row["group"]],
                    str(row["n"]),
                    fmt(row["mean_best_objective"]),
                    fmt(row["std_best_objective"]),
                    fmt(row["median_best_objective"]),
                    str(row["best_success_count"]),
                    fmt(row["mean_regret"]),
                    fmt(row["mean_feasible_ratio"], 4),
                    fmt(row["mean_duplicate_ratio"], 4),
                    fmt(row["mean_elapsed_sec"], 2),
                ]
                for row in dev_aggregate
            ],
        )
    )
    lines.extend(["", "开发集逐对比较：", ""])
    lines.extend(
        md_table(
            ["comparison (A vs B)", "n", "A better", "tie", "B better", "mean delta best (B-A)"],
            [
                [
                    row["comparison"],
                    str(row["n"]),
                    str(row["a_better"]),
                    str(row["tie"]),
                    str(row["b_better"]),
                    fmt(row["mean_delta_best_b_minus_a"]),
                ]
                for row in dev_comparison_aggregate
            ],
        )
    )
    lines.extend(
        [
            "",
            "## 6. 图与文件",
            "",
            "| 图/表 | 文件 | 配置/范围 |",
            "|---|---|---|",
            "| 最终 per-run 指标 | `f2_final_per_seed.csv` | `f2_final_config.json`，seeds 100–109 |",
            "| 最终汇总 | `f2_final_aggregate.csv` | 同上 |",
            "| 最终逐对比较 | `f2_final_comparisons.csv`、`f2_final_comparisons_aggregate.csv` | 同上 |",
            "| 最终 regret 曲线（每 seed） | `f2_final_regret.png` | 同上 |",
            "| 最终 regret 中位数/IQR | `f2_final_regret_aggregate.png` | 同上 |",
            "| 最终 sigma 轨迹 | `f2_final_sigma_trajectory.png` | 自适应方法，`f2_final_config.json` |",
            "| 开发 vs 最终 | `f2_dev_vs_final.png`、`f2_dev_vs_final_aggregate.csv` | 开发 seeds 42–46 vs 最终 100–109 |",
            "| 开发逐对比较 | `f2_dev_comparisons.csv`、`f2_dev_comparisons_aggregate.csv` | `f2_adaptive_es_summary.csv` |",
            "| 校验 | `f2_final_validation.json` | 最终 30 个 run |",
            "| 调用账目 | `f2_final_call_account.json`、`f2_final_call_ledger.json` | 最终 + 开发 |",
            "",
            "## 7. 真实评分账目",
            "",
        ]
    )
    lines.extend(
        md_table(
            ["item", "real f2 calls"],
            [
                ["最终确认：计划", str(account["final_confirmation"]["planned_real_calls"])],
                ["最终确认：实际新增执行", str(account["final_confirmation"]["actual_new_calls"])],
                ["最终确认：复用结果", str(account["final_confirmation"]["reused_results"])],
                ["开发：权威一轮新调用", str(account["development"]["authoritative_round_new_calls"])],
                ["开发：门槛前等价一轮新调用", str(account["development"]["earlier_equivalent_round_new_calls"])],
                ["开发：累计实际新调用", str(account["development"]["cumulative_actual_new_calls"])],
                ["开发：复用结果（未执行）", str(account["development"]["reused_results_not_executed"])],
                ["累计实际新增执行", str(account["cumulative"]["actual_new_calls_executed"])],
                ["累计复用结果（不计入执行）", str(account["cumulative"]["reused_results_not_executed"])],
                ["累计代表总调用", str(account["cumulative"]["represented_total"])],
            ],
        )
    )
    lines.extend(
        [
            "",
            "复用结果只作为已代表的历史结果展示，**不会再次加入累计实际执行调用**。",
            "",
            "## 8. 备注与限制",
            "",
            "- 最终 seeds 100–109 是同一 f2 实例上的搜索重复，不能把 10 个 seed 解释为 10 个任务实例；统计不确定性只覆盖搜索随机性。",
            "- 所有方法使用相同初始化序列和相同 5000 次预算；初始化序列由固定的 f2 实例决定。",
            "- 开发结果与最终结果分开报告；最终结果未用于调参。",
            "- 自适应方法只学习逐坐标 `log_sigma`，初始 `theta=0`、`sigma=1`，裁剪区间 `[0.5, 2.0]`。",
            "",
        ]
    )
    (BASE / "f2_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def mode_freeze() -> None:
    config = build_final_config()
    json_write(CONFIG_PATH, config)
    print(f"wrote {CONFIG_PATH.name}")
    print(f"config_sha256={config['frozen_config_sha256']}")
    for name, digest in config["code_sha256"].items():
        print(f"  {name}: {digest}")


def mode_selfcheck() -> None:
    config = load_frozen_config()
    verify_frozen(config)
    fn = make_fn()
    optimal_property = getattr(fn, "optimal_value_property", None)
    epsilon = pairing_epsilon_check()
    epsilon_ok = bool(
        epsilon.get("all_pairs_same_epsilon")
        and epsilon.get("all_pairs_sum_zero")
    )
    payload = {
        "config_sha256": config["frozen_config_sha256"],
        "code_sha256": config["code_sha256"],
        "gradient_check_primary_status": config["gradient_check"]["primary"]["status"],
        "f2_config": config["f2_config"],
        "instance_seed": config["instance_seed"],
        "optimal_value_property_attr": optimal_property,
        "expected_optimal_objective": -1.0,
        "expected_optimal_source": "f2_smoke_test_output_seed50494.json optimal_value_property",
        "pairing_epsilon_check": epsilon,
        "planned_runs": config["runs"],
        "planned_real_calls": config["planned_real_calls"],
        "all_passed": bool(
            epsilon_ok
            and config["gradient_check"]["primary"]["status"] == "passed"
        ),
    }
    json_write(BASE / "f2_final_selfcheck.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def mode_run(args: argparse.Namespace) -> None:
    config = load_frozen_config()
    verify_frozen(config, allow_code_change=args.allow_code_change)
    ledger = load_ledger()
    started = time.perf_counter()
    results: dict[tuple[int, str], dict[str, Any]] = {}
    new_runs: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    rerun_reasons: list[dict[str, Any]] = []
    fn = None

    for seed in FINAL_SEEDS:
        for group in GROUPS:
            method = GROUP_METHOD[group]
            saved, reason = validate_saved_checkpoint(seed, group, method, config)
            if saved is not None and not args.force:
                results[(seed, group)] = saved
                skipped.append({"seed": seed, "group": group})
                continue
            if args.force:
                reason = "force"
            if fn is None:
                fn = make_fn()
            run = run_one(fn, phase="final", seed=seed, method=method, budget=BUDGET)
            if run.calls != BUDGET:
                raise AssertionError("final budget mismatch")
            results[(seed, group)] = write_run_checkpoints(run, config)
            new_runs.append({"seed": seed, "group": group, "calls": BUDGET})
            if reason and reason != "missing checkpoint":
                rerun_reasons.append({"seed": seed, "group": group, "reason": reason})
            print(
                f"{seed}:{group} best={format_obj_value(run.best_objective)} "
                f"feas={run.feasible_calls / run.calls:.4f} "
                f"dup={run.duplicate_calls / run.calls:.4f} "
                f"elapsed={run.elapsed:.2f}s"
            )

    if new_runs:
        ledger["invocations"].append(
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "new_calls": len(new_runs) * BUDGET,
                "runs": new_runs,
                "rerun_reasons": rerun_reasons,
            }
        )
        save_ledger(ledger)
    else:
        save_ledger(ledger)

    validation = assemble(config, results, ledger)
    elapsed = time.perf_counter() - started
    print(
        f"final runs={len(results)} skipped={len(skipped)} new={len(new_runs)} "
        f"new_calls={len(new_runs) * BUDGET} elapsed={elapsed:.1f}s "
        f"all_passed={validation['all_passed']}"
    )
    if not validation["all_passed"]:
        raise SystemExit("final validation failed; see f2_final_validation.json")


def mode_report() -> None:
    config = load_frozen_config()
    verify_frozen(config)
    ledger = load_ledger()
    results: dict[tuple[int, str], dict[str, Any]] = {}
    for seed in FINAL_SEEDS:
        for group in GROUPS:
            method = GROUP_METHOD[group]
            saved, reason = validate_saved_checkpoint(seed, group, method, config)
            if saved is None:
                raise SystemExit(f"missing/invalid checkpoint {seed}:{group}: {reason}")
            results[(seed, group)] = saved
    validation = assemble(config, results, ledger)
    print(f"report assembled; all_passed={validation['all_passed']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["freeze", "selfcheck", "run", "report", "repair"], required=True)
    parser.add_argument("--force", action="store_true", help="rerun every final run")
    parser.add_argument(
        "--allow-code-change",
        action="store_true",
        help="bypass the code-hash gate; existing checkpoints will be rerun",
    )
    parser.add_argument("--reason", default="", help="reason for --mode repair")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "freeze":
        mode_freeze()
    elif args.mode == "selfcheck":
        mode_selfcheck()
    elif args.mode == "run":
        mode_run(args)
    elif args.mode == "report":
        mode_report()
    elif args.mode == "repair":
        mode_repair(args)
    else:
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
