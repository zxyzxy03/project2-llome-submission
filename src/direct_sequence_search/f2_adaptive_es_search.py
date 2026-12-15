"""Run the adaptive diagonal Gaussian ES checks and development experiment.

Modes
-----
freeze : write the frozen development/final-confirmation configuration
pilot  : 200-call f2 check for random, fixed Gaussian, and adaptive diagonal
main   : 5000-call adaptive-diagonal development runs on seeds 42-46

The fixed Gaussian and random main-run results are reused from the saved
f2_plateau_search main experiment only after the pilot replay and configuration
audit pass.  No final-confirmation seeds are run here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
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
    Record,
    Run,
    evaluate_run,
    make_fn,
    rows_for_runs,
    run_es,
    run_random,
    seq_to_str,
    write_csv,
)


BASE = Path(__file__).resolve().parent
DEV_SEEDS = [42, 43, 44, 45, 46]
FINAL_SEEDS = list(range(100, 110))
PILOT_SEED = 42
PILOT_BUDGET = 200
MAIN_BUDGET = 5000
PAIRS = 4
MEAN_LR = 0.05
SIGMA_INITIAL = 1.0
LOG_SIGMA_LR = 0.01
SIGMA_MIN = 0.5
SIGMA_MAX = 2.0
ACCEPTANCE = "sideways"

GROUPS = [
    "random_sideways",
    "fixed_gaussian_es_sideways",
    "adaptive_diagonal_es_sideways",
]

HISTORY_FIELDS = [
    "phase", "seed", "group", "method", "acceptance", "eval_index", "batch_id",
    "pair_id", "role", "action_index", "position", "replacement",
    "parent_before_seq", "candidate_seq", "objective", "feasible", "reward",
    "parent_objective_before", "best_objective_before", "best_objective_after",
    "accepted", "accepted_type", "duplicate", "masked_action_count",
    "valid_action_count", "parent_after_batch_seq", "best_sequence_after",
    "run_source",
]

BASE_SUMMARY_FIELDS = [
    "phase", "seed", "group", "method", "acceptance", "objective_calls", "budget",
    "initial_objective", "best_objective", "regret", "strict_improvements",
    "sideways_moves", "strictly_better_calls", "same_score_calls",
    "same_score_distinct_candidates", "last_improvement_eval", "feasible_calls",
    "feasible_ratio", "distinct_candidates", "duplicate_calls", "duplicate_ratio",
    "gradient_updates", "pair_plus_calls", "pair_minus_calls", "singleton_calls",
    "elapsed_sec", "best_sequence",
]

ADAPTIVE_SUMMARY_FIELDS = [
    "sigma_initial_mean", "sigma_final_mean", "sigma_final_min", "sigma_final_max",
    "sigma_final_std", "sigma_final_at_lower_fraction", "sigma_final_at_upper_fraction",
    "log_sigma_final_mean", "log_sigma_final_std", "log_sigma_final_norm",
    "theta_final_norm", "theta_gradient_norm_mean", "log_sigma_gradient_norm_mean",
    "clipped_coordinates_total", "clip_fraction_mean", "clip_fraction_max",
    "log_sigma_lr", "sigma_min", "sigma_max",
]

SUMMARY_FIELDS = BASE_SUMMARY_FIELDS + ADAPTIVE_SUMMARY_FIELDS + ["run_source"]

SIGMA_FIELDS = [
    "phase", "seed", "group", "method", "acceptance", "batch_id", "eval_start",
    "eval_end", "pairs", "singleton", "mean_lr", "log_sigma_lr",
    "sigma_min_bound", "sigma_max_bound", "sigma_before_mean", "sigma_before_min",
    "sigma_before_max", "sigma_before_std", "sigma_raw_mean", "sigma_raw_min",
    "sigma_raw_max", "sigma_raw_std", "sigma_after_mean", "sigma_after_min",
    "sigma_after_max", "sigma_after_std", "sigma_after_at_lower_fraction",
    "sigma_after_at_upper_fraction", "sigma_mean_change", "sigma_mean_abs_change",
    "theta_norm_before", "theta_norm_after", "log_sigma_norm_before",
    "log_sigma_norm_after", "theta_gradient_norm", "log_sigma_gradient_norm",
    "clipped_lower_coordinates", "clipped_upper_coordinates", "clipped_coordinates",
    "clip_fraction", "parent_objective_before", "parent_reward_baseline",
    "accepted_type", "parent_after_seq", "best_objective_after",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["freeze", "pilot", "main"], required=True)
    parser.add_argument("--pilot-budget", type=int, default=PILOT_BUDGET)
    parser.add_argument("--main-budget", type=int, default=MAIN_BUDGET)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEV_SEEDS)
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="skip seeds whose per-seed checkpoint files are complete",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="ignore existing per-seed checkpoints and rerun",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow a subset of the development seeds to replace the global outputs",
    )
    return parser.parse_args()


def json_write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_config() -> dict[str, Any]:
    gradient_check: dict[str, Any] = {
        "primary": {"status": "missing", "file": "f2_adaptive_es_gradient_checks_lowdim.json"},
        "high_dimensional_diagnostic": {
            "file": "f2_adaptive_es_gradient_checks.json",
            "role": "high_dimensional_variance_diagnostic",
        },
    }
    lowdim_path = BASE / "f2_adaptive_es_gradient_checks_lowdim.json"
    highdim_path = BASE / "f2_adaptive_es_gradient_checks.json"
    if lowdim_path.exists():
        low = json.loads(lowdim_path.read_text(encoding="utf-8"))
        gradient_check["primary"] = {
            "file": lowdim_path.name,
            "role": low["role"],
            "dim": low["dim"],
            "pairs_per_seed": low["pairs_per_seed"],
            "seeds": low["seeds"],
            "thresholds": low["thresholds"],
            "all_passed": bool(low["all_passed"]),
            "formula_audit_all_ok": bool(low["formula_audit_all_ok"]),
            "estimator": low["estimator"],
            "estimator_source_sha256": low["estimator_source_sha256"],
            "status": "passed" if low["all_passed"] else "failed",
        }
    if highdim_path.exists():
        high = json.loads(highdim_path.read_text(encoding="utf-8"))
        gradient_check["high_dimensional_diagnostic"] = {
            "file": highdim_path.name,
            "role": high.get("role", "high_dimensional_variance_diagnostic"),
            "dim": high.get("dim"),
            "pairs_per_seed": high.get("pairs_per_seed"),
            "thresholds": high.get("thresholds"),
            "all_passed": bool(high.get("all_passed")),
            "note": "retained; looser diagnostic thresholds only",
        }
    return {
        "experiment": "adaptive diagonal Gaussian ES vs random and fixed Gaussian ES",
        "frozen": True,
        "gradient_check": gradient_check,
        "benchmark": "LLOME Ehrlich f2",
        "f2_config": F2_CONFIG,
        "instance_seed_note": "50494 is the tracked f2 instance used by the prior plateau experiment.",
        "action_representation": {
            "dim": ACTION_DIM,
            "mapping": "action_index = position*32 + replacement",
            "masked_invalid": "replacement == parent[position]",
            "valid_actions": VALID_ACTIONS,
            "decode": "argmax over unmasked theta + sigma*epsilon",
            "theta_semantics": "fixed (position,replacement) coordinates retained across parent changes",
        },
        "groups": GROUPS,
        "methods": {
            "random_sideways": {
                "method": "random",
                "acceptance": "sideways",
                "rng": "random.Random(seed + 1000)",
            },
            "fixed_gaussian_es_sideways": {
                "method": "fixed_gaussian_es",
                "acceptance": "sideways",
                "theta_init": 0.0,
                "sigma": 1.0,
                "pairs": PAIRS,
                "mean_lr": MEAN_LR,
                "rng": "random.Random(seed)",
            },
            "adaptive_diagonal_es_sideways": {
                "method": "adaptive_diagonal_es",
                "acceptance": "sideways",
                "theta_init": 0.0,
                "sigma_init": 1.0,
                "log_sigma_init": 0.0,
                "pairs": PAIRS,
                "mean_lr": MEAN_LR,
                "log_sigma_lr": LOG_SIGMA_LR,
                "sigma_bounds": [SIGMA_MIN, SIGMA_MAX],
                "rng": "random.Random(seed)",
                "mean_gradient": "(r_plus-r_minus)*z/(2*sigma)",
                "log_sigma_gradient": "((r_plus+r_minus)/2-b)*(z*z-1)",
                "baseline_b": "known true reward of the batch parent",
                "update_order": "both gradients at pre-update parameters; one batch update",
                "clip": "sigma=exp(log_sigma); project sigma to [0.5,2.0]; log_sigma=log(clipped_sigma)",
            },
        },
        "shared": {
            "budget_per_main_run": MAIN_BUDGET,
            "pilot_budget": PILOT_BUDGET,
            "batch_size": 2 * PAIRS,
            "pairs": PAIRS,
            "acceptance": ACCEPTANCE,
            "accept_rng": "random.Random(seed + 20000)",
            "includes_initialization": True,
            "duplicates_counted": True,
            "infeasible_scored_and_counted": True,
            "infeasible_reward": -1.0,
            "initialization": "same initial_solution for every method and seed",
        },
        "development_seeds": DEV_SEEDS,
        "pilot_seed": PILOT_SEED,
        "final_confirmation": {
            "seeds": FINAL_SEEDS,
            "status": "not_run",
            "budget_per_run": MAIN_BUDGET,
            "runs": 3 * len(FINAL_SEEDS),
            "real_calls_if_run": 3 * len(FINAL_SEEDS) * MAIN_BUDGET,
            "note": "Frozen in advance; do not run in this experiment.",
        },
        "reuse_policy": {
            "random_sideways": "reuse saved f2_plateau main result only after exact config/pilot replay check",
            "fixed_gaussian_es_sideways": "reuse saved es_sideways f2_plateau main result under the same condition",
            "adaptive_diagonal_es_sideways": "new real f2 runs",
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }


def mode_freeze() -> None:
    path = BASE / "f2_adaptive_es_frozen_config.json"
    json_write(path, frozen_config())
    print(f"wrote {path.name}")


def make_run(
    fn,
    *,
    phase: str,
    seed: int,
    method: str,
    budget: int,
) -> Run:
    run_cls = adaptive.AdaptiveRun if method == adaptive.ADAPTIVE_METHOD else Run
    return run_cls(
        fn,
        phase=phase,
        seed=seed,
        method=method,
        acceptance=ACCEPTANCE,
        budget=budget,
        pairs=PAIRS,
        sigma=SIGMA_INITIAL,
        lr=MEAN_LR,
    )


def run_one(fn, *, phase: str, seed: int, method: str, budget: int) -> Run:
    run = make_run(fn, phase=phase, seed=seed, method=method, budget=budget)
    if method == adaptive.RANDOM_METHOD:
        run_random(run)
    elif method == adaptive.FIXED_GAUSSIAN_METHOD:
        run_es(run)
    elif method == adaptive.ADAPTIVE_METHOD:
        adaptive.run_adaptive_es(run)
    else:
        raise ValueError(method)
    if run.calls != budget:
        raise AssertionError("run budget mismatch")
    return run


def summary_rows(runs: Iterable[Run], run_source: str) -> list[dict[str, object]]:
    rows = []
    for run in runs:
        row = run.summary()
        row["run_source"] = run_source
        rows.append(row)
    return rows


def history_rows(runs: Iterable[Run], run_source: str) -> list[dict[str, object]]:
    rows = rows_for_runs(list(runs))
    for row in rows:
        row["run_source"] = run_source
    return rows


def sigma_rows(runs: Iterable[adaptive.AdaptiveRun]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run in runs:
        rows.extend(run.sigma_history)
    return rows


def pairing_check(rows: list[dict[str, object]]) -> dict[str, object]:
    pair_roles: dict[int, list[tuple[int, str]]] = {}
    for row in rows:
        if row["role"] in ("plus", "minus"):
            pair_roles.setdefault(int(row["pair_id"]), []).append(
                (int(row["eval_index"]), str(row["role"]))
            )
    ordered = all(
        [role for _, role in sorted(entries)] == ["plus", "minus"]
        for entries in pair_roles.values()
    )
    plus = sum(1 for row in rows if row["role"] == "plus")
    minus = sum(1 for row in rows if row["role"] == "minus")
    singleton = sum(1 for row in rows if row["role"] == "singleton")
    return {
        "plus_calls": plus,
        "minus_calls": minus,
        "singleton_calls": singleton,
        "plus_equals_minus": plus == minus,
        "plus_then_minus_every_pair": ordered,
        "pair_count": len(pair_roles),
    }


def check_run(run: Run) -> dict[str, object]:
    rows = history_rows([run], "check")
    pair = pairing_check(rows)
    adaptive_run = isinstance(run, adaptive.AdaptiveRun)
    sigma_ok = True
    clip_ok = True
    sigma_history_ok = True
    if adaptive_run:
        sigma_ok = bool(
            np.all(run.sigma_vec >= SIGMA_MIN - 1e-12)
            and np.all(run.sigma_vec <= SIGMA_MAX + 1e-12)
        )
        clip_mean = run.clip_fraction_sum / max(1, int(run.gradient_updates))
        clip_ok = bool(
            clip_mean >= 0.0
            and run.clip_fraction_max <= 1.0
            and run.clipped_coordinates_total >= 0
        )
        sigma_history_ok = bool(
            len(run.sigma_history)
            == len({row["batch_id"] for row in rows if row["role"] != "init"})
        )
        for item in run.sigma_history:
            if float(item["clip_fraction"]) < 0.0 or float(item["clip_fraction"]) > 1.0:
                sigma_history_ok = False
            if not (
                SIGMA_MIN - 1e-12
                <= float(item["sigma_after_min"])
                <= float(item["sigma_after_max"])
                <= SIGMA_MAX + 1e-12
            ):
                sigma_history_ok = False

    accepted = [row for row in rows if row["accepted_type"] in ("strict", "sideways")]
    acceptance_ok = all(
        row["accepted_type"] != "sideways"
        or (
            bool(row["feasible"])
            and abs(float(row["objective"]) - float(row["parent_objective_before"])) <= 1e-12
            and row["candidate_seq"] != row["parent_before_seq"]
        )
        for row in rows
        if row["accepted_type"] != ""
    )
    fixed_coords_ok = all(
        int(row["action_index"]) < 0
        or (
            int(row["position"]) == int(row["action_index"]) // NUM_STATES
            and int(row["replacement"]) == int(row["action_index"]) % NUM_STATES
            and int(row["replacement"]) != int(str(row["parent_before_seq"]).split()[int(row["position"])])
        )
        for row in rows
    )
    reward_ok = all(
        (bool(row["feasible"]) and abs(float(row["reward"]) + float(row["objective"])) <= 1e-9)
        or ((not bool(row["feasible"])) and abs(float(row["reward"]) + 1.0) <= 1e-9)
        for row in rows
    )
    best_monotone = all(
        float(row["best_objective_after"]) <= float(row["best_objective_before"]) + 1e-12
        for row in rows
    )
    init_ok = (
        bool(rows)
        and rows[0]["role"] == "init"
        and int(rows[0]["eval_index"]) == 1
        and int(rows[0]["action_index"]) == -1
    )
    es_like = run.method in (adaptive.FIXED_GAUSSIAN_METHOD, adaptive.ADAPTIVE_METHOD)
    result = {
        "seed": run.seed,
        "group": run.group,
        "method": run.method,
        "objective_calls": run.calls,
        "budget": run.budget,
        "budget_ok": run.calls == run.budget,
        "init_ok": init_ok,
        "fixed_coordinate_ok": fixed_coords_ok,
        "reward_rule_ok": reward_ok,
        "best_monotone_ok": best_monotone,
        "acceptance_ok": acceptance_ok,
        "pairing": pair if es_like else None,
        "pairing_ok": pair["plus_equals_minus"] and pair["plus_then_minus_every_pair"]
        if es_like
        else True,
        "sigma_bounds_ok": sigma_ok,
        "clip_record_ok": clip_ok,
        "sigma_history_ok": sigma_history_ok,
        "best_objective": run.best_objective,
        "feasible_ratio": run.feasible_calls / run.calls,
        "duplicate_ratio": run.duplicate_calls / run.calls,
        "accepted_count": len(accepted),
    }
    result["all_ok"] = all(
        bool(result[key])
        for key in (
            "budget_ok", "init_ok", "fixed_coordinate_ok", "reward_rule_ok",
            "best_monotone_ok", "acceptance_ok", "pairing_ok", "sigma_bounds_ok",
            "clip_record_ok", "sigma_history_ok",
        )
    )
    return result


def reuse_audit(old_config: dict[str, Any], pilot_runs: list[Run]) -> dict[str, Any]:
    old_summary_path = BASE / "f2_plateau_pilot_summary.csv"
    old_history_path = BASE / "f2_plateau_pilot_history.csv"
    with old_summary_path.open(newline="", encoding="utf-8") as handle:
        old_summary = {
            (int(row["seed"]), row["group"]): row
            for row in csv.DictReader(handle)
        }
    with old_history_path.open(newline="", encoding="utf-8") as handle:
        old_history = list(csv.DictReader(handle))
    old_init = {
        (int(row["seed"]), row["group"]): row["candidate_seq"]
        for row in old_history
        if row["role"] == "init"
    }
    pilot_by_group = {run.group: run for run in pilot_runs}
    random_pilot = pilot_by_group["random_sideways"]
    fixed_pilot = pilot_by_group["fixed_gaussian_es_sideways"]

    old_by_run: dict[tuple[int, str], list[dict[str, str]]] = {}
    for row in old_history:
        old_by_run.setdefault((int(row["seed"]), row["group"]), []).append(row)
    compare_fields = [
        "eval_index", "batch_id", "pair_id", "role", "action_index", "position",
        "replacement", "parent_before_seq", "candidate_seq", "objective",
        "feasible", "reward", "parent_objective_before", "best_objective_before",
        "best_objective_after", "accepted", "accepted_type", "duplicate",
        "masked_action_count", "valid_action_count", "parent_after_batch_seq",
        "best_sequence_after",
    ]

    def full_history_match(new: Run, old_group: str) -> dict[str, Any]:
        old_rows = sorted(
            old_by_run[(new.seed, old_group)], key=lambda row: int(row["eval_index"])
        )
        new_rows = history_rows([new], "check")
        new_rows = sorted(new_rows, key=lambda row: int(row["eval_index"]))
        if len(old_rows) != len(new_rows):
            return {"equal": False, "old_rows": len(old_rows), "new_rows": len(new_rows)}
        for index, (old, new) in enumerate(zip(old_rows, new_rows)):
            for field in compare_fields:
                if str(old[field]) != str(new[field]):
                    return {
                        "equal": False,
                        "first_difference_eval": index + 1,
                        "field": field,
                        "old": str(old[field]),
                        "new": str(new[field]),
                    }
        return {"equal": True, "rows": len(new_rows)}

    def exact_pilot_match(new: Run, old_group: str) -> dict[str, Any]:
        old = old_summary[(new.seed, old_group)]
        new_row = new.summary()
        checks = {
            "best_objective_equal": math.isclose(
                float(new_row["best_objective"]), float(old["best_objective"]), abs_tol=1e-12
            ),
            "feasible_ratio_equal": math.isclose(
                float(new_row["feasible_ratio"]), float(old["feasible_ratio"]), abs_tol=1e-12
            ),
            "duplicate_ratio_equal": math.isclose(
                float(new_row["duplicate_ratio"]), float(old["duplicate_ratio"]), abs_tol=1e-12
            ),
            "strict_improvements_equal": int(new_row["strict_improvements"])
            == int(old["strict_improvements"]),
            "sideways_moves_equal": int(new_row["sideways_moves"])
            == int(old["sideways_moves"]),
            "last_improvement_eval_equal": int(new_row["last_improvement_eval"])
            == int(old["last_improvement_eval"]),
            "initial_sequence_equal": old_init[(new.seed, old_group)]
            == seq_to_str(new.records[0].candidate),
        }
        return {
            "old_group": old_group,
            "new_group": new.group,
            "checks": checks,
            "all_equal": all(checks.values()),
        }

    config_checks = {
        "f2_config_equal": old_config.get("f2_config") == F2_CONFIG,
        "main_budget_equal": int(old_config.get("budget", {}).get("main", -1)) == MAIN_BUDGET,
        "batch_size_equal": int(old_config.get("batch_size", -1)) == 2 * PAIRS,
        "pairs_equal": int(old_config.get("es", {}).get("pairs", -1)) == PAIRS,
        "sigma_equal": math.isclose(
            float(old_config.get("es", {}).get("sigma", -1)), SIGMA_INITIAL, abs_tol=1e-12
        ),
        "mean_lr_equal": math.isclose(
            float(old_config.get("es", {}).get("lr", -1)), MEAN_LR, abs_tol=1e-12
        ),
        "dev_seeds_equal": old_config.get("seeds") == DEV_SEEDS,
        "accept_rng_equal": old_config.get("acceptance", {}).get("accept_rng")
        == "independent Random(seed+20000)",
    }
    random_match = exact_pilot_match(random_pilot, "random_sideways")
    fixed_match = exact_pilot_match(fixed_pilot, "es_sideways")
    random_history_match = full_history_match(random_pilot, "random_sideways")
    fixed_history_match = full_history_match(fixed_pilot, "es_sideways")
    source_hashes = {
        name: sha256(BASE / name)
        for name in (
            "f2_plateau_history.csv",
            "f2_plateau_summary.csv",
            "f2_plateau_config.json",
            "f2_plateau_pilot_history.csv",
            "f2_plateau_pilot_summary.csv",
        )
    }
    approved = bool(
        all(config_checks.values())
        and random_match["all_equal"]
        and fixed_match["all_equal"]
        and random_history_match["equal"]
        and fixed_history_match["equal"]
    )
    return {
        "approved": approved,
        "config_checks": config_checks,
        "pilot_replay_random_sideways": random_match,
        "pilot_replay_es_sideways": fixed_match,
        "full_pilot_history_random_sideways": random_history_match,
        "full_pilot_history_es_sideways": fixed_history_match,
        "reused_main_runs": {
            "random_sideways": "f2_plateau main seeds 42-46",
            "fixed_gaussian_es_sideways": "f2_plateau main es_sideways seeds 42-46",
        },
        "reused_main_real_calls": 2 * len(DEV_SEEDS) * MAIN_BUDGET,
        "source_sha256": source_hashes,
        "decision": "reuse" if approved else "new runs required",
    }


def write_plot(runs: list[Run], path: Path, title: str) -> None:
    phase = "pilot" if runs[0].phase == "pilot" else "main"
    seeds = sorted({run.seed for run in runs})
    group_order = [group for group in GROUPS if any(run.group == group for run in runs)]
    colors = {
        "random_sideways": "#d95f02",
        "fixed_gaussian_es_sideways": "#1b9e77",
        "adaptive_diagonal_es_sideways": "#7570b3",
    }
    fig, axes = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 4.0), sharey=True)
    if len(seeds) == 1:
        axes = [axes]
    for ax, seed in zip(axes, seeds):
        for group in group_order:
            run = next((r for r in runs if r.seed == seed and r.group == group), None)
            if run is None:
                continue
            ax.plot(
                [rec.eval_index for rec in run.records],
                [rec.best_objective_after + 1.0 for rec in run.records],
                label=group,
                color=colors[group],
                linewidth=1.2,
            )
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("objective evaluations")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("regret = best objective + 1")
    axes[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def require_gradient_gate() -> dict[str, Any]:
    path = BASE / "f2_adaptive_es_gradient_checks_lowdim.json"
    if not path.exists():
        raise SystemExit(
            "gradient gate: run f2_adaptive_es_gradient_check_lowdim.py before the pilot"
        )
    check = json.loads(path.read_text(encoding="utf-8"))
    if not check.get("all_passed"):
        raise SystemExit("gradient gate: primary 16-D gradient check did not pass")
    current = sha256(BASE / "f2_adaptive_es.py")
    if check.get("estimator_source_sha256") != current:
        raise SystemExit(
            "gradient gate: f2_adaptive_es.py changed after the gradient check"
        )
    return check


def mode_pilot(args: argparse.Namespace) -> None:
    gate = require_gradient_gate()
    fn = make_fn()
    started = time.perf_counter()
    runs = [
        run_one(fn, phase="pilot", seed=PILOT_SEED, method=adaptive.RANDOM_METHOD, budget=args.pilot_budget),
        run_one(fn, phase="pilot", seed=PILOT_SEED, method=adaptive.FIXED_GAUSSIAN_METHOD, budget=args.pilot_budget),
        run_one(fn, phase="pilot", seed=PILOT_SEED, method=adaptive.ADAPTIVE_METHOD, budget=args.pilot_budget),
    ]
    history = history_rows(runs, "new_pilot")
    sigma_history = sigma_rows([run for run in runs if isinstance(run, adaptive.AdaptiveRun)])
    summaries = summary_rows(runs, "new_pilot")
    write_csv(BASE / "f2_adaptive_es_pilot_history.csv", history, HISTORY_FIELDS)
    write_csv(BASE / "f2_adaptive_es_pilot_summary.csv", summaries, SUMMARY_FIELDS)
    write_csv(BASE / "f2_adaptive_es_pilot_sigma_history.csv", sigma_history, SIGMA_FIELDS)
    write_plot(
        runs,
        BASE / "f2_adaptive_es_pilot_regret.png",
        "f2 adaptive diagonal ES pilot (200 calls, instance seed 50494)",
    )

    checks = {run.group: check_run(run) for run in runs}
    init_sequences = {seq_to_str(run.records[0].candidate) for run in runs}
    run_checks_ok = all(item["all_ok"] for item in checks.values())
    same_init = len(init_sequences) == 1
    checks["same_initialization"] = same_init
    checks["gradient_gate"] = {
        "passed": bool(gate.get("all_passed")),
        "dim": gate.get("dim"),
        "thresholds": gate.get("thresholds"),
        "estimator_source_sha256": gate.get("estimator_source_sha256"),
    }
    checks["all_passed"] = bool(
        same_init and checks["gradient_gate"]["passed"] and run_checks_ok
    )
    if (BASE / "f2_plateau_pilot_summary.csv").exists():
        old_config = json.loads((BASE / "f2_plateau_config.json").read_text(encoding="utf-8"))
        checks["reuse_audit"] = reuse_audit(old_config, runs)
        json_write(
            BASE / "f2_adaptive_es_reuse_audit.json",
            {
                "experiment": "adaptive diagonal ES baseline reuse audit",
                **checks["reuse_audit"],
            },
        )
    json_write(BASE / "f2_adaptive_es_pilot_checks.json", checks)
    json_write(
        BASE / "f2_adaptive_es_pilot_config.json",
        {
            **frozen_config(),
            "actual_mode": "pilot",
            "pilot_seed": PILOT_SEED,
            "pilot_budget": args.pilot_budget,
            "new_real_calls": len(runs) * args.pilot_budget,
            "elapsed_sec": time.perf_counter() - started,
        },
    )
    print(f"pilot runs={len(runs)} calls={len(runs) * args.pilot_budget}")
    for run in runs:
        print(
            f"{run.group}: best={format_obj_value(run.best_objective)} "
            f"feas={run.feasible_calls / run.calls:.4f} dup={run.duplicate_calls / run.calls:.4f}"
        )
    print(f"all_passed={checks['all_passed']}")


def format_obj_value(value: float) -> str:
    if not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.10g}"


def seed_paths(seed: int) -> dict[str, Path]:
    return {
        "history": BASE / f"f2_adaptive_es_main_seed{seed}_history.csv",
        "summary": BASE / f"f2_adaptive_es_main_seed{seed}_summary.csv",
        "sigma": BASE / f"f2_adaptive_es_main_seed{seed}_sigma_history.csv",
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def expected_sigma_batches(budget: int) -> int:
    return (budget - 1 + 2 * PAIRS - 1) // (2 * PAIRS)


def load_completed_seed(seed: int, budget: int) -> dict[str, list[dict[str, str]]] | None:
    paths = seed_paths(seed)
    if not all(path.exists() for path in paths.values()):
        return None
    history = read_csv_rows(paths["history"])
    summary = read_csv_rows(paths["summary"])
    sigma = read_csv_rows(paths["sigma"])
    if len(history) != budget or len(summary) != 1:
        return None
    if len(sigma) != expected_sigma_batches(budget):
        return None
    if int(summary[0]["objective_calls"]) != budget or int(summary[0]["budget"]) != budget:
        return None
    if not history:
        return None
    if history[0]["role"] != "init" or int(history[0]["eval_index"]) != 1:
        return None
    if int(history[-1]["eval_index"]) != budget:
        return None
    return {"history": history, "summary": summary, "sigma": sigma}


def saved_seed_check(seed: int, budget: int) -> dict[str, object]:
    loaded = load_completed_seed(seed, budget)
    if loaded is None:
        return {"all_ok": False, "error": "incomplete per-seed checkpoint"}
    history = sorted(loaded["history"], key=lambda row: int(row["eval_index"]))
    summary = loaded["summary"][0]
    sigma = loaded["sigma"]

    def f(row: dict[str, str], key: str) -> float:
        return float(row[key])

    reward_ok = all(
        (
            row["feasible"].lower() == "true"
            and abs(f(row, "reward") + f(row, "objective")) <= 1e-9
        )
        or (
            row["feasible"].lower() == "false"
            and abs(f(row, "reward") + 1.0) <= 1e-9
        )
        for row in history
    )
    best_monotone = all(
        f(row, "best_objective_after") <= f(row, "best_objective_before") + 1e-12
        for row in history
    )
    fixed_coords_ok = all(
        int(row["action_index"]) < 0
        or (
            int(row["position"]) == int(row["action_index"]) // NUM_STATES
            and int(row["replacement"]) == int(row["action_index"]) % NUM_STATES
            and int(row["replacement"])
            != int(str(row["parent_before_seq"]).split()[int(row["position"])])
        )
        for row in history
    )
    pair_roles: dict[int, list[tuple[int, str]]] = {}
    for row in history:
        if row["role"] in ("plus", "minus"):
            pair_roles.setdefault(int(row["pair_id"]), []).append(
                (int(row["eval_index"]), row["role"])
            )
    pairing_ok = all(
        [role for _, role in sorted(entries)] == ["plus", "minus"]
        for entries in pair_roles.values()
    )
    plus = sum(1 for row in history if row["role"] == "plus")
    minus = sum(1 for row in history if row["role"] == "minus")
    pairing_ok = pairing_ok and plus == minus
    sigma_ok = all(
        SIGMA_MIN - 1e-12
        <= f(row, "sigma_after_min")
        <= f(row, "sigma_after_max")
        <= SIGMA_MAX + 1e-12
        and 0.0 <= f(row, "clip_fraction") <= 1.0
        for row in sigma
    )
    init_ok = bool(
        history
        and history[0]["role"] == "init"
        and int(history[0]["eval_index"]) == 1
    )
    budget_ok = bool(
        len(history) == budget
        and int(summary["objective_calls"]) == budget
        and int(summary["budget"]) == budget
        and len(sigma) == expected_sigma_batches(budget)
    )
    result = {
        "seed": seed,
        "group": summary["group"],
        "source": "saved_checkpoint",
        "rows": len(history),
        "sigma_rows": len(sigma),
        "budget_ok": budget_ok,
        "init_ok": init_ok,
        "reward_rule_ok": reward_ok,
        "best_monotone_ok": best_monotone,
        "fixed_coordinate_ok": fixed_coords_ok,
        "pairing_ok": pairing_ok,
        "sigma_bounds_ok": sigma_ok,
        "all_ok": all(
            [budget_ok, init_ok, reward_ok, best_monotone, fixed_coords_ok, pairing_ok, sigma_ok]
        ),
    }
    return result


def parse_obj_text(value: object) -> float:
    text = str(value).strip()
    if text == "inf":
        return math.inf
    if text == "-inf":
        return -math.inf
    return float(text)


def write_main_plot(history: list[dict[str, object]], path: Path) -> None:
    runs: dict[int, list[dict[str, object]]] = {}
    for row in history:
        runs.setdefault(int(row["seed"]), []).append(row)
    seeds = sorted(runs)
    fig, axes = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 4.0), sharey=True)
    if len(seeds) == 1:
        axes = [axes]
    for ax, seed in zip(axes, seeds):
        rows = sorted(runs[seed], key=lambda row: int(row["eval_index"]))
        ax.plot(
            [int(row["eval_index"]) for row in rows],
            [parse_obj_text(row["best_objective_after"]) + 1.0 for row in rows],
            color="#7570b3",
            linewidth=1.2,
        )
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("objective evaluations")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("regret = best objective + 1")
    fig.suptitle("f2 adaptive diagonal ES development (5000 calls, instance seed 50494)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def mode_main(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    seeds = list(dict.fromkeys(args.seeds))
    if set(seeds) != set(DEV_SEEDS) and not args.allow_partial:
        raise SystemExit(
            "partial seed set would replace the full 42-46 outputs; pass --allow-partial"
        )

    completed: dict[int, dict[str, list[dict[str, str]]]] = {}
    skipped: list[int] = []
    pending: list[int] = []
    for seed in seeds:
        loaded = None
        if args.skip_completed and not args.force:
            loaded = load_completed_seed(seed, args.main_budget)
        if loaded is not None:
            completed[seed] = loaded
            skipped.append(seed)
        else:
            pending.append(seed)

    new_runs: list[adaptive.AdaptiveRun] = []
    if pending:
        fn = make_fn()
        for seed in pending:
            run = make_run(
                fn,
                phase="main",
                seed=seed,
                method=adaptive.ADAPTIVE_METHOD,
                budget=args.main_budget,
            )
            adaptive.run_adaptive_es(run)
            if run.calls != args.main_budget:
                raise AssertionError("main budget mismatch")
            new_runs.append(run)
            write_csv(
                seed_paths(seed)["history"],
                history_rows([run], "new_adaptive_main"),
                HISTORY_FIELDS,
            )
            write_csv(
                seed_paths(seed)["summary"],
                summary_rows([run], "new_adaptive_main"),
                SUMMARY_FIELDS,
            )
            write_csv(
                seed_paths(seed)["sigma"],
                sigma_rows([run]),
                SIGMA_FIELDS,
            )
            loaded = load_completed_seed(seed, args.main_budget)
            if loaded is None:
                raise AssertionError(f"per-seed checkpoint failed for seed {seed}")
            completed[seed] = loaded

    history: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    sigma_history: list[dict[str, object]] = []
    for seed in seeds:
        loaded = completed.get(seed)
        if loaded is None:
            loaded = load_completed_seed(seed, args.main_budget)
            if loaded is None:
                raise AssertionError(f"missing completed run for seed {seed}")
            completed[seed] = loaded
        history.extend(loaded["history"])
        summaries.extend(loaded["summary"])
        sigma_history.extend(loaded["sigma"])

    checks = {f"{run.seed}:{run.group}": check_run(run) for run in new_runs}
    for seed in skipped:
        result = saved_seed_check(seed, args.main_budget)
        label = f"{seed}:{result.get('group', adaptive.ADAPTIVE_METHOD)}"
        checks[label] = result
    run_checks_ok = all(item["all_ok"] for item in checks.values())

    init_by_seed: dict[int, str] = {}
    for row in history:
        if row["role"] == "init":
            init_by_seed[int(row["seed"])] = str(row["candidate_seq"])
    same_init = len(init_by_seed) == len(seeds) and len(set(init_by_seed.values())) == 1

    write_csv(BASE / "f2_adaptive_es_adaptive_history.csv", history, HISTORY_FIELDS)
    write_csv(BASE / "f2_adaptive_es_adaptive_summary.csv", summaries, SUMMARY_FIELDS)
    write_csv(BASE / "f2_adaptive_es_sigma_history.csv", sigma_history, SIGMA_FIELDS)
    write_main_plot(history, BASE / "f2_adaptive_es_adaptive_regret.png")

    checks["same_initialization"] = same_init
    checks["resume"] = {
        "skipped_completed_seeds": skipped,
        "newly_executed_seeds": [run.seed for run in new_runs],
        "incremental_real_calls": len(new_runs) * args.main_budget,
    }
    checks["all_passed"] = bool(same_init and run_checks_ok)
    json_write(BASE / "f2_adaptive_es_main_checks.json", checks)
    json_write(
        BASE / "f2_adaptive_es_main_config.json",
        {
            **frozen_config(),
            "actual_mode": "main",
            "development_seeds_run": seeds,
            "adaptive_runs": len(seeds),
            "newly_executed_seeds": [run.seed for run in new_runs],
            "skipped_completed_seeds": skipped,
            "resume_used": bool(skipped),
            "new_real_calls": len(seeds) * args.main_budget,
            "incremental_real_calls_this_invocation": len(new_runs) * args.main_budget,
            "elapsed_sec": time.perf_counter() - started,
        },
    )
    print(
        f"main adaptive runs={len(seeds)} skipped={len(skipped)} "
        f"new={len(new_runs)} calls_this_invocation={len(new_runs) * args.main_budget}"
    )
    for row in summaries:
        print(
            f"seed={row['seed']} best={format_obj_value(parse_obj_text(row['best_objective']))} "
            f"feas={float(row['feasible_ratio']):.4f} dup={float(row['duplicate_ratio']):.4f} "
            f"sigma_mean={float(row['sigma_final_mean']):.4f} "
            f"clip_mean={float(row['clip_fraction_mean']):.6f} "
            f"source={row.get('run_source', '')}"
        )
    print(f"all_passed={checks['all_passed']}")


def main() -> None:
    args = parse_args()
    if args.mode == "freeze":
        mode_freeze()
    elif args.mode == "pilot":
        mode_pilot(args)
    elif args.mode == "main":
        mode_main(args)
    else:
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
