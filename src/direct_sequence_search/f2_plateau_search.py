"""Fixed-action plateau-movement comparison on original Ehrlich f2.

Action representation
---------------------
1024-dimensional parameter vector theta, one coordinate per (position, replacement):
    action_index = position * 32 + replacement
Decoding masks the 32 actions where replacement == parent[position], leaving 992
valid single-position replacements. ES selects:
    argmax_{a not masked} (theta[a] + sigma * epsilon[a])
Theta coordinates always correspond to fixed (position, replacement). When the
parent changes, theta is retained; masked actions are excluded from decoding.

Groups
------
random_strict, random_sideways, es_strict, es_sideways

All groups use the same f2 instance (seed 50494), same initialization
(initial_solution), same batch size 8, and 5000 objective evaluations per run
including initialization. Repeated and infeasible candidates are scored and
counted in the budget. ES uses pairs=4, sigma=1.0, lr=0.05.

Acceptance rules
----------------
strict:
  After a batch, update parent to the feasible batch candidate with strictly
  smallest objective if that objective < current parent objective; otherwise
  keep parent.

sideways:
  Prefer strictly better feasible batch candidates (smallest objective; ties in
  objective broken by uniform random among deduped sequences). If no strict
  improvement exists, select uniformly at random from deduped feasible batch
  candidates whose objective == parent objective and whose sequence differs from
  the current parent. Before selection, candidates are deduplicated by sequence.
  The batch parent is fixed during evaluation.

Best-so-far is tracked independently and is monotonic. Acceptance-rule random
selection uses an independent RNG stream.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from holo.test_functions.closed_form import Ehrlich

from es_baseline import estimate_gradient


F2_CONFIG = {
    "num_states": 32,
    "dim": 32,
    "num_motifs": 4,
    "motif_length": 4,
    "quantization": 4,
    "noise_std": 0.0,
    "negate": True,
    "random_seed": 50494,
}

SEQ_LEN = 32
NUM_STATES = 32
ACTION_DIM = SEQ_LEN * NUM_STATES  # 1024
VALID_ACTIONS = SEQ_LEN * (NUM_STATES - 1)  # 992


@dataclass
class Record:
    phase: str
    seed: int
    method: str
    acceptance: str
    eval_index: int
    batch_id: int
    pair_id: int
    role: str
    action_index: int
    position: int
    replacement: int
    parent_before: tuple[int, ...]
    candidate: tuple[int, ...]
    objective: float
    feasible: bool
    reward: float
    parent_objective_before: float
    best_objective_before: float
    best_objective_after: float
    accepted: bool
    accepted_type: str  # init|strict|sideways|none
    duplicate: bool
    masked_action_count: int
    valid_action_count: int
    parent_after_batch: tuple[int, ...]
    best_sequence_after: tuple[int, ...] | None


def make_fn() -> Ehrlich:
    fn = Ehrlich(**F2_CONFIG)
    return fn.to(torch.device("cpu"), torch.double)


def validate_sequence(seq: tuple[int, ...]) -> None:
    if len(seq) != SEQ_LEN:
        raise AssertionError(f"bad length {len(seq)}")
    for v in seq:
        iv = int(v)
        if iv < 0 or iv >= NUM_STATES:
            raise AssertionError(f"bad token {v}")


def decode_action(action_index: int, parent: tuple[int, ...]) -> tuple[int, ...] | None:
    if not 0 <= action_index < ACTION_DIM:
        raise AssertionError(f"bad action_index {action_index}")
    position = action_index // NUM_STATES
    replacement = action_index % NUM_STATES
    if replacement == parent[position]:
        return None
    candidate = list(parent)
    candidate[position] = replacement
    result = tuple(candidate)
    validate_sequence(result)
    return result


def valid_action_indices(parent: tuple[int, ...]) -> list[int]:
    indices = []
    for position in range(SEQ_LEN):
        base = position * NUM_STATES
        for replacement in range(NUM_STATES):
            if replacement != parent[position]:
                indices.append(base + replacement)
    if len(indices) != VALID_ACTIONS:
        raise AssertionError("unexpected valid action count")
    return indices


def masked_argmax(theta_plus_noise: np.ndarray, parent: tuple[int, ...]) -> int:
    if theta_plus_noise.shape != (ACTION_DIM,):
        raise AssertionError("bad theta shape")
    masked = theta_plus_noise.copy()
    for position in range(SEQ_LEN):
        masked[position * NUM_STATES + parent[position]] = -np.inf
    action = int(np.argmax(masked))
    if not math.isfinite(masked[action]):
        raise AssertionError("no finite action")
    if action % NUM_STATES == parent[action // NUM_STATES]:
        raise AssertionError("masked action selected")
    return action


def format_obj(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.10g}"


def seq_to_str(seq: tuple[int, ...] | None) -> str:
    if seq is None:
        return ""
    return " ".join(str(v) for v in seq)


class Run:
    def __init__(
        self,
        fn: Ehrlich,
        *,
        phase: str,
        seed: int,
        method: str,
        acceptance: str,
        budget: int,
        pairs: int,
        sigma: float,
        lr: float,
    ) -> None:
        self.fn = fn
        self.phase = phase
        self.seed = seed
        self.method = method
        self.acceptance = acceptance
        self.budget = budget
        self.pairs = pairs
        self.sigma = sigma
        self.lr = lr
        self.records: list[Record] = []
        self.seen: set[tuple[int, ...]] = set()
        self.calls = 0
        self.best_objective = math.inf
        self.best_sequence: tuple[int, ...] | None = None
        self.feasible_calls = 0
        self.duplicate_calls = 0
        self.strict_improvements = 0
        self.sideways_moves = 0
        self.last_improvement_eval = 0
        self.theta = np.zeros(ACTION_DIM, dtype=float)
        self.gradient_updates = 0
        self.pair_plus = 0
        self.pair_minus = 0
        self.singletons = 0
        self.accept_rng = random.Random(seed + 20000)
        self.started = time.perf_counter()
        self.elapsed = 0.0

    @property
    def group(self) -> str:
        return f"{self.method}_{self.acceptance}"

    def evaluate(
        self,
        *,
        parent: tuple[int, ...],
        candidate: tuple[int, ...],
        action_index: int,
        batch_id: int,
        pair_id: int,
        role: str,
    ) -> tuple[float, bool, float]:
        validate_sequence(candidate)
        if self.calls >= self.budget:
            raise AssertionError("budget exceeded")
        self.calls += 1

        with torch.no_grad():
            objective = float(self.fn(torch.tensor(candidate, dtype=torch.long).unsqueeze(0)).item())
        feasible = math.isfinite(objective)
        reward = -objective if feasible else -1.0
        if not math.isfinite(reward):
            raise AssertionError("non-finite reward")

        if feasible:
            self.feasible_calls += 1
        duplicate = candidate in self.seen
        if duplicate:
            self.duplicate_calls += 1
        else:
            self.seen.add(candidate)

        best_before = self.best_objective
        if feasible and objective < self.best_objective:
            self.best_objective = objective
            self.best_sequence = candidate
            self.last_improvement_eval = self.calls
        best_after = self.best_objective
        if best_after > best_before + 1e-12:
            raise AssertionError("best-so-far worsened")

        if role == "plus":
            self.pair_plus += 1
        elif role == "minus":
            self.pair_minus += 1
        elif role == "singleton":
            self.singletons += 1

        position = action_index // NUM_STATES if action_index >= 0 else -1
        replacement = action_index % NUM_STATES if action_index >= 0 else -1
        if action_index >= 0:
            decoded = decode_action(action_index, parent)
            if decoded != candidate:
                raise AssertionError("decode mismatch")
        rec = Record(
            phase=self.phase,
            seed=self.seed,
            method=self.method,
            acceptance=self.acceptance,
            eval_index=self.calls,
            batch_id=batch_id,
            pair_id=pair_id,
            role=role,
            action_index=action_index,
            position=position,
            replacement=replacement,
            parent_before=parent,
            candidate=candidate,
            objective=objective,
            feasible=feasible,
            reward=reward,
            parent_objective_before=math.nan,
            best_objective_before=best_before,
            best_objective_after=best_after,
            accepted=False,
            accepted_type="none",
            duplicate=duplicate,
            masked_action_count=NUM_STATES,
            valid_action_count=VALID_ACTIONS,
            parent_after_batch=parent,
            best_sequence_after=self.best_sequence,
        )
        self.records.append(rec)
        return objective, feasible, reward

    def finish(self) -> None:
        self.elapsed = time.perf_counter() - self.started

    def summary(self) -> dict[str, object]:
        best = self.best_objective
        scored = [r for r in self.records if r.role != "init"]
        strictly_better_calls = sum(
            1
            for r in scored
            if r.feasible and math.isfinite(r.parent_objective_before) and r.objective < r.parent_objective_before - 1e-12
        )
        same_score_calls = [
            r
            for r in scored
            if r.feasible
            and math.isfinite(r.parent_objective_before)
            and abs(r.objective - r.parent_objective_before) <= 1e-12
            and r.candidate != r.parent_before
        ]
        return {
            "phase": self.phase,
            "seed": self.seed,
            "group": self.group,
            "method": self.method,
            "acceptance": self.acceptance,
            "objective_calls": self.calls,
            "budget": self.budget,
            "initial_objective": format_obj(self.records[0].objective),
            "best_objective": format_obj(best),
            "regret": format_obj(best + 1.0) if math.isfinite(best) else "inf",
            "strict_improvements": self.strict_improvements,
            "sideways_moves": self.sideways_moves,
            "strictly_better_calls": strictly_better_calls,
            "same_score_calls": len(same_score_calls),
            "same_score_distinct_candidates": len({r.candidate for r in same_score_calls}),
            "last_improvement_eval": self.last_improvement_eval,
            "feasible_calls": self.feasible_calls,
            "feasible_ratio": self.feasible_calls / self.calls,
            "distinct_candidates": len(self.seen),
            "duplicate_calls": self.duplicate_calls,
            "duplicate_ratio": self.duplicate_calls / self.calls,
            "gradient_updates": self.gradient_updates,
            "pair_plus_calls": self.pair_plus,
            "pair_minus_calls": self.pair_minus,
            "singleton_calls": self.singletons,
            "elapsed_sec": self.elapsed,
            "best_sequence": seq_to_str(self.best_sequence),
        }


def select_batch_update(run: Run, parent: tuple[int, ...], parent_obj: float, batch: list[Record]) -> tuple[tuple[int, ...], float, str]:
    feasible = [r for r in batch if r.feasible]
    better = [r for r in feasible if r.objective < parent_obj - 1e-12]
    if better:
        best_obj = min(r.objective for r in better)
        best = [r for r in better if abs(r.objective - best_obj) <= 1e-12]
        # dedupe by sequence
        uniq: dict[tuple[int, ...], Record] = {}
        for r in best:
            uniq.setdefault(r.candidate, r)
        chosen = run.accept_rng.choice(list(uniq.values())) if len(uniq) > 1 else next(iter(uniq.values()))
        chosen.accepted = True
        chosen.accepted_type = "strict"
        run.strict_improvements += 1
        return chosen.candidate, chosen.objective, "strict"

    if run.acceptance == "strict":
        return parent, parent_obj, "none"

    same = [
        r
        for r in feasible
        if abs(r.objective - parent_obj) <= 1e-12 and r.candidate != parent
    ]
    if not same:
        return parent, parent_obj, "none"
    uniq = {}
    for r in same:
        uniq.setdefault(r.candidate, r)
    chosen = run.accept_rng.choice(list(uniq.values()))
    chosen.accepted = True
    chosen.accepted_type = "sideways"
    run.sideways_moves += 1
    return chosen.candidate, chosen.objective, "sideways"


def initialize(run: Run) -> tuple[tuple[int, ...], float]:
    seq = tuple(int(x) for x in run.fn.initial_solution(n=1).tolist())
    validate_sequence(seq)
    obj, _, _ = run.evaluate(
        parent=seq,
        candidate=seq,
        action_index=-1,
        batch_id=0,
        pair_id=-1,
        role="init",
    )
    run.records[-1].accepted = True
    run.records[-1].accepted_type = "init"
    run.records[-1].parent_after_batch = seq
    run.records[-1].best_sequence_after = run.best_sequence
    if not math.isfinite(obj):
        raise AssertionError("initial_solution infeasible")
    return seq, obj


def run_random(run: Run) -> None:
    rng = random.Random(run.seed + 1000)
    parent, parent_obj = initialize(run)
    batch_size = 2 * run.pairs
    remaining = run.budget - 1
    batch_id = 1
    while remaining > 0:
        size = min(batch_size, remaining)
        batch: list[Record] = []
        for _ in range(size):
            valid = valid_action_indices(parent)
            action = rng.choice(valid)
            candidate = decode_action(action, parent)
            assert candidate is not None
            run.evaluate(
                parent=parent,
                candidate=candidate,
                action_index=action,
                batch_id=batch_id,
                pair_id=-1,
                role="random" if size == batch_size else "singleton",
            )
            run.records[-1].parent_objective_before = parent_obj
            batch.append(run.records[-1])
        parent, parent_obj, _ = select_batch_update(run, parent, parent_obj, batch)
        for rec in batch:
            rec.parent_after_batch = parent
        remaining -= size
        batch_id += 1
    run.finish()


def run_es(run: Run) -> None:
    rng = random.Random(run.seed)
    parent, parent_obj = initialize(run)
    remaining = run.budget - 1
    batch_id = 1
    pair_counter = 0

    while remaining > 0:
        n_pairs = min(run.pairs, remaining // 2)
        singleton = (remaining - 2 * n_pairs) == 1
        batch: list[Record] = []

        if n_pairs > 0:
            fixed_parent = parent
            ctx = {"i": -1, "role": "plus"}

            def objective(theta_list: list[float]) -> float:
                theta_arr = np.asarray(theta_list, dtype=float)
                if ctx["role"] == "plus":
                    ctx["i"] += 1
                    ctx["role"] = "minus"
                    role = "plus"
                else:
                    role = "minus"
                    ctx["role"] = "plus"
                action = masked_argmax(theta_arr, fixed_parent)
                candidate = decode_action(action, fixed_parent)
                assert candidate is not None
                _, _, reward = run.evaluate(
                    parent=fixed_parent,
                    candidate=candidate,
                    action_index=action,
                    batch_id=batch_id,
                    pair_id=pair_counter + ctx["i"],
                    role=role,
                )
                run.records[-1].parent_objective_before = parent_obj
                batch.append(run.records[-1])
                return reward

            grad = np.asarray(
                estimate_gradient(objective, run.theta.tolist(), run.sigma, n_pairs, rng),
                dtype=float,
            )
            if grad.shape != (ACTION_DIM,) or not np.all(np.isfinite(grad)):
                raise AssertionError("bad gradient")
            run.theta = run.theta + run.lr * grad
            if not np.all(np.isfinite(run.theta)):
                raise AssertionError("bad theta")
            run.gradient_updates += 1
            pair_counter += n_pairs

        if singleton:
            noise = np.asarray([rng.gauss(0.0, 1.0) for _ in range(ACTION_DIM)], dtype=float)
            action = masked_argmax(run.theta + run.sigma * noise, parent)
            candidate = decode_action(action, parent)
            assert candidate is not None
            run.evaluate(
                parent=parent,
                candidate=candidate,
                action_index=action,
                batch_id=batch_id,
                pair_id=pair_counter,
                role="singleton",
            )
            run.records[-1].parent_objective_before = parent_obj
            batch.append(run.records[-1])
            pair_counter += 1

        parent, parent_obj, _ = select_batch_update(run, parent, parent_obj, batch)
        for rec in batch:
            rec.parent_after_batch = parent
        remaining -= 2 * n_pairs + int(singleton)
        batch_id += 1
    run.finish()


def evaluate_run(run: Run) -> None:
    if run.method == "random":
        run_random(run)
    elif run.method == "es":
        run_es(run)
    else:
        raise ValueError(run.method)
    if run.calls != run.budget:
        raise AssertionError("budget mismatch")


def rows_for_runs(runs: list[Run]) -> list[dict[str, object]]:
    rows = []
    for run in runs:
        for r in run.records:
            rows.append(
                {
                    "phase": r.phase,
                    "seed": r.seed,
                    "group": f"{r.method}_{r.acceptance}",
                    "method": r.method,
                    "acceptance": r.acceptance,
                    "eval_index": r.eval_index,
                    "batch_id": r.batch_id,
                    "pair_id": r.pair_id,
                    "role": r.role,
                    "action_index": r.action_index,
                    "position": r.position,
                    "replacement": r.replacement,
                    "parent_before_seq": seq_to_str(r.parent_before),
                    "candidate_seq": seq_to_str(r.candidate),
                    "objective": format_obj(r.objective),
                    "feasible": r.feasible,
                    "reward": f"{r.reward:.10g}",
                    "parent_objective_before": format_obj(r.parent_objective_before),
                    "best_objective_before": format_obj(r.best_objective_before),
                    "best_objective_after": format_obj(r.best_objective_after),
                    "accepted": r.accepted,
                    "accepted_type": r.accepted_type,
                    "duplicate": r.duplicate,
                    "masked_action_count": r.masked_action_count,
                    "valid_action_count": r.valid_action_count,
                    "parent_after_batch_seq": seq_to_str(r.parent_after_batch),
                    "best_sequence_after": seq_to_str(r.best_sequence_after),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_regret(runs: list[Run], path: Path) -> None:
    phase = "main" if any(r.phase == "main" for r in runs) else "pilot"
    plotted_runs = [r for r in runs if r.phase == phase]
    seeds = sorted({r.seed for r in plotted_runs})
    groups = ["random_strict", "random_sideways", "es_strict", "es_sideways"]
    colors = {
        "random_strict": "#777777",
        "random_sideways": "#d95f02",
        "es_strict": "#1b9e77",
        "es_sideways": "#7570b3",
    }
    fig, axes = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 4.0), sharey=True)
    if len(seeds) == 1:
        axes = [axes]
    for ax, seed in zip(axes, seeds):
        for group in groups:
            run = next((r for r in plotted_runs if r.seed == seed and r.group == group), None)
            if run is None:
                continue
            x = [rec.eval_index for rec in run.records]
            y = [rec.best_objective_after + 1.0 for rec in run.records]
            ax.plot(x, y, label=group, color=colors[group], linewidth=1.2)
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("objective evaluations")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("regret = best objective + 1")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Ehrlich f2 fixed-action plateau comparison ({phase}, instance seed 50494)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def paired_comparisons(summaries: list[dict[str, object]]) -> list[dict[str, object]]:
    main = [s for s in summaries if s["phase"] == "main"]
    rows = []
    seeds = sorted({int(s["seed"]) for s in main})

    def get(seed: int, group: str) -> dict[str, object]:
        return next(s for s in main if int(s["seed"]) == seed and s["group"] == group)

    for seed in seeds:
        for method in ["random", "es"]:
            strict = get(seed, f"{method}_strict")
            side = get(seed, f"{method}_sideways")
            rows.append(
                {
                    "comparison_type": "same_method_sideways_minus_strict",
                    "seed": seed,
                    "method": method,
                    "acceptance": "",
                    "group_a": f"{method}_strict",
                    "group_b": f"{method}_sideways",
                    "best_objective_a": strict["best_objective"],
                    "best_objective_b": side["best_objective"],
                    "regret_a": strict["regret"],
                    "regret_b": side["regret"],
                    "delta_best_objective_b_minus_a": float(side["best_objective"]) - float(strict["best_objective"]),
                    "delta_regret_b_minus_a": float(side["regret"]) - float(strict["regret"]),
                    "delta_strict_improvements_b_minus_a": int(side["strict_improvements"]) - int(strict["strict_improvements"]),
                    "delta_sideways_moves_b_minus_a": int(side["sideways_moves"]) - int(strict["sideways_moves"]),
                }
            )
        for acceptance in ["strict", "sideways"]:
            rnd = get(seed, f"random_{acceptance}")
            es = get(seed, f"es_{acceptance}")
            rows.append(
                {
                    "comparison_type": "same_acceptance_es_minus_random",
                    "seed": seed,
                    "method": "",
                    "acceptance": acceptance,
                    "group_a": f"random_{acceptance}",
                    "group_b": f"es_{acceptance}",
                    "best_objective_a": rnd["best_objective"],
                    "best_objective_b": es["best_objective"],
                    "regret_a": rnd["regret"],
                    "regret_b": es["regret"],
                    "delta_best_objective_b_minus_a": float(es["best_objective"]) - float(rnd["best_objective"]),
                    "delta_regret_b_minus_a": float(es["regret"]) - float(rnd["regret"]),
                    "delta_strict_improvements_b_minus_a": int(es["strict_improvements"]) - int(rnd["strict_improvements"]),
                    "delta_sideways_moves_b_minus_a": int(es["sideways_moves"]) - int(rnd["sideways_moves"]),
                }
            )
    return rows


def pairing_epsilon_check() -> dict[str, object]:
    """Runtime check that +/- perturbations share the same epsilon vector."""
    rng = random.Random(12345)
    center = [0.0] * ACTION_DIM
    sigma = 0.5
    seen: list[np.ndarray] = []

    def objective(point: list[float]) -> float:
        seen.append(np.asarray(point, dtype=float))
        return float(np.sum(point))

    estimate_gradient(objective, center, sigma, pairs=3, rng=rng)
    pair_checks = []
    for i in range(0, len(seen), 2):
        plus = seen[i]
        minus = seen[i + 1]
        eps_plus = (plus - np.asarray(center)) / sigma
        eps_minus = (np.asarray(center) - minus) / sigma
        pair_checks.append(
            {
                "pair": i // 2,
                "same_epsilon": bool(np.allclose(eps_plus, eps_minus, rtol=0.0, atol=1e-12)),
                "plus_minus_sum_zero": bool(np.allclose(plus + minus, 0.0, rtol=0.0, atol=1e-12)),
            }
        )
    return {
        "all_pairs_same_epsilon": all(p["same_epsilon"] for p in pair_checks),
        "all_pairs_sum_zero": all(p["plus_minus_sum_zero"] for p in pair_checks),
        "pairs_checked": len(pair_checks),
        "detail": pair_checks,
    }


def pilot_checks(runs: list[Run]) -> dict[str, object]:
    checks: dict[str, object] = {}
    for run in runs:
        records = run.records
        init_ok = len(records) > 0 and records[0].role == "init" and records[0].eval_index == 1
        budget_ok = run.calls == run.budget
        fixed_coords_ok = all(
            (r.action_index < 0)
            or (
                r.position == r.action_index // NUM_STATES
                and r.replacement == r.action_index % NUM_STATES
            )
            for r in records
        )
        mask_ok = all(
            (r.action_index < 0)
            or (
                r.replacement != r.parent_before[r.position]
                and r.masked_action_count == NUM_STATES
                and r.valid_action_count == VALID_ACTIONS
            )
            for r in records
        )
        pair_ok = True
        if run.method == "es":
            pair_ok = run.pair_plus == run.pair_minus
            by_pair: dict[int, list[str]] = {}
            for r in records:
                if r.role in ("plus", "minus"):
                    by_pair.setdefault(r.pair_id, []).append(r.role)
            pair_ok = pair_ok and all(roles == ["plus", "minus"] for roles in by_pair.values())
        best_monotone = all(
            r.best_objective_after <= r.best_objective_before + 1e-12 for r in records
        )
        acceptance_ok = True
        for r in records:
            if r.accepted_type == "sideways" and run.acceptance != "sideways":
                acceptance_ok = False
            if r.accepted_type == "strict" and not (r.feasible and r.objective < r.parent_objective_before - 1e-12):
                acceptance_ok = False
            if r.accepted_type == "sideways":
                if not (r.feasible and abs(r.objective - r.parent_objective_before) <= 1e-12 and r.candidate != r.parent_before):
                    acceptance_ok = False
        checks[run.group] = {
            "budget_ok": budget_ok,
            "init_in_budget": init_ok,
            "fixed_coordinate_ok": fixed_coords_ok,
            "action_mask_ok": mask_ok,
            "pairing_ok": pair_ok,
            "best_monotone_ok": best_monotone,
            "acceptance_rule_ok": acceptance_ok,
            "objective_calls": run.calls,
            "strict_improvements": run.strict_improvements,
            "sideways_moves": run.sideways_moves,
            "last_improvement_eval": run.last_improvement_eval,
            "feasible_ratio": run.feasible_calls / run.calls,
            "duplicate_ratio": run.duplicate_calls / run.calls,
        }
    checks["all_passed"] = all(
        all(bool(v) for k, v in group.items() if k.endswith("_ok"))
        for name, group in checks.items()
        if name != "all_passed"
    )
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "main", "both"], default="both")
    parser.add_argument("--pilot-budget", type=int, default=200)
    parser.add_argument("--pilot-seed", type=int, default=42)
    parser.add_argument("--main-budget", type=int, default=5000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--history", default="f2_plateau_history.csv")
    parser.add_argument("--summary", default="f2_plateau_summary.csv")
    parser.add_argument("--comparisons", default="f2_plateau_comparisons.csv")
    parser.add_argument("--checks", default="f2_plateau_pilot_checks.json")
    parser.add_argument("--config-json", default="f2_plateau_config.json")
    parser.add_argument("--plot", default="f2_plateau_regret.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fn = make_fn()
    runs: list[Run] = []
    groups = [("random", "strict"), ("random", "sideways"), ("es", "strict"), ("es", "sideways")]

    if args.mode in ("pilot", "both"):
        for method, acceptance in groups:
            run = Run(
                fn,
                phase="pilot",
                seed=args.pilot_seed,
                method=method,
                acceptance=acceptance,
                budget=args.pilot_budget,
                pairs=args.pairs,
                sigma=args.sigma,
                lr=args.lr,
            )
            evaluate_run(run)
            runs.append(run)

    if args.mode in ("main", "both"):
        for seed in args.seeds:
            for method, acceptance in groups:
                run = Run(
                    fn,
                    phase="main",
                    seed=seed,
                    method=method,
                    acceptance=acceptance,
                    budget=args.main_budget,
                    pairs=args.pairs,
                    sigma=args.sigma,
                    lr=args.lr,
                )
                evaluate_run(run)
                runs.append(run)

    history_rows = rows_for_runs(runs)
    history_fields = [
        "phase","seed","group","method","acceptance","eval_index","batch_id","pair_id","role",
        "action_index","position","replacement","parent_before_seq","candidate_seq","objective",
        "feasible","reward","parent_objective_before","best_objective_before","best_objective_after",
        "accepted","accepted_type","duplicate","masked_action_count","valid_action_count",
        "parent_after_batch_seq","best_sequence_after",
    ]
    write_csv(Path(args.history), history_rows, history_fields)

    summary_rows = [r.summary() for r in runs]
    summary_fields = [
        "phase","seed","group","method","acceptance","objective_calls","budget","initial_objective",
        "best_objective","regret","strict_improvements","sideways_moves","strictly_better_calls",
        "same_score_calls","same_score_distinct_candidates","last_improvement_eval",
        "feasible_calls","feasible_ratio","distinct_candidates","duplicate_calls","duplicate_ratio",
        "gradient_updates","pair_plus_calls","pair_minus_calls","singleton_calls","elapsed_sec","best_sequence",
    ]
    write_csv(Path(args.summary), summary_rows, summary_fields)

    comparison_rows = paired_comparisons(summary_rows)
    comparison_fields = [
        "comparison_type","seed","method","acceptance","group_a","group_b","best_objective_a",
        "best_objective_b","regret_a","regret_b","delta_best_objective_b_minus_a",
        "delta_regret_b_minus_a","delta_strict_improvements_b_minus_a","delta_sideways_moves_b_minus_a",
    ]
    write_csv(Path(args.comparisons), comparison_rows, comparison_fields)

    config = {
        "benchmark": "LLOME Ehrlich f2",
        "upstream_commit": "c15ef89dba98193110eda2b000c9cd30a73f3fd3",
        "f2_config": F2_CONFIG,
        "instance_seed_note": "50494 is the current tracked official pipeline instance; no claim that all paper experiments use this instance.",
        "action_representation": {
            "dim": ACTION_DIM,
            "mapping": "action_index = position*32 + replacement",
            "masked_invalid": "replacement == parent[position]",
            "valid_actions": VALID_ACTIONS,
            "decode": "argmax over unmasked theta+sigma*epsilon",
            "theta_semantics": "each coordinate fixed to (position,replacement); theta retained across parent changes; masked actions do not participate in decoding",
        },
        "groups": ["random_strict","random_sideways","es_strict","es_sideways"],
        "budget": {"pilot": args.pilot_budget, "main": args.main_budget, "includes_initialization": True, "counts_duplicates_and_infeasible": True},
        "batch_size": 2 * args.pairs,
        "es": {"pairs": args.pairs, "sigma": args.sigma, "lr": args.lr},
        "acceptance": {
            "strict": "if any feasible batch candidate has objective < parent_objective: move to best such candidate (deduped tie -> uniform random via accept RNG); else stay",
            "sideways": "prefer strict improvement as above; else if any deduped feasible different candidate has objective == parent_objective: uniform random among them via accept RNG; else stay",
            "best_so_far": "tracked independently and monotonic",
            "accept_rng": "independent Random(seed+20000)",
        },
        "seeds": args.seeds,
        "pilot_seed": args.pilot_seed,
        "versions": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    with Path(args.config_json).open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    if any(r.phase == "pilot" for r in runs):
        checks = pilot_checks([r for r in runs if r.phase == "pilot"])
        epsilon_check = pairing_epsilon_check()
        checks["pairing_epsilon_runtime"] = epsilon_check
        checks["all_passed"] = bool(checks["all_passed"] and epsilon_check["all_pairs_same_epsilon"])
        with Path(args.checks).open("w", encoding="utf-8") as handle:
            json.dump(checks, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print("== Pilot checks ==")
        print(json.dumps(checks, indent=2))

    plot_regret(runs, Path(args.plot))

    print("== Summaries ==")
    for row in summary_rows:
        print(
            f"{row['phase']},{row['seed']},{row['group']},best={row['best_objective']},regret={row['regret']},"
            f"strict={row['strict_improvements']},sideways={row['sideways_moves']},last_imp={row['last_improvement_eval']},"
            f"feas={row['feasible_ratio']:.4f},uniq={row['distinct_candidates']},dup={row['duplicate_ratio']:.4f},sec={row['elapsed_sec']:.2f}"
        )
    print(f"history: {args.history}")
    print(f"summary: {args.summary}")
    print(f"comparisons: {args.comparisons}")
    print(f"config: {args.config_json}")
    print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()
