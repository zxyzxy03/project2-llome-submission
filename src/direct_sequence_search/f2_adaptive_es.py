"""Adaptive diagonal Gaussian ES for the fixed-action f2 plateau search.

The fixed-action representation, masking, initialization, batch size, parent
acceptance rule, and budget accounting are inherited from f2_plateau_search.py.

Only the ES perturbation scale is changed:

    theta          : 1024-dimensional mean, initialized to zero
    log_sigma      : 1024-dimensional log scale, initialized to zero
    sigma          : exp(log_sigma), clipped to [0.5, 2.0], initialized to one

For each antithetic pair, one z ~ N(0, I) is sampled and the two points

    theta + sigma * z
    theta - sigma * z

are evaluated.  With rewards r_plus and r_minus and the known parent reward b:

    mean gradient     = (r_plus - r_minus) * z / (2 * sigma)
    log-sigma gradient = ((r_plus + r_minus) / 2 - b) * (z * z - 1)

Both gradients are computed from the pre-update parameters and applied once per
batch.  Infeasible evaluations keep the original reward of -1.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from f2_plateau_search import (
    ACTION_DIM,
    Run,
    decode_action,
    format_obj,
    initialize,
    masked_argmax,
    select_batch_update,
)


ADAPTIVE_METHOD = "adaptive_diagonal_es"
FIXED_GAUSSIAN_METHOD = "fixed_gaussian_es"
RANDOM_METHOD = "random"

INITIAL_THETA = 0.0
INITIAL_SIGMA = 1.0
SIGMA_MIN = 0.5
SIGMA_MAX = 2.0
LOG_SIGMA_LR = 0.01


@dataclass
class AdaptiveGradientEstimate:
    mean_gradient: np.ndarray
    log_sigma_gradient: np.ndarray
    pairs: int
    plus_rewards: list[float]
    minus_rewards: list[float]


def estimate_adaptive_gradients(
    objective: Callable[[Sequence[float]], float],
    theta: np.ndarray,
    sigma: np.ndarray,
    pairs: int,
    rng: random.Random,
    baseline_reward: float,
) -> AdaptiveGradientEstimate:
    """Estimate both gradients with exactly two calls per pair."""
    if pairs <= 0:
        raise ValueError("pairs must be positive")
    theta_arr = np.asarray(theta, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    if theta_arr.shape != (ACTION_DIM,) or sigma_arr.shape != (ACTION_DIM,):
        raise AssertionError("bad adaptive parameter shape")
    if np.any(sigma_arr <= 0.0) or not np.all(np.isfinite(sigma_arr)):
        raise AssertionError("bad sigma")
    if not math.isfinite(float(baseline_reward)):
        raise AssertionError("bad baseline reward")

    mean_gradient = np.zeros(ACTION_DIM, dtype=float)
    log_sigma_gradient = np.zeros(ACTION_DIM, dtype=float)
    plus_rewards: list[float] = []
    minus_rewards: list[float] = []

    for _ in range(pairs):
        z = np.asarray(
            [rng.gauss(0.0, 1.0) for _ in range(ACTION_DIM)],
            dtype=float,
        )
        plus = theta_arr + sigma_arr * z
        minus = theta_arr - sigma_arr * z
        r_plus = float(objective(plus.tolist()))
        r_minus = float(objective(minus.tolist()))
        if not (math.isfinite(r_plus) and math.isfinite(r_minus)):
            raise AssertionError("non-finite adaptive reward")
        plus_rewards.append(r_plus)
        minus_rewards.append(r_minus)

        mean_gradient += (r_plus - r_minus) * z / (2.0 * sigma_arr)
        log_sigma_gradient += (
            (0.5 * (r_plus + r_minus) - float(baseline_reward))
            * (z * z - 1.0)
        )

    mean_gradient /= pairs
    log_sigma_gradient /= pairs
    if not (
        np.all(np.isfinite(mean_gradient))
        and np.all(np.isfinite(log_sigma_gradient))
    ):
        raise AssertionError("non-finite adaptive gradient")
    return AdaptiveGradientEstimate(
        mean_gradient=mean_gradient,
        log_sigma_gradient=log_sigma_gradient,
        pairs=pairs,
        plus_rewards=plus_rewards,
        minus_rewards=minus_rewards,
    )


class AdaptiveRun(Run):
    """Run container with a learnable diagonal Gaussian scale."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not math.isclose(float(self.sigma), INITIAL_SIGMA):
            raise AssertionError("adaptive run must start at sigma=1")
        if not math.isclose(float(self.lr), 0.05):
            raise AssertionError("adaptive run must use mean lr=0.05")
        self.log_sigma = np.full(ACTION_DIM, math.log(INITIAL_SIGMA), dtype=float)
        self.sigma_vec = np.full(ACTION_DIM, INITIAL_SIGMA, dtype=float)
        self.log_sigma_lr = LOG_SIGMA_LR
        self.sigma_min = SIGMA_MIN
        self.sigma_max = SIGMA_MAX
        self.sigma_history: list[dict[str, object]] = []
        self.clipped_coordinates_total = 0
        self.theta_gradient_norm_sum = 0.0
        self.log_sigma_gradient_norm_sum = 0.0
        self.clip_fraction_sum = 0.0
        self.clip_fraction_max = 0.0

    def summary(self) -> dict[str, object]:
        row = super().summary()
        final_sigma = np.asarray(self.sigma_vec, dtype=float)
        final_log_sigma = np.asarray(self.log_sigma, dtype=float)
        updates = max(1, int(self.gradient_updates))
        row.update(
            {
                "sigma_initial_mean": INITIAL_SIGMA,
                "sigma_final_mean": float(np.mean(final_sigma)),
                "sigma_final_min": float(np.min(final_sigma)),
                "sigma_final_max": float(np.max(final_sigma)),
                "sigma_final_std": float(np.std(final_sigma)),
                "sigma_final_at_lower_fraction": float(
                    np.mean(np.isclose(final_sigma, self.sigma_min, rtol=0.0, atol=1e-12))
                ),
                "sigma_final_at_upper_fraction": float(
                    np.mean(np.isclose(final_sigma, self.sigma_max, rtol=0.0, atol=1e-12))
                ),
                "log_sigma_final_mean": float(np.mean(final_log_sigma)),
                "log_sigma_final_std": float(np.std(final_log_sigma)),
                "log_sigma_final_norm": float(np.linalg.norm(final_log_sigma)),
                "theta_final_norm": float(np.linalg.norm(self.theta)),
                "theta_gradient_norm_mean": self.theta_gradient_norm_sum / updates,
                "log_sigma_gradient_norm_mean": self.log_sigma_gradient_norm_sum / updates,
                "clipped_coordinates_total": int(self.clipped_coordinates_total),
                "clip_fraction_mean": self.clip_fraction_sum / updates,
                "clip_fraction_max": self.clip_fraction_max,
                "log_sigma_lr": self.log_sigma_lr,
                "sigma_min": self.sigma_min,
                "sigma_max": self.sigma_max,
            }
        )
        return row


def _parameter_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
        "norm": float(np.linalg.norm(arr)),
    }


def run_adaptive_es(run: AdaptiveRun) -> None:
    """Run adaptive diagonal ES with the original sideways acceptance rule."""
    rng = random.Random(run.seed)
    parent, parent_obj = initialize(run)
    parent_reward = -parent_obj if math.isfinite(parent_obj) else -1.0
    remaining = run.budget - 1
    batch_id = 1
    pair_counter = 0

    while remaining > 0:
        n_pairs = min(run.pairs, remaining // 2)
        singleton = (remaining - 2 * n_pairs) == 1
        batch: list = []
        batch_eval_start = run.calls + 1
        baseline_reward_used = parent_reward
        sigma_before = run.sigma_vec.copy()
        log_sigma_before = run.log_sigma.copy()
        theta_before = run.theta.copy()
        raw_sigma = sigma_before.copy()
        clip_lower = 0
        clip_upper = 0
        mean_gradient_norm = 0.0
        log_sigma_gradient_norm = 0.0

        if n_pairs > 0:
            fixed_parent = parent
            ctx = {"i": -1, "role": "plus"}

            def objective(theta_list: Sequence[float]) -> float:
                point = np.asarray(theta_list, dtype=float)
                if ctx["role"] == "plus":
                    ctx["i"] += 1
                    ctx["role"] = "minus"
                    role = "plus"
                else:
                    role = "minus"
                    ctx["role"] = "plus"
                action = masked_argmax(point, fixed_parent)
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

            estimate = estimate_adaptive_gradients(
                objective=objective,
                theta=theta_before,
                sigma=sigma_before,
                pairs=n_pairs,
                rng=rng,
                baseline_reward=parent_reward,
            )
            mean_gradient_norm = float(np.linalg.norm(estimate.mean_gradient))
            log_sigma_gradient_norm = float(
                np.linalg.norm(estimate.log_sigma_gradient)
            )

            proposed_theta = theta_before + run.lr * estimate.mean_gradient
            proposed_log_sigma = (
                log_sigma_before + run.log_sigma_lr * estimate.log_sigma_gradient
            )
            raw_sigma = np.exp(proposed_log_sigma)
            clip_lower = int(np.sum(raw_sigma < run.sigma_min))
            clip_upper = int(np.sum(raw_sigma > run.sigma_max))
            clipped_sigma = np.clip(raw_sigma, run.sigma_min, run.sigma_max)
            proposed_log_sigma = np.log(clipped_sigma)

            if not (
                np.all(np.isfinite(proposed_theta))
                and np.all(np.isfinite(proposed_log_sigma))
            ):
                raise AssertionError("non-finite adaptive update")
            run.theta = proposed_theta
            run.log_sigma = proposed_log_sigma
            run.sigma_vec = clipped_sigma
            run.gradient_updates += 1
            run.clipped_coordinates_total += clip_lower + clip_upper
            run.theta_gradient_norm_sum += mean_gradient_norm
            run.log_sigma_gradient_norm_sum += log_sigma_gradient_norm
            clip_fraction = (clip_lower + clip_upper) / ACTION_DIM
            run.clip_fraction_sum += clip_fraction
            run.clip_fraction_max = max(run.clip_fraction_max, clip_fraction)
            pair_counter += n_pairs

        if singleton:
            z = np.asarray(
                [rng.gauss(0.0, 1.0) for _ in range(ACTION_DIM)],
                dtype=float,
            )
            action = masked_argmax(run.theta + run.sigma_vec * z, parent)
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

        old_parent_obj = parent_obj
        parent, parent_obj, accepted_type = select_batch_update(
            run, parent, parent_obj, batch
        )
        for rec in batch:
            rec.parent_after_batch = parent
        parent_reward = -parent_obj if math.isfinite(parent_obj) else -1.0

        sigma_after = run.sigma_vec.copy()
        sigma_before_stats = _parameter_stats(sigma_before)
        sigma_raw_stats = _parameter_stats(raw_sigma)
        sigma_after_stats = _parameter_stats(sigma_after)
        run.sigma_history.append(
            {
                "phase": run.phase,
                "seed": run.seed,
                "group": run.group,
                "method": run.method,
                "acceptance": run.acceptance,
                "batch_id": batch_id,
                "eval_start": batch_eval_start,
                "eval_end": run.calls,
                "pairs": n_pairs,
                "singleton": int(singleton),
                "mean_lr": run.lr,
                "log_sigma_lr": run.log_sigma_lr,
                "sigma_min_bound": run.sigma_min,
                "sigma_max_bound": run.sigma_max,
                "sigma_before_mean": sigma_before_stats["mean"],
                "sigma_before_min": sigma_before_stats["min"],
                "sigma_before_max": sigma_before_stats["max"],
                "sigma_before_std": sigma_before_stats["std"],
                "sigma_raw_mean": sigma_raw_stats["mean"],
                "sigma_raw_min": sigma_raw_stats["min"],
                "sigma_raw_max": sigma_raw_stats["max"],
                "sigma_raw_std": sigma_raw_stats["std"],
                "sigma_after_mean": sigma_after_stats["mean"],
                "sigma_after_min": sigma_after_stats["min"],
                "sigma_after_max": sigma_after_stats["max"],
                "sigma_after_std": sigma_after_stats["std"],
                "sigma_after_at_lower_fraction": float(
                    np.mean(np.isclose(sigma_after, run.sigma_min, rtol=0.0, atol=1e-12))
                ),
                "sigma_after_at_upper_fraction": float(
                    np.mean(np.isclose(sigma_after, run.sigma_max, rtol=0.0, atol=1e-12))
                ),
                "sigma_mean_change": sigma_after_stats["mean"]
                - sigma_before_stats["mean"],
                "sigma_mean_abs_change": float(np.mean(np.abs(sigma_after - sigma_before))),
                "theta_norm_before": float(np.linalg.norm(theta_before)),
                "theta_norm_after": float(np.linalg.norm(run.theta)),
                "log_sigma_norm_before": float(np.linalg.norm(log_sigma_before)),
                "log_sigma_norm_after": float(np.linalg.norm(run.log_sigma)),
                "theta_gradient_norm": mean_gradient_norm,
                "log_sigma_gradient_norm": log_sigma_gradient_norm,
                "clipped_lower_coordinates": clip_lower,
                "clipped_upper_coordinates": clip_upper,
                "clipped_coordinates": clip_lower + clip_upper,
                "clip_fraction": (clip_lower + clip_upper) / ACTION_DIM,
                "parent_objective_before": old_parent_obj,
                "parent_reward_baseline": baseline_reward_used,
                "accepted_type": accepted_type,
                "parent_after_seq": " ".join(str(v) for v in parent),
                "best_objective_after": format_obj(run.best_objective),
            }
        )

        remaining -= 2 * n_pairs + int(singleton)
        batch_id += 1

    if remaining != 0:
        raise AssertionError("adaptive remaining budget mismatch")
    run.finish()
