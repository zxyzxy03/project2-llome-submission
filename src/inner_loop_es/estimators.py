"""Estimators shared by the inner-loop ES arms.

Notation
--------
``J(theta)`` is the raw objective: the expected oracle reward of one greedy
candidate from the current policy.  ``J_sigma(theta)`` is the Gaussian-smoothed
objective estimated with antithetic perturbations ``theta +/- sigma * z``.
The ES mean gradient estimates ``grad_theta J_sigma``; it is not a gradient of
the raw deterministic-greedy objective.

The adaptive log-sigma estimator uses the leave-one-direction-out baseline
requested for this experiment:

    q_i        = (r_plus_mean_i + r_minus_mean_i) / 2
    b_minus_i  = sum_{j != i} q_j / (D - 1)
    g_logsigma = mean_i( (q_i - b_minus_i) * (z_i * z_i - 1) )

This differs from the earlier action-space f2 experiment, whose files and
results are left untouched.
"""

from __future__ import annotations

import torch


def _as_vector(value: torch.Tensor) -> torch.Tensor:
    return value.detach().reshape(-1).to(dtype=torch.float32)


def estimate_mean_gradient(
    plus_means: list[float],
    minus_means: list[float],
    directions: list[torch.Tensor],
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Return the antithetic mean-gradient estimate."""
    if not (len(plus_means) == len(minus_means) == len(directions)) or not directions:
        raise ValueError("direction reward lists must be non-empty and equal length")
    if torch.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    estimate = torch.zeros_like(_as_vector(directions[0]))
    for plus, minus, z in zip(plus_means, minus_means, directions):
        z = _as_vector(z)
        estimate.add_(z, alpha=(float(plus) - float(minus)) / 2.0)
    # sigma is elementwise; the division is applied after summing z-scaled terms.
    estimate = estimate / sigma.reshape(-1)
    estimate = estimate / len(directions)
    if not torch.isfinite(estimate).all():
        raise ValueError("non-finite mean gradient")
    return estimate


def estimate_log_sigma_gradient(
    q_values: list[float], directions: list[torch.Tensor]
) -> torch.Tensor:
    """Return the leave-one-direction-out log-sigma gradient estimate."""
    count = len(directions)
    if count < 2 or len(q_values) != count:
        raise ValueError("adaptive log-sigma needs at least two directions")
    estimate = torch.zeros_like(_as_vector(directions[0]))
    total_q = sum(float(q) for q in q_values)
    for index, (q, z) in enumerate(zip(q_values, directions)):
        z = _as_vector(z)
        baseline = (total_q - float(q)) / (count - 1)
        estimate.add_((z * z - 1.0), alpha=(float(q) - baseline))
    estimate = estimate / count
    if not torch.isfinite(estimate).all():
        raise ValueError("non-finite log-sigma gradient")
    return estimate


def fixed_gaussian_update(
    theta: torch.Tensor,
    plus_means: list[float],
    minus_means: list[float],
    directions: list[torch.Tensor],
    sigma: torch.Tensor,
    learning_rate: float,
) -> tuple[torch.Tensor, dict]:
    gradient = estimate_mean_gradient(plus_means, minus_means, directions, sigma)
    update = learning_rate * gradient
    if not torch.isfinite(update).all():
        raise ValueError("non-finite fixed-Gaussian update")
    return theta + update, {"mean_gradient": gradient, "update": update}


def adaptive_diagonal_update(
    theta: torch.Tensor,
    log_sigma: torch.Tensor,
    plus_means: list[float],
    minus_means: list[float],
    directions: list[torch.Tensor],
    *,
    mean_learning_rate: float,
    log_sigma_learning_rate: float,
    sigma_min: float,
    sigma_max: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Update the mean and the diagonal log scale with the fixed rules."""
    if len(directions) < 2:
        raise ValueError("adaptive diagonal ES needs at least two directions")
    sigma = torch.exp(log_sigma)
    mean_gradient = estimate_mean_gradient(plus_means, minus_means, directions, sigma)
    q_values = [
        (float(plus) + float(minus)) / 2.0
        for plus, minus in zip(plus_means, minus_means)
    ]
    log_sigma_gradient = estimate_log_sigma_gradient(q_values, directions)
    proposed_theta = theta + mean_learning_rate * mean_gradient
    proposed_log_sigma = log_sigma + log_sigma_learning_rate * log_sigma_gradient
    clipped = torch.clamp(torch.exp(proposed_log_sigma), sigma_min, sigma_max)
    proposed_log_sigma = torch.log(clipped)
    if not (torch.isfinite(proposed_theta).all() and torch.isfinite(proposed_log_sigma).all()):
        raise ValueError("non-finite adaptive update")
    return proposed_theta, proposed_log_sigma, {
        "mean_gradient": mean_gradient,
        "log_sigma_gradient": log_sigma_gradient,
        "q_values": q_values,
        "sigma_before": sigma.clone(),
        "sigma_after": clipped.clone(),
        "clipped_lower": int((torch.exp(proposed_log_sigma) <= sigma_min).sum()),
        "clipped_upper": int((torch.exp(proposed_log_sigma) >= sigma_max).sum()),
    }
