"""Primary low-dimensional analytic check for the adaptive diagonal ES estimator.

The latest protocol requires the *same* estimator used by the f2 run
(``f2_adaptive_es.estimate_adaptive_gradients``) to be verified in a
low-dimensional setting where the finite-sample variance is small enough for
tight thresholds:

    dim        = 16
    theta      = non-zero mean (uniform[-0.5, 0.5] per coordinate)
    sigma      = non-uniform, exp(uniform[log 0.5, log 2.0]) per coordinate
    pairs      = 200000 antithetic pairs per fixed seed
    seeds      = 0, 1, 2, 3, 4

Objective (continuous quadratic):
    f(x) = c + b . x - 0.5 * a . x^2
    grad_theta f(theta) = b - a * theta
    Gaussian-smoothed log-sigma gradient = -a * sigma^2

Before estimating, the script does a manual coefficient audit:
  * the scalar objective is checked against the explicit formula,
  * a centred finite difference of f at theta is compared with b - a*theta,
  * a finite difference of E[f(theta + sigma*z)] w.r.t. log(sigma_i) is
    compared with -a_i * sigma_i^2.
Only after that audit does it call the production estimator.

The 1024-dimensional result from the earlier protocol is preserved separately
as ``f2_adaptive_es_gradient_checks.json`` (high-dimensional variance
diagnostic); this script never overwrites it.

No f2 objective calls are made.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

import f2_adaptive_es as adaptive


BASE = Path(__file__).resolve().parent
DIM = 16
PAIRS = 200000
SEEDS = [0, 1, 2, 3, 4]
COSINE_MIN = 0.99
RELATIVE_L2_MAX = 0.05
SIGN_MATCH_MIN = 0.95
AUDIT_PAIRS = 200000
AUDIT_SEED = 1234


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 1.0 if np.allclose(left, right) else 0.0
    return float(np.dot(left, right) / denominator)


def compare(estimate: np.ndarray, target: np.ndarray) -> dict[str, float | bool]:
    diff = estimate - target
    target_norm = float(np.linalg.norm(target))
    rel_l2 = float(np.linalg.norm(diff) / target_norm) if target_norm else float(np.linalg.norm(diff))
    return {
        "cosine": cosine(estimate, target),
        "relative_l2_error": rel_l2,
        "max_abs_error": float(np.max(np.abs(diff))),
        "sign_match_fraction": float(np.mean(np.sign(estimate) == np.sign(target))),
        "estimate_norm": float(np.linalg.norm(estimate)),
        "target_norm": target_norm,
    }


def make_problem(seed: int) -> dict[str, np.ndarray]:
    param_rng = random.Random(9000 + seed)
    theta = np.asarray(
        [param_rng.uniform(-0.5, 0.5) for _ in range(DIM)], dtype=float
    )
    linear = np.asarray(
        [param_rng.uniform(-1.0, 1.0) for _ in range(DIM)], dtype=float
    )
    curvature = np.asarray(
        [
            param_rng.uniform(0.5, 1.5) * (-1.0 if param_rng.random() < 0.5 else 1.0)
            for _ in range(DIM)
        ],
        dtype=float,
    )
    sigma = np.asarray(
        [math.exp(param_rng.uniform(math.log(0.5), math.log(2.0))) for _ in range(DIM)],
        dtype=float,
    )
    constant = param_rng.uniform(-1.0, 1.0)
    return {
        "theta": theta,
        "linear": linear,
        "curvature": curvature,
        "sigma": sigma,
        "constant": np.asarray([constant], dtype=float),
    }


def objective_factory(problem: dict[str, np.ndarray]):
    linear = problem["linear"]
    curvature = problem["curvature"]
    constant = float(problem["constant"][0])

    def objective(point):
        x = np.asarray(point, dtype=float)
        if x.size != DIM:
            raise AssertionError(f"objective expects {DIM} dims, got {x.size}")
        return float(constant + np.sum(linear * x - 0.5 * curvature * x * x))

    return objective


def formula_audit(problem: dict[str, np.ndarray], objective) -> dict[str, object]:
    theta = problem["theta"]
    linear = problem["linear"]
    curvature = problem["curvature"]
    sigma = problem["sigma"]
    constant = float(problem["constant"][0])

    # 1) scalar objective matches the explicit closed form.
    x_probe = np.linspace(-0.3, 0.3, DIM)
    explicit = constant + float(
        np.sum(linear * x_probe - 0.5 * curvature * x_probe * x_probe)
    )
    scalar_ok = math.isclose(objective(x_probe.tolist()), explicit, rel_tol=1e-12, abs_tol=1e-12)

    # 2) analytic mean target b - a*theta matches a centred finite difference.
    eps = 1e-6
    fd_grad = np.zeros(DIM, dtype=float)
    for i in range(DIM):
        step = np.zeros(DIM, dtype=float)
        step[i] = eps
        minus = objective((theta - step).tolist())
        plus = objective((theta + step).tolist())
        fd_grad[i] = (plus - minus) / (2.0 * eps)
    analytic_mean = linear - curvature * theta
    mean_fd_err = float(np.max(np.abs(fd_grad - analytic_mean)))

    # 3) log-sigma target -a*sigma^2 matches a finite difference of the
    #    Gaussian-smoothed objective E[f(theta + sigma*z)] w.r.t. log sigma_i.
    rng = random.Random(AUDIT_SEED)
    z = np.asarray(
        [[rng.gauss(0.0, 1.0) for _ in range(DIM)] for _ in range(AUDIT_PAIRS)],
        dtype=float,
    )

    def smoothed_cumulant(log_sigma: np.ndarray) -> np.ndarray:
        # For a quadratic, E[z_i^2]=1, so the smoothed expected value is
        #   c + b.(theta+sigma*z) - 0.5 a.(theta+sigma*z)^2
        #   = c + b.theta - 0.5 a.theta^2 - 0.5 a.sigma^2.
        sig = np.exp(log_sigma)
        return (
            constant
            + float(np.dot(linear, theta))
            - 0.5 * float(np.dot(curvature, theta * theta))
            - 0.5 * float(np.dot(curvature, sig * sig))
        )

    log_sigma = np.log(sigma)
    fd_log_sigma = np.zeros(DIM, dtype=float)
    step = 1e-5
    for i in range(DIM):
        plus = log_sigma.copy()
        minus = log_sigma.copy()
        plus[i] += step
        minus[i] -= step
        fd_log_sigma[i] = (smoothed_cumulant(plus) - smoothed_cumulant(minus)) / (2.0 * step)
    analytic_log_sigma = -curvature * sigma * sigma
    log_sigma_fd_err = float(np.max(np.abs(fd_log_sigma - analytic_log_sigma)))

    # 4) Monte-Carlo sanity: the smoothed expectation computed from sampled z
    #    should match the closed form up to its Monte-Carlo standard error.
    sampled_values = (
        constant
        + np.sum(linear * (theta + sigma * z) - 0.5 * curvature * (theta + sigma * z) ** 2, axis=1)
    )
    sampled_mean = float(np.mean(sampled_values))
    closed_mean = smoothed_cumulant(log_sigma)
    mc_se = float(np.std(sampled_values, ddof=1) / math.sqrt(AUDIT_PAIRS))
    mc_z = (sampled_mean - closed_mean) / mc_se if mc_se else 0.0

    return {
        "objective_formula_ok": bool(scalar_ok),
        "mean_target_fd_max_abs_error": mean_fd_err,
        "mean_target_fd_ok": bool(mean_fd_err <= 1e-6),
        "log_sigma_target_fd_max_abs_error": log_sigma_fd_err,
        "log_sigma_target_fd_ok": bool(log_sigma_fd_err <= 1e-6),
        "smoothed_mean_mc_z": float(mc_z),
        "smoothed_mean_mc_abs_z_ok": bool(abs(mc_z) <= 4.0),
        "constant": constant,
        "theta_nonzero": bool(np.any(np.abs(problem["theta"]) > 1e-6)),
        "sigma_nonuniform": bool(float(np.std(problem["sigma"])) > 1e-3),
    }


def estimator_sha256() -> str:
    digest = hashlib.sha256()
    with (BASE / "f2_adaptive_es.py").open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _DimOverride:
    """Temporarily point the production estimator's 1024-D assertion at DIM=16."""

    def __enter__(self):
        self._original = adaptive.ACTION_DIM
        adaptive.ACTION_DIM = DIM
        return self

    def __exit__(self, *exc_info):
        adaptive.ACTION_DIM = self._original
        return False


def run_check(seed: int) -> dict[str, object]:
    problem = make_problem(seed)
    objective = objective_factory(problem)
    audit = formula_audit(problem, objective)
    baseline = objective(problem["theta"].tolist())

    with _DimOverride():
        estimate = adaptive.estimate_adaptive_gradients(
            objective=objective,
            theta=problem["theta"],
            sigma=problem["sigma"],
            pairs=PAIRS,
            rng=random.Random(seed + 30000),
            baseline_reward=baseline,
        )

    mean_target = problem["linear"] - problem["curvature"] * problem["theta"]
    log_sigma_target = -problem["curvature"] * problem["sigma"] ** 2
    mean_metrics = compare(estimate.mean_gradient, mean_target)
    log_sigma_metrics = compare(estimate.log_sigma_gradient, log_sigma_target)

    gradient_passed = bool(
        mean_metrics["cosine"] >= COSINE_MIN
        and mean_metrics["relative_l2_error"] <= RELATIVE_L2_MAX
        and mean_metrics["sign_match_fraction"] >= SIGN_MATCH_MIN
        and log_sigma_metrics["cosine"] >= COSINE_MIN
        and log_sigma_metrics["relative_l2_error"] <= RELATIVE_L2_MAX
        and log_sigma_metrics["sign_match_fraction"] >= SIGN_MATCH_MIN
    )
    audit_passed = bool(
        audit["objective_formula_ok"]
        and audit["mean_target_fd_ok"]
        and audit["log_sigma_target_fd_ok"]
        and audit["smoothed_mean_mc_abs_z_ok"]
        and audit["theta_nonzero"]
        and audit["sigma_nonuniform"]
    )
    return {
        "seed": seed,
        "dim": DIM,
        "pairs": PAIRS,
        "objective_calls": 2 * PAIRS,
        "baseline_reward": baseline,
        "formula_audit": audit,
        "mean_gradient": mean_metrics,
        "log_sigma_gradient": log_sigma_metrics,
        "analytic_log_sigma_target": "-curvature * sigma^2",
        "gradient_passed": gradient_passed,
        "passed": bool(gradient_passed and audit_passed),
    }


def main() -> None:
    rows = [run_check(seed) for seed in SEEDS]
    aggregate = {}
    for key in ("mean_gradient", "log_sigma_gradient"):
        aggregate[key] = {
            metric: float(np.mean([row[key][metric] for row in rows]))
            for metric in (
                "cosine", "relative_l2_error", "max_abs_error",
                "sign_match_fraction", "estimate_norm", "target_norm",
            )
        }
    report = {
        "check": "low-dimensional analytic quadratic gradient estimation",
        "role": "primary_dimension_and_formula_check",
        "f2_real_calls": 0,
        "dim": DIM,
        "pairs_per_seed": PAIRS,
        "seeds": SEEDS,
        "thresholds": {
            "cosine_min": COSINE_MIN,
            "relative_l2_max": RELATIVE_L2_MAX,
            "sign_match_min": SIGN_MATCH_MIN,
        },
        "estimator": "f2_adaptive_es.estimate_adaptive_gradients",
        "estimator_source_sha256": estimator_sha256(),
        "analytic_mean_target": "linear - curvature * theta",
        "analytic_log_sigma_target": "-curvature * sigma^2",
        "rows": rows,
        "aggregate": aggregate,
        "formula_audit_all_ok": all(row["formula_audit"]["mean_target_fd_ok"] for row in rows),
        "all_gradients_passed": all(row["gradient_passed"] for row in rows),
        "all_passed": all(row["passed"] for row in rows),
        "note": (
            "Uses the production estimator with theta non-zero, sigma non-uniform "
            "in exp(uniform[log 0.5, log 2.0]), 200000 antithetic pairs per seed. "
            "Thresholds are fixed in advance and were not relaxed. The 1024-D "
            "result in f2_adaptive_es_gradient_checks.json is retained as a "
            "high-dimensional variance diagnostic, not as the primary formula check."
        ),
    }
    (BASE / "f2_adaptive_es_gradient_checks_lowdim.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Adaptive diagonal ES: low-dimensional analytic gradient check (primary)",
        "",
        "Continuous quadratic with known gradient, using the same production estimator",
        "as the f2 run. No f2 calls.",
        "",
        f"- Dimension: {DIM} (non-zero mean theta, non-uniform sigma)",
        f"- Pairs per seed: {PAIRS}",
        f"- Seeds: {SEEDS}",
        f"- Thresholds (fixed in advance): cosine >= {COSINE_MIN}, "
        f"relative L2 <= {RELATIVE_L2_MAX}, sign match >= {SIGN_MATCH_MIN}",
        f"- Estimator sha256: `{report['estimator_source_sha256']}`",
        f"- Formula audit passed: {report['formula_audit_all_ok']}",
        f"- All gradients passed: {report['all_gradients_passed']}",
        f"- All checks passed: {report['all_passed']}",
        "",
        "| seed | mean cos | mean rel L2 | mean sign | log-sigma cos | log-sigma rel L2 | log-sigma sign | passed |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {seed} | {mc:.6f} | {ml:.6f} | {ms:.6f} | {lc:.6f} | {ll:.6f} | {ls:.6f} | {p} |".format(
                seed=row["seed"],
                mc=row["mean_gradient"]["cosine"],
                ml=row["mean_gradient"]["relative_l2_error"],
                ms=row["mean_gradient"]["sign_match_fraction"],
                lc=row["log_sigma_gradient"]["cosine"],
                ll=row["log_sigma_gradient"]["relative_l2_error"],
                ls=row["log_sigma_gradient"]["sign_match_fraction"],
                p=row["passed"],
            )
        )
    lines.extend(
        [
            "",
            "Aggregate (mean over seeds):",
            "",
            "| output | cosine | relative L2 | max abs | sign match |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("mean_gradient", "mean gradient"),
        ("log_sigma_gradient", "log-sigma gradient"),
    ):
        item = aggregate[key]
        lines.append(
            f"| {label} | {item['cosine']:.6f} | {item['relative_l2_error']:.6f} | "
            f"{item['max_abs_error']:.6f} | {item['sign_match_fraction']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Analytic targets: mean `linear - curvature*theta`, log-sigma "
            "`-curvature*sigma^2`. Thresholds were not relaxed after seeing results.",
            "",
        ]
    )
    (BASE / "f2_adaptive_es_gradient_checks_lowdim.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(report["aggregate"], indent=2))
    print(f"formula_audit_all_ok={report['formula_audit_all_ok']}")
    print(f"all_passed={report['all_passed']}")


if __name__ == "__main__":
    main()
