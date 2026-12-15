"""CPU checks for the estimator formulas and oracle replay accounting."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from es_only.core import Oracle
from inner_loop_es.estimators import (
    estimate_log_sigma_gradient,
    estimate_mean_gradient,
)


class EstimatorChecks(unittest.TestCase):
    def test_quadratic_mean_and_log_sigma_gradients(self):
        torch.manual_seed(7)
        dim = 4
        sigma = torch.full((dim,), 0.3)
        center = torch.tensor([0.5, -0.3, 0.2, 0.8])
        theta = torch.tensor([-0.2, 0.1, 0.4, -0.6])
        directions = 20000

        def reward(point):
            return -((point - center) ** 2).sum()

        generator = torch.Generator().manual_seed(11)
        plus_means, minus_means, q_values = [], [], []
        for _ in range(directions):
            z = torch.randn(dim, generator=generator)
            plus = reward(theta + sigma * z)
            minus = reward(theta - sigma * z)
            plus_means.append(float(plus))
            minus_means.append(float(minus))
            q_values.append(float((plus + minus) / 2))

        zs = []
        generator = torch.Generator().manual_seed(11)
        for _ in range(directions):
            zs.append(torch.randn(dim, generator=generator))

        mean_gradient = estimate_mean_gradient(plus_means, minus_means, zs, sigma)
        expected_mean = -2 * (theta - center)
        self.assertTrue(
            torch.allclose(mean_gradient, expected_mean, atol=0.08, rtol=0.0),
            (mean_gradient, expected_mean),
        )

        log_sigma_gradient = estimate_log_sigma_gradient(q_values, zs)
        expected_log_sigma = -2 * sigma * sigma
        self.assertTrue(
            torch.allclose(log_sigma_gradient, expected_log_sigma, atol=0.08, rtol=0.0),
            (log_sigma_gradient, expected_log_sigma),
        )


class OracleReplayCheck(unittest.TestCase):
    def test_replayed_event_is_not_billed_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oracle.jsonl"
            calls = []

            def evaluate(sequences):
                calls.append(list(sequences))
                return [0.5] * len(sequences)

            sequence = tuple(range(32))
            first = Oracle(evaluate, 32, 32, {"train": 10}, path)
            rewards_first = first.score([sequence], "train", "same-event")
            self.assertEqual(first.calls["train"], 1)

            second = Oracle(evaluate, 32, 32, {"train": 10}, path)
            rewards_second = second.score([sequence], "train", "same-event")
            self.assertEqual(rewards_first, rewards_second)
            self.assertEqual(second.calls["train"], 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(second.cache[sequence], 0.5)


if __name__ == "__main__":
    unittest.main()
