"""Strict oracle accounting and antithetic, gradient-free maximization."""

import json
import math
import os
from collections import Counter
from pathlib import Path

import torch


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sequence_key(value, dim, states):
    if not isinstance(value, (tuple, list)) or len(value) != dim:
        return None
    if any(type(x) is not int or not 0 <= x < states for x in value):
        return None
    return tuple(value)


def parse_sequence(text, dim, states):
    # Read the first JSON list; trailing generated text is not another candidate.
    try:
        value, _ = json.JSONDecoder().raw_decode(text.lstrip())
        return sequence_key(value, dim, states)
    except (ValueError, TypeError):
        return None


class BudgetExhausted(RuntimeError):
    pass


class Oracle:
    """Deterministic oracle. One unique sequence = one expensive evaluation.

    Every request, including invalid outputs and cache hits, is journaled. A
    complete +/- pair is admitted BEFORE either sign is scored. Phase budgets
    charge a sequence to the phase that first evaluates it. Warm-start cache
    entries were paid for separately and are never silently re-evaluated.
    """

    def __init__(self, evaluate, dim, states, limits, path, initial=(), penalty=-0.1):
        self.evaluate, self.dim, self.states = evaluate, dim, states
        self.limits, self.path, self.penalty = dict(limits), Path(path), penalty
        self.cache = {tuple(row["sequence"]): row["fitness"] for row in initial}
        self.calls, self.attempts = Counter(), Counter()
        self.cache_hits, self.invalid = Counter(), Counter()
        self.events = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            # A truncated record fails loudly rather than understating cost.
            for line in self.path.read_text(encoding="utf-8").splitlines():
                self._apply(json.loads(line))

    def _apply(self, event):
        if event["id"] in self.events:
            raise ValueError("Duplicate oracle event ID")
        self.events[event["id"]] = event
        phase = event["phase"]
        for row in event["new"]:
            self.cache[tuple(row["sequence"])] = row["fitness"]
        self.calls[phase] += len(event["new"])
        self.attempts[phase] += len(event["keys"])
        self.invalid[phase] += sum(k is None for k in event["keys"])
        self.cache_hits[phase] += len(event["keys"]) - len(event["new"]) - sum(k is None for k in event["keys"])

    def score(self, sequences, phase, event_id):
        if phase not in self.limits:
            raise ValueError(f"Unconfigured oracle phase: {phase}")
        keys = [sequence_key(x, self.dim, self.states) for x in sequences]
        serial = [list(k) if k is not None else None for k in keys]
        if event_id in self.events:
            previous = self.events[event_id]
            if previous["keys"] != serial or previous["phase"] != phase:
                raise ValueError("Replay differs from recorded candidates; use a new run directory")
            return previous["rewards"]
        unseen = list(dict.fromkeys(k for k in keys if k is not None and k not in self.cache))
        if self.calls[phase] + len(unseen) > self.limits[phase]:
            raise BudgetExhausted(f"{phase}: {len(unseen)} new queries exceed remaining {self.limits[phase] - self.calls[phase]}")
        values = list(self.evaluate(unseen)) if unseen else []
        if len(values) != len(unseen):
            raise ValueError("Oracle returned the wrong number of values")
        if any(v is not None and (not math.isfinite(v) or not 0 <= v <= 1) for v in values):
            raise ValueError("Expected fitness in [0, 1], or None for infeasible")
        new = [{"sequence": list(k), "fitness": v} for k, v in zip(unseen, values)]
        lookup = dict(self.cache)
        lookup.update(zip(unseen, values))
        rewards = [self.penalty if k is None or lookup[k] is None else lookup[k] for k in keys]
        event = {"id": event_id, "phase": phase, "keys": serial, "new": new, "rewards": rewards}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._apply(event)
        return rewards

    def statistics(self):
        return {"new_queries": dict(self.calls), "attempts": dict(self.attempts),
                "cache_hits": dict(self.cache_hits), "invalid": dict(self.invalid)}


def antithetic_step(space, generate, prompts, oracle, *, sigma, learning_rate,
                    directions, generator, event_prefix):
    """theta += lr * mean[(F(theta+sigma*eps)-F(theta-sigma*eps))*eps/(2*sigma)].

    No rank transform, gradient normalization, surrogate, or backpropagation.
    A partial final step uses only complete, budget-admitted direction pairs.
    Exceptions restore the exact pre-step parameter values.
    """
    if sigma <= 0 or directions < 1 or not prompts or learning_rate < 0:
        raise ValueError("Require sigma>0, directions>=1, prompts, and learning_rate>=0")
    base = space.read()
    estimate = torch.zeros_like(base)
    deltas, changed, directional_rewards = [], [], []
    encountered = []
    stopped = False
    try:
        for index in range(directions):
            noise = torch.randn(base.shape, generator=generator, dtype=torch.float32).to(base.device)
            space.write(base + sigma * noise)
            plus = generate(prompts)
            space.write(base - sigma * noise)
            minus = generate(prompts)
            space.write(base)
            if len(plus) != len(prompts) or len(minus) != len(prompts):
                raise ValueError("Generator must return one sequence per prompt")
            try:
                rewards = oracle.score(plus + minus, "train", f"{event_prefix}/direction-{index}")
            except BudgetExhausted:
                stopped = True
                break
            n = len(prompts)
            difference = (sum(rewards[:n]) - sum(rewards[n:])) / n
            estimate.add_(noise, alpha=difference / (2 * sigma))
            deltas.append(difference)
            changed.append(sum(a != b for a, b in zip(plus, minus)) / n)
            directional_rewards.append({"plus": summarize(plus, rewards[:n], oracle),
                                        "minus": summarize(minus, rewards[n:], oracle)})
            encountered.extend(k for k in plus + minus if k is not None)
        update = learning_rate * estimate / max(1, len(deltas))
        if not torch.isfinite(update).all():
            raise ValueError("Nonfinite ES update")
        if learning_rate:
            space.write(base + update)
    except BaseException:
        space.write(base)
        raise
    return {"directions_completed": len(deltas), "budget_stopped": stopped,
            "fitness_differences": deltas, "changed_parsed_fraction": changed,
            "directional_rewards": directional_rewards,
            "update_l2": float(update.norm()), "sequences": encountered}


def summarize(keys, rewards, oracle):
    feasible = [oracle.cache[k] for k in keys if k is not None and oracle.cache.get(k) is not None]
    return {"mean_reward": sum(rewards) / len(rewards),
            "feasible_fraction": len(feasible) / len(keys),
            "parseable_fraction": sum(k is not None for k in keys) / len(keys),
            "best_feasible_fitness": max(feasible) if feasible else None}
