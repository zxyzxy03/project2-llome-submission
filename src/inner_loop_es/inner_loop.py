"""Run one inner-loop ES arm on the fixed Ehrlich f2 instance."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(
    os.environ.get("PROJECT2_ROOT", Path(__file__).resolve().parents[4])
).resolve()
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from es_only.core import Oracle, parse_sequence, save_json  # noqa: E402
from es_only.policy import Generator, ParameterSpace, load_policy  # noqa: E402
from inner_loop_es.estimators import (  # noqa: E402
    adaptive_diagonal_update,
    estimate_mean_gradient,
    fixed_gaussian_update,
)
from inner_loop_es.oracle_bridge import OracleBridge  # noqa: E402
from inner_loop_es.shared_adapter import source_record  # noqa: E402

ARMS = ("no_update", "fixed_gaussian_es", "adaptive_diagonal_es")


class StopExperiment(RuntimeError):
    pass


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes() -> dict:
    files = [
        Path(__file__),
        Path(__file__).with_name("estimators.py"),
        Path(__file__).with_name("oracle_bridge.py"),
        Path(__file__).with_name("oracle_server.py"),
        Path(__file__).with_name("shared_adapter.py"),
        CODE_ROOT / "es_only" / "core.py",
        CODE_ROOT / "es_only" / "policy.py",
    ]
    return {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in files}


def load_config(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads(json.dumps(raw))
    config["_config_path"] = str(path.resolve())
    config["_config_sha256"] = sha256(path)
    for key in ("base_model", "adapter", "training_pairs", "starts", "shared_finetune_utils", "output_root"):
        config[key] = str(resolve(config[key]))
    config["cache_histories"] = [str(resolve(item)) for item in config["cache_histories"]]
    config["oracle"]["python"] = str(resolve(config["oracle"]["python"]))
    config["oracle"]["f2_root"] = str(resolve(config["oracle"]["f2_root"]))
    return config


def initial_cache_rows(paths: list[Path]) -> tuple[list[dict], dict]:
    cache: dict[tuple[int, ...], float | None] = {}
    rows = 0
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows += 1
                try:
                    sequence = tuple(int(part) for part in row["candidate_seq"].split())
                except (KeyError, ValueError):
                    continue
                if len(sequence) != 32 or any(not 0 <= value < 32 for value in sequence):
                    continue
                try:
                    objective = float(row["objective"])
                except (KeyError, ValueError):
                    continue
                fitness = -objective if math.isfinite(objective) else None
                if fitness is not None and not (0.0 <= fitness <= 1.0):
                    raise SystemExit(f"reward outside [0,1] for {sequence}: {fitness}")
                previous = cache.get(sequence, "missing")
                if previous != "missing" and previous != fitness:
                    raise SystemExit(f"conflicting cached score for {sequence}")
                cache[sequence] = fitness
    return (
        [{"sequence": list(sequence), "fitness": fitness} for sequence, fitness in cache.items()],
        {"histories": [str(path) for path in paths], "rows_read": rows, "unique": len(cache)},
    )


def direction(seed: int, step: int, index: int, dim: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed + step * 1000 + index)
    return torch.randn(dim, generator=generator, dtype=torch.float32).to(device)


def parameter_roundtrip_check(space: ParameterSpace, policy, tokenizer, device) -> dict:
    original = space.read()
    fixed = torch.tensor(
        [0, 21, 25, 30, 2, 2, 4, 20, 0, 6, 15, 8, 20, 14, 0, 8,
         11, 25, 30, 2, 4, 20, 1, 19, 22, 28, 16, 15, 2, 4, 20, 5],
        dtype=torch.long,
        device=device,
    )
    batch = tokenizer(
        ["<inc> " + json.dumps(fixed.tolist()) + "\n"],
        return_tensors="pt",
        return_token_type_ids=False,
    ).to(device)
    with torch.no_grad():
        baseline = policy(**batch, use_cache=False).logits.float()
    delta = torch.zeros_like(original)
    delta[0] = 1.0
    space.write(original + delta)
    with torch.no_grad():
        changed = policy(**batch, use_cache=False).logits.float()
    change = float((changed - baseline).abs().max())
    space.write(original)
    restored = space.read()
    with torch.no_grad():
        after = policy(**batch, use_cache=False).logits.float()
    return {
        "parameter_count": int(original.numel()),
        "write_changed_logits": change > 1e-5,
        "max_logit_change": change,
        "readback_exact": bool(torch.equal(restored, original)),
        "logits_restored_exact": bool(torch.equal(after, baseline)),
        "max_restored_logit_difference": float((after - baseline).abs().max()),
    }


def load_sft_policy(config: dict, device: torch.device):
    base_model, tokenizer = load_policy(config["base_model"], str(device), local_only=True)
    policy = PeftModel.from_pretrained(base_model, config["adapter"])
    policy.to(device)
    policy.eval()
    base_model.requires_grad_(False)
    policy.requires_grad_(False)
    adapter_parameters = [
        (name, parameter)
        for name, parameter in policy.named_parameters()
        if "lora_" in name
    ]
    if not adapter_parameters:
        raise StopExperiment("adapter parameters not found")
    if any(parameter.requires_grad for _, parameter in adapter_parameters):
        raise StopExperiment("adapter parameters are not frozen")
    fixed_input = tokenizer(
        ["<inc> " + json.dumps([0] * 32) + "\n"],
        return_tensors="pt",
        return_token_type_ids=False,
    ).to(device)
    with torch.no_grad():
        with_adapter = policy(**fixed_input, use_cache=False).logits.float()
        with policy.disable_adapter():
            without_adapter = policy(**fixed_input, use_cache=False).logits.float()
    adapter_effect = float((with_adapter - without_adapter).abs().max())
    if adapter_effect <= 1e-5:
        raise StopExperiment("adapter is loaded but has no effect on logits")
    checks = {
        "adapter_parameter_tensors": len(adapter_parameters),
        "adapter_parameter_scalars": int(sum(p.numel() for _, p in adapter_parameters)),
        "adapter_all_frozen": True,
        "adapter_active_logit_max_difference": adapter_effect,
        "adapter_active": True,
        "base_model_non_lora_frozen": all(
            not parameter.requires_grad
            for name, parameter in base_model.named_parameters()
            if "lora_" not in name
        ),
        "base_model_frozen": all(
            not parameter.requires_grad
            for name, parameter in base_model.named_parameters()
            if "lora_" not in name
        ),
    }
    return base_model, policy, tokenizer, checks


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def classify_candidates(keys, rewards, oracle, event) -> list[dict]:
    new_sequences = [tuple(row["sequence"]) for row in event["new"]]
    remaining = {}
    for sequence in new_sequences:
        remaining[sequence] = remaining.get(sequence, 0) + 1
    result = []
    for key, reward in zip(keys, rewards):
        if key is None:
            status = "parse_failure"
        elif key in remaining and remaining[key] > 0:
            remaining[key] -= 1
            status = "new_call"
        elif key in oracle.cache and key not in remaining:
            status = "cache_hit"
        else:
            status = "duplicate_within_event"
        feasible = key is not None and oracle.cache.get(key) is not None
        result.append({
            "sequence": list(key) if key is not None else None,
            "reward": float(reward),
            "oracle_status": status,
            "feasible": feasible,
        })
    return result


def probe_rows(keys, rewards, oracle, event) -> list[dict]:
    rows = []
    classified = classify_candidates(keys, rewards, oracle, event)
    for index, (key, reward, status) in enumerate(zip(keys, rewards, classified)):
        rows.append({
            "probe_index": index,
            "sequence": list(key) if key is not None else None,
            "reward": float(reward),
            "oracle_status": status["oracle_status"],
            "feasible": status["feasible"],
        })
    return rows


def run_arm(
    config_path: Path,
    arm: str,
    output: Path,
    *,
    steps: int,
    pilot: bool,
    resume: bool = False,
    device_name: str = "cuda",
    seed_override: int | None = None,
) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    config = load_config(config_path)
    if seed_override is not None:
        config["es"]["seed"] = int(seed_override)
    output = resolve(output)
    output.mkdir(parents=True, exist_ok=True)
    if not resume and any(output.iterdir()):
        raise SystemExit(f"output directory is not empty: {output}")
    if resume and not (output / "checkpoint.pt").exists():
        raise SystemExit("no checkpoint to resume")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    # Required by torch.use_deterministic_algorithms on CUDA >= 10.2.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(config["es"]["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    starts = json.loads(Path(config["starts"]).read_text(encoding="utf-8"))
    if not starts.get("satisfied"):
        raise StopExperiment("start selection report is not satisfied")
    search_starts = [tuple(row["sequence"]) for row in starts["search"]]
    probe_starts = [tuple(row["sequence"]) for row in starts["probe"]]
    if len(search_starts) != 8 or len(probe_starts) != 8:
        raise StopExperiment("expected 8 search and 8 probe starts")
    if len(set(search_starts + probe_starts)) != 16:
        raise StopExperiment("starts are not distinct")

    cache_rows, cache_info = initial_cache_rows([Path(p) for p in config["cache_histories"]])
    bridge = OracleBridge(
        python_executable=Path(config["oracle"]["python"]),
        server_script=Path(__file__).with_name("oracle_server.py"),
        f2_root=Path(config["oracle"]["f2_root"]),
        log_path=output / "oracle_server.log",
        cwd=PROJECT_ROOT,
    )

    def evaluate(sequences):
        objectives = bridge.evaluate(sequences)
        return [
            -float(value) if value is not None and math.isfinite(float(value)) else None
            for value in objectives
        ]

    oracle = Oracle(
        evaluate,
        32,
        32,
        {"search": steps * 64, "probe": 16},
        output / "oracle.jsonl",
        initial=cache_rows,
        penalty=float(config["oracle"]["penalty"]),
    )

    started = time.perf_counter()
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        base_model, policy, tokenizer, adapter_checks = load_sft_policy(config, device)
        space = ParameterSpace(
            base_model, tokenizer, config["benchmark"]["num_states"],
            last_blocks=int(config["es"]["last_blocks"]),
        )
        roundtrip = parameter_roundtrip_check(space, policy, tokenizer, device)
        if not (roundtrip["write_changed_logits"] and roundtrip["readback_exact"]):
            raise StopExperiment("parameter write/readback check failed")
        generate = Generator(
            policy,
            tokenizer,
            config["generation"]["dim"],
            config["generation"]["states"],
            config["generation"]["max_new_tokens"],
        )
        original_theta = space.read()
        initial_theta_sha256 = hashlib.sha256(
            original_theta.cpu().numpy().tobytes()
        ).hexdigest()
        theta = original_theta.clone()
        log_sigma = torch.full_like(theta, math.log(config["es"]["sigma0"]))
        sigma = torch.exp(log_sigma)
        history: list[dict] = []
        best_so_far_reward = None
        best_so_far_sequence = None
        initial_probe = None
        final_probe = None
        completed_step = 0
        checkpoint_path = output / "checkpoint.pt"
        identity = {
            "arm": arm,
            "pilot": pilot,
            "steps": steps,
            "config_sha256": config["_config_sha256"],
            "starts_sha256": sha256(Path(config["starts"])),
            "training_pairs_sha256": sha256(Path(config["training_pairs"])),
            "adapter_files": {
                name: sha256(Path(config["adapter"]) / name)
                for name in ("adapter_config.json", "adapter_model.safetensors")
            },
            "source_hashes": source_hashes(),
            "direction_seed": config["es"]["seed"],
            "initial_theta_sha256": initial_theta_sha256,
        }
        if resume:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if checkpoint["identity"] != identity:
                raise StopExperiment("checkpoint identity mismatch")
            if len(oracle.events) != checkpoint["oracle_event_count"]:
                raise StopExperiment(
                    "oracle journal has uncheckpointed events; refusing to resume to avoid double billing"
                )
            space.write(checkpoint["theta"].to(device))
            theta = checkpoint["theta"].to(device).clone()
            log_sigma = checkpoint["log_sigma"].to(device).clone()
            sigma = torch.exp(log_sigma)
            history = checkpoint["history"]
            best_so_far_reward = checkpoint["best_so_far_reward"]
            best_so_far_sequence = checkpoint["best_so_far_sequence"]
            initial_probe = checkpoint["initial_probe"]
            final_probe = checkpoint["final_probe"]
            completed_step = checkpoint["completed_step"]
            generate.generated = checkpoint["generator_generated"]
            if checkpoint.get("completed"):
                summary = checkpoint["summary"]
                (output / "summary.json").write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                return summary

        def checkpoint(completed: bool = False, summary: dict | None = None) -> None:
            save_checkpoint(checkpoint_path, {
                "identity": identity,
                "theta": theta.cpu().clone(),
                "log_sigma": log_sigma.cpu().clone(),
                "history": history,
                "best_so_far_reward": best_so_far_reward,
                "best_so_far_sequence": best_so_far_sequence,
                "initial_probe": initial_probe,
                "final_probe": final_probe,
                "completed_step": completed_step,
                "generator_generated": generate.generated,
                "oracle_event_count": len(oracle.events),
                "completed": completed,
                "summary": summary,
            })
            (output / "history.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history),
                encoding="utf-8",
            )

        def run_probe(name: str) -> dict:
            keys = generate(probe_starts)
            rewards = oracle.score(keys, "probe", name)
            event = oracle.events[name]
            rows = probe_rows(keys, rewards, oracle, event)
            return {
                "name": name,
                "rows": rows,
                "mean_reward": float(np.mean(rewards)),
                "parse_ok": sum(key is not None for key in keys),
                "feasible": sum(row["feasible"] for row in rows),
            }

        if initial_probe is None:
            initial_probe = run_probe("probe-initial")
            checkpoint()
        else:
            initial_probe = initial_probe

        for step in range(completed_step + 1, steps + 1):
            step_started = time.perf_counter()
            base = theta.clone()
            directions = [
                direction(config["es"]["seed"], step, index, theta.numel(), device)
                for index in range(config["es"]["directions"])
            ]
            plus_means, minus_means, q_values = [], [], []
            all_rewards, all_keys, all_records = [], [], []
            for index, z in enumerate(directions):
                event_id = f"search-step-{step}-dir-{index}"
                space.write(base + sigma * z)
                plus = generate(search_starts)
                space.write(base - sigma * z)
                minus = generate(search_starts)
                space.write(base)
                if not torch.equal(space.read(), base):
                    raise StopExperiment("parameter restore failed after perturbation")
                keys = plus + minus
                rewards = oracle.score(keys, "search", event_id)
                event = oracle.events[event_id]
                records = classify_candidates(keys, rewards, oracle, event)
                plus_means.append(float(np.mean(rewards[:len(search_starts)])))
                minus_means.append(float(np.mean(rewards[len(search_starts):])))
                q_values.append((plus_means[-1] + minus_means[-1]) / 2.0)
                all_rewards.extend(rewards)
                all_keys.extend(keys)
                all_records.extend(records)

            feasible_rewards = [
                reward for reward, record in zip(all_rewards, all_records)
                if record["feasible"]
            ]
            best_step = max(feasible_rewards) if feasible_rewards else None
            if best_step is not None and (
                best_so_far_reward is None or best_step > best_so_far_reward
            ):
                best_so_far_reward = best_step
                best_index = max(
                    range(len(all_rewards)),
                    key=lambda i: all_rewards[i] if all_records[i]["feasible"] else -math.inf,
                )
                best_so_far_sequence = all_records[best_index]["sequence"]
            mean_reward = float(np.mean(all_rewards))
            best_minus_mean = None if best_step is None else float(best_step - mean_reward)

            if all(key is None for key in all_keys) or all(
                reward <= float(config["oracle"]["penalty"]) + 1e-12
                for reward in all_rewards
            ):
                raise StopExperiment(f"all candidates invalid or infeasible at step {step}")
            if not all(math.isfinite(value) for value in all_rewards):
                raise StopExperiment(f"non-finite reward at step {step}")

            update_info = {}
            if arm == "no_update":
                estimate = estimate_mean_gradient(plus_means, minus_means, directions, sigma)
                update_info = {"mean_gradient_norm": float(estimate.norm()), "update_l2": 0.0}
            elif arm == "fixed_gaussian_es":
                proposed, info = fixed_gaussian_update(
                    theta, plus_means, minus_means, directions, sigma,
                    config["es"]["mean_learning_rate"],
                )
                update_info = {
                    "mean_gradient_norm": float(info["mean_gradient"].norm()),
                    "update_l2": float(info["update"].norm()),
                }
                theta = proposed
            elif arm == "adaptive_diagonal_es":
                proposed, proposed_log_sigma, info = adaptive_diagonal_update(
                    theta, log_sigma, plus_means, minus_means, directions,
                    mean_learning_rate=config["es"]["mean_learning_rate"],
                    log_sigma_learning_rate=config["es"]["log_sigma_learning_rate"],
                    sigma_min=config["es"]["sigma_min"],
                    sigma_max=config["es"]["sigma_max"],
                )
                update_info = {
                    "mean_gradient_norm": float(info["mean_gradient"].norm()),
                    "log_sigma_gradient_norm": float(info["log_sigma_gradient"].norm()),
                    "update_l2": float((proposed - theta).norm()),
                    "sigma_after_mean": float(info["sigma_after"].mean()),
                    "sigma_after_min": float(info["sigma_after"].min()),
                    "sigma_after_max": float(info["sigma_after"].max()),
                    "sigma_after_std": float(info["sigma_after"].std()),
                    "clipped_lower": info["clipped_lower"],
                    "clipped_upper": info["clipped_upper"],
                }
                theta, log_sigma = proposed, proposed_log_sigma
                sigma = torch.exp(log_sigma)
            else:
                raise ValueError(arm)

            if not (torch.isfinite(theta).all() and torch.isfinite(log_sigma).all() and torch.isfinite(sigma).all()):
                raise StopExperiment(f"non-finite parameters at step {step}")
            space.write(theta)
            completed_step = step
            record = {
                "step": step,
                "arm": arm,
                "pilot": pilot,
                "mean_reward": mean_reward,
                "best_reward": best_step,
                "best_minus_mean_descriptive_only": best_minus_mean,
                "best_so_far_reward": best_so_far_reward,
                "best_so_far_sequence": best_so_far_sequence,
                "plus_means": plus_means,
                "minus_means": minus_means,
                "q_values": q_values,
                "sigma_mean": float(sigma.mean()),
                "sigma_min": float(sigma.min()),
                "sigma_max": float(sigma.max()),
                "theta_norm": float(theta.norm()),
                **update_info,
                "oracle": oracle.statistics(),
                "seconds": time.perf_counter() - step_started,
                "candidates": all_records,
            }
            history.append(record)
            checkpoint()
            print(json.dumps({
                "arm": arm,
                "step": step,
                "best": best_step,
                "best_so_far": best_so_far_reward,
                "mean": mean_reward,
                "oracle_new_search": oracle.calls["search"],
            }), flush=True)

        if final_probe is None:
            final_probe = run_probe("probe-final")

        if arm == "no_update":
            if not torch.equal(space.read(), original_theta):
                raise StopExperiment("no_update arm changed the center parameters")
            no_update_unchanged = True
        else:
            no_update_unchanged = False

        if device.type == "cuda":
            torch.cuda.synchronize()
        peak_allocated = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else None
        )
        peak_reserved = (
            torch.cuda.max_memory_reserved() / (1024 ** 2) if device.type == "cuda" else None
        )
        status_counts = {}
        for row in history:
            for candidate in row["candidates"]:
                key = candidate["oracle_status"]
                status_counts[key] = status_counts.get(key, 0) + 1
        summary = {
            "arm": arm,
            "pilot": pilot,
            "steps": steps,
            "search_seed": config["es"]["seed"],
            "status": "complete",
            "initial_theta_sha256": initial_theta_sha256,
            "config": config,
            "identity": identity,
            "starts": str(config["starts"]),
            "starts_sha256": sha256(Path(config["starts"])),
            "adapter_checks": adapter_checks,
            "parameter_roundtrip": roundtrip,
            "initial_probe": initial_probe,
            "final_probe": final_probe,
            "probe_parameter_update_delta": (
                final_probe["mean_reward"] - initial_probe["mean_reward"]
            ),
            "best_so_far_search_reward": best_so_far_reward,
            "best_so_far_search_sequence": best_so_far_sequence,
            "best_minus_mean_note": (
                "Descriptive per-step statistic only; it is not a causal selection "
                "gain and is never accumulated as a total benefit."
            ),
            "oracle": oracle.statistics(),
            "oracle_limits": {"search": steps * 64, "probe": 16},
            "candidate_status_counts": status_counts,
            "generation_attempts": generate.generated,
            "no_update_center_unchanged": no_update_unchanged,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mib": peak_allocated,
            "peak_vram_reserved_mib": peak_reserved,
            "cache_info": cache_info,
            "oracle_bridge_requests": bridge.requests,
            "oracle_bridge_sequences": bridge.sequences,
            "shared_source": source_record(Path(config["shared_finetune_utils"])),
        }
        checkpoint(completed=True, summary=summary)
        save_json(output / "summary.json", summary)
        save_json(output / "probe.json", {
            "search_starts": starts["search"],
            "probe_starts": starts["probe"],
            "initial": initial_probe,
            "final": final_probe,
        })
        return summary
    finally:
        bridge.close()


__all__ = ["ARMS", "StopExperiment", "load_config", "run_arm"]
