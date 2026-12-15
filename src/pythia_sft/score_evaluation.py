"""Score the fixed 32-start base/SFT generation comparison and report metrics.

This step is intentionally separate from training.  It reuses the exact f2
instance and an objective cache built from already-scored histories, so a
copied input is a cache hit rather than a new oracle call.  Any genuinely new
parsed candidate is scored once on the same f2 oracle and logged separately.

The primary rates are over all 32 attempts per variant, not conditioned on
successful parsing.  Parse failures, parsed-infeasible candidates, and ties are
reported separately.  No candidate is used to update or retrain the adapter.

Run with the project's f2 CPU environment:

    .venv\\Scripts\\python.exe ...\\score_evaluation.py \\
        --data-dir final_confirmation\\minimal_410m_sft \\
        --output-dir final_confirmation\\minimal_410m_sft
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(
    os.environ.get("PROJECT2_ROOT", Path(__file__).resolve().parents[4])
).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from f2_plateau_search import make_fn  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sequence_key(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, list) or len(value) != 32:
        return None
    if any(type(item) is not int or not 0 <= item < 32 for item in value):
        return None
    return tuple(value)


def parse_objective(text: object) -> tuple[float | None, bool]:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None, False
    if math.isfinite(value):
        return value, True
    return None, False


def load_cache(paths: list[Path]) -> tuple[dict[tuple[int, ...], dict], dict]:
    cache: dict[tuple[int, ...], dict] = {}
    conflicts = []
    rows = 0
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows += 1
                values = tuple(int(part) for part in row["candidate_seq"].split())
                if len(values) != 32:
                    continue
                objective, feasible = parse_objective(row.get("objective"))
                existing = cache.get(values)
                if existing is not None:
                    if existing["feasible"] != feasible or (
                        feasible and existing["objective"] != objective
                    ):
                        conflicts.append({
                            "sequence": list(values),
                            "existing": existing,
                            "new": {"objective": objective, "feasible": feasible},
                            "history": str(path),
                        })
                    continue
                cache[values] = {"objective": objective, "feasible": feasible}
    return cache, {
        "history_rows_read": rows,
        "unique_cached_sequences": len(cache),
        "cache_conflicts": conflicts,
    }


def metrics(records: list[dict], variant: str) -> dict:
    total = len(records)
    parsed = [row for row in records if row["parse_ok"]]
    feasible = [row for row in parsed if row["feasible"]]
    strict = [row for row in feasible if row["strict_improvement"]]
    ties = [row for row in feasible if row["tie"]]
    infeasible = [row for row in parsed if not row["feasible"]]
    parse_failures = [row for row in records if not row["parse_ok"]]
    copied = [row for row in parsed if row["copied_input"]]
    gains_all = [
        row["fitness_gain"] if row["fitness_gain"] is not None else 0.0
        for row in records
    ]
    gains_feasible = [row["fitness_gain"] for row in feasible]
    gains_strict = [row["fitness_gain"] for row in strict]
    return {
        "variant": variant,
        "attempts": total,
        "parse_ok": len(parsed),
        "parse_failures": len(parse_failures),
        "parse_rate": len(parsed) / total,
        "feasible_candidates": len(feasible),
        "feasibility_rate_over_all_attempts": len(feasible) / total,
        "strict_improvements": len(strict),
        "strict_improvement_rate_over_all_attempts": len(strict) / total,
        "copied_input": len(copied),
        "copied_input_rate_over_all_attempts": len(copied) / total,
        "copied_input_rate_over_parsed": len(copied) / len(parsed) if parsed else None,
        "ties": len(ties),
        "parsed_infeasible": len(infeasible),
        "mean_fitness_gain_all_attempts_treating_no_candidate_as_zero": float(statistics.mean(gains_all)),
        "mean_fitness_gain_over_feasible": float(statistics.mean(gains_feasible)) if gains_feasible else None,
        "median_fitness_gain_over_feasible": float(statistics.median(gains_feasible)) if gains_feasible else None,
        "mean_fitness_gain_over_strict_improvements": float(statistics.mean(gains_strict)) if gains_strict else None,
        "new_oracle_calls": sum(row["oracle_status"] == "new_call" for row in records),
        "cache_hits_for_parsed_candidates": sum(row["oracle_status"] == "cache_hit" for row in records),
        "parse_failure_indices": [row["start_index"] for row in parse_failures],
        "parsed_infeasible_indices": [row["start_index"] for row in infeasible],
        "tie_indices": [row["start_index"] for row in ties],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-generations", type=Path, default=None)
    parser.add_argument("--sft-generations", type=Path, default=None)
    parser.add_argument("--cache-history", nargs="+", type=Path, default=None)
    args = parser.parse_args()

    base_path = args.base_generations or args.data_dir / "generations_base.jsonl"
    sft_path = args.sft_generations or args.data_dir / "generations_sft.jsonl"
    starts_path = args.data_dir / "eval_starts.json"
    base_summary_path = args.data_dir / "generation_summary_base.json"
    sft_summary_path = args.data_dir / "generation_summary_sft.json"
    cache_paths = args.cache_history or [
        PROJECT_ROOT / "f2_plateau_history.csv",
        PROJECT_ROOT / "f2_adaptive_es_history.csv",
        PROJECT_ROOT / "f2_local_search_history.csv",
        PROJECT_ROOT / "f2_final_history.csv",
    ]

    starts_payload = json.loads(starts_path.read_text(encoding="utf-8"))
    starts = {item["start_index"]: item for item in starts_payload["starts"]}
    if len(starts) != 32:
        raise SystemExit("expected 32 evaluation starts")
    cache, cache_info = load_cache(cache_paths)
    if cache_info["cache_conflicts"]:
        raise SystemExit("objective cache has inconsistent duplicate sequences")

    paths = {"base": base_path, "sft": sft_path}
    generation_summaries = {}
    for variant, path in paths.items():
        summary_path = base_summary_path if variant == "base" else sft_summary_path
        generation_summaries[variant] = json.loads(summary_path.read_text(encoding="utf-8"))

    fn = make_fn()
    scoring_started = time.perf_counter()
    oracle_events = []
    all_records = []
    for variant, path in paths.items():
        with path.open(encoding="utf-8") as handle:
            generated = [json.loads(line) for line in handle if line.strip()]
        generated_by_index = {row["start_index"]: row for row in generated}
        if set(generated_by_index) != set(starts):
            raise SystemExit(f"{variant}: generation indices do not match starts")
        for index in sorted(starts):
            item = starts[index]
            generated_row = generated_by_index[index]
            if generated_row["start_sequence"] != item["sequence"]:
                raise SystemExit(f"{variant}: start sequence mismatch at {index}")
            start_objective = float(item["objective"])
            parsed = generated_row.get("parsed_sequence")
            key = sequence_key(parsed)
            parse_ok = key is not None
            feasible = False
            objective = None
            oracle_status = "not_scored"
            if parse_ok:
                cached = cache.get(key)
                if cached is not None:
                    objective = cached["objective"]
                    feasible = cached["feasible"]
                    oracle_status = "cache_hit"
                else:
                    with torch.no_grad():
                        value = float(fn(torch.tensor(key, dtype=torch.long).unsqueeze(0)).item())
                    feasible = math.isfinite(value)
                    objective = value if feasible else None
                    cache[key] = {"objective": objective, "feasible": feasible}
                    oracle_status = "new_call"
                    oracle_events.append({
                        "variant": variant,
                        "start_index": index,
                        "sequence": list(key),
                        "objective": objective,
                        "feasible": feasible,
                    })
            fitness_gain = (
                start_objective - objective
                if parse_ok and feasible and objective is not None
                else None
            )
            strict = bool(
                parse_ok and feasible and objective is not None
                and objective < start_objective - 1e-12
            )
            tie = bool(
                parse_ok and feasible and objective is not None
                and abs(objective - start_objective) <= 1e-12
            )
            copied_input = bool(parse_ok and key == tuple(item["sequence"]))
            all_records.append({
                "variant": variant,
                "start_index": index,
                "start_sequence": item["sequence"],
                "start_objective": start_objective,
                "prompt": generated_row["prompt"],
                "raw_text": generated_row["raw_text"],
                "parsed_sequence": list(key) if key is not None else None,
                "parse_ok": parse_ok,
                "feasible": feasible,
                "objective": objective,
                "fitness_gain": fitness_gain,
                "strict_improvement": strict,
                "tie": tie,
                "copied_input": copied_input,
                "oracle_status": oracle_status,
                "generated_tokens_upper_bound": generated_row["generated_tokens_upper_bound"],
            })
    scoring_seconds = time.perf_counter() - scoring_started

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "evaluation_results.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for row in all_records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    oracle_path = args.output_dir / "oracle_events.jsonl"
    with oracle_path.open("w", encoding="utf-8") as handle:
        for row in oracle_events:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summaries = {
        variant: metrics([row for row in all_records if row["variant"] == variant], variant)
        for variant in ["base", "sft"]
    }
    comparisons = []
    for index in sorted(starts):
        base_row = next(row for row in all_records if row["variant"] == "base" and row["start_index"] == index)
        sft_row = next(row for row in all_records if row["variant"] == "sft" and row["start_index"] == index)
        comparisons.append({
            "start_index": index,
            "start_objective": starts[index]["objective"],
            "base_parse_ok": base_row["parse_ok"],
            "base_feasible": base_row["feasible"],
            "base_objective": base_row["objective"],
            "sft_parse_ok": sft_row["parse_ok"],
            "sft_feasible": sft_row["feasible"],
            "sft_objective": sft_row["objective"],
            "sft_strict_improvement": sft_row["strict_improvement"],
            "sft_tie": sft_row["tie"],
            "sft_copied_input": sft_row["copied_input"],
        })

    generation_seconds = {
        variant: generation_summaries[variant]["total_seconds"]
        for variant in generation_summaries
    }
    payload = {
        "scope": "small base-vs-LoRA-SFT generation diagnostic on 32 fixed starts",
        "evaluation_starts": str(starts_path.resolve()),
        "evaluation_starts_sha256": sha256(starts_path),
        "base_generations": str(base_path.resolve()),
        "base_generations_sha256": sha256(base_path),
        "sft_generations": str(sft_path.resolve()),
        "sft_generations_sha256": sha256(sft_path),
        "generation_config": {
            "same_prompt": True,
            "same_parser": "es_only.core.parse_sequence(dim=32, states=32)",
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "max_new_tokens": 128,
            "one_candidate_per_start_per_model": True,
        },
        "variants": summaries,
        "pairwise_same_starts": comparisons,
        "oracle_accounting": {
            "start_scores_reused_unique": len(starts),
            "start_scores_reused_attempts": 2 * len(starts),
            "parsed_candidate_cache_hits": sum(
                row["cache_hits_for_parsed_candidates"] for row in summaries.values()
            ),
            "new_oracle_calls": len(oracle_events),
            "new_oracle_calls_by_variant": {
                variant: sum(row["oracle_status"] == "new_call" for row in all_records if row["variant"] == variant)
                for variant in ["base", "sft"]
            },
            "cache_histories": [str(path.resolve()) for path in cache_paths],
            "cache_info": cache_info,
            "oracle_events": str(oracle_path.resolve()),
        },
        "timing": {
            "generation_seconds_by_variant": generation_seconds,
            "generation_seconds_total": sum(generation_seconds.values()),
            "scoring_seconds": scoring_seconds,
            "evaluation_seconds_total": sum(generation_seconds.values()) + scoring_seconds,
        },
        "limitations": [
            "All starts come from one fixed f2 instance (random_seed=50494).",
            "The 32 starts are fixed and are not a new independent task sample.",
            "The SFT adapter was trained once with the prespecified configuration; no temperature or checkpoint selection was performed on evaluation results.",
            "A parse failure or an infeasible candidate is not treated as an improvement.",
        ],
    }
    json_write(args.output_dir / "evaluation_summary.json", payload)
    print(json.dumps({
        "base": summaries["base"],
        "sft": summaries["sft"],
        "oracle_accounting": payload["oracle_accounting"],
        "timing": payload["timing"],
        "results": str(results_path.resolve()),
        "summary": str((args.output_dir / "evaluation_summary.json").resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
