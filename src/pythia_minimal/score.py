"""Score the minimal Pythia-410M candidates with the production f2 oracle.

Run this with the existing f2 environment (the one containing `holo`), not the
model environment.  The production `f2_plateau_search.make_fn` is imported from
the current Project 2 root so the Ehrlich instance and configuration are the
same as the development/final experiments.

Start-sequence scores are reused from the existing f2 history and are not
charged again.  Only unique generated sequences that are not already in the
cache are actually evaluated.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--f2-root", required=True, type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(args.f2_root.resolve()))
    from f2_plateau_search import F2_CONFIG as production_f2_config
    from f2_plateau_search import make_fn

    fn = make_fn()
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    starts = {tuple(item["sequence"]): float(item["objective"]) for item in inputs["starts"]}
    cache = dict(starts)

    rows = [
        json.loads(line)
        for line in args.generations.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cache_hits = 0
    new_calls = 0
    scored_rows = []
    start_stats: dict[int, Counter] = {}

    for row in rows:
        parsed = row.get("parsed_sequence")
        record = dict(row)
        record["oracle_cache_hit"] = False
        record["oracle_score"] = None
        record["feasible"] = False
        record["relation_to_start"] = "unscored"
        if parsed is None:
            record["scoring_status"] = "parse_failure"
            scored_rows.append(record)
            continue
        key = tuple(parsed)
        if key in cache:
            cache_hits += 1
            record["oracle_cache_hit"] = True
        else:
            score = float(fn(torch.LongTensor([parsed])).item())
            cache[key] = score
            new_calls += 1
        score = cache[key]
        feasible = math.isfinite(score)
        record["oracle_score"] = score if feasible else None
        record["raw_oracle_value"] = score
        record["feasible"] = feasible
        record["scoring_status"] = "scored"
        start_objective = float(row["start_objective"])
        if not feasible:
            relation = "infeasible"
        elif score < start_objective:
            relation = "improved"
        elif score == start_objective:
            relation = "tie"
        else:
            relation = "worse"
        record["relation_to_start"] = relation
        stats = start_stats.setdefault(int(row["start_index"]), Counter())
        stats[relation] += 1
        scored_rows.append(record)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "candidates_scored.jsonl"
    with output_path.open("w", encoding="utf-8") as handle:
        for row in scored_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    relation_counts = Counter(row["relation_to_start"] for row in scored_rows)
    parse_success = sum(row["parse_ok"] for row in rows)
    summary = {
        "check": "oracle scoring for the minimal Pythia-410M generation check",
        "f2_root": str(args.f2_root.resolve()),
        "f2_config": production_f2_config,
        "same_f2_instance_as_development": production_f2_config.get("random_seed") == 50494,
        "starts": len(starts),
        "start_scores_reused_from_existing_history": len(starts),
        "generation_candidate_attempts": len(rows),
        "parse_success": parse_success,
        "parse_failure": len(rows) - parse_success,
        "oracle_requests_for_parsed_candidates": parse_success,
        "oracle_cache_hits": cache_hits,
        "actual_new_oracle_calls": new_calls,
        "unique_new_oracle_sequences": new_calls,
        "feasible_candidates": sum(row["feasible"] for row in scored_rows),
        "infeasible_candidates": sum(
            row["scoring_status"] == "scored" and not row["feasible"]
            for row in scored_rows
        ),
        "improved": relation_counts["improved"],
        "tie": relation_counts["tie"],
        "worse": relation_counts["worse"],
        "infeasible": relation_counts["infeasible"],
        "unscored_parse_failure": relation_counts["unscored"],
        "per_start": {
            str(index): dict(counter) for index, counter in sorted(start_stats.items())
        },
        "scored_output_file": str(output_path),
        "accounting_note": (
            "Start-sequence scores are reused from the existing f2 history. "
            "Only unique parsed candidates not already in cache are counted as "
            "new oracle calls. Parse failures are not sent to the oracle."
        ),
    }
    summary_path = output_dir / "score_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
