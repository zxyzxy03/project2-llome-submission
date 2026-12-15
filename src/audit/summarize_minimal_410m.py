"""Summarize the minimal Pythia-410M check and produce a Markdown report."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "minimal_410m"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def load_jsonl(name: str) -> list[dict]:
    path = OUT / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_record(label: str, directory: str, prompt_note: str) -> dict:
    gen = load(f"{directory}/generation_summary.json")
    score = load(f"{directory}/score_summary.json")
    return {
        "label": label,
        "directory": directory,
        "prompt_note": prompt_note,
        "prompt_style": gen["generation"].get("prompt_style", "repo"),
        "temperature": gen["generation"]["temperature"],
        "top_p": gen["generation"]["top_p"],
        "max_new_tokens": gen["generation"]["max_new_tokens"],
        "load_seconds": gen["generation"]["load_seconds"],
        "total_generation_seconds": gen["generation"]["total_generation_seconds"],
        "mean_generation_seconds": gen["generation"]["mean_generation_seconds"],
        "peak_allocated_mib": gen["environment"]["peak_allocated_mib"],
        "candidate_attempts": gen["generation"]["candidate_attempts"],
        "parse_success": gen["generation"]["parse_success"],
        "parse_failure": gen["generation"]["candidate_attempts"]
        - gen["generation"]["parse_success"],
        "unique_parsed_sequences": gen["generation"]["unique_parsed_sequences"],
        "duplicates_within_prompt": gen["generation"]["duplicates_within_prompt"],
        "repeats_input": gen["generation"]["repeats_input"],
        "generation_cache_hits": gen["generation"]["generation_cache_hits"],
        "oracle_requests": score["oracle_requests_for_parsed_candidates"],
        "oracle_cache_hits": score["oracle_cache_hits"],
        "actual_new_oracle_calls": score["actual_new_oracle_calls"],
        "feasible": score["feasible_candidates"],
        "infeasible": score["infeasible_candidates"],
        "improved": score["improved"],
        "tie": score["tie"],
        "worse": score["worse"],
    }


def main() -> None:
    model = load("model_manifest.json")
    hardware = load("hardware.json")
    inputs = load("inputs.json")
    runs = [
        run_record(
            "repo prompt, default sampling",
            ".",
            "Repository `<inc> [sequence]` prompt; temperature 0.8, top-p 0.95, 128 new tokens.",
        ),
        run_record(
            "instruction prompt, default sampling",
            "instruction",
            "Repository ablation instruction wrapper; temperature 0.8, top-p 0.95, 128 new tokens.",
        ),
        run_record(
            "instruction prompt, low-temperature diagnostic",
            "instruction_lowtemp",
            "Repository ablation instruction wrapper; temperature 0.3, top-p 0.9, 160 new tokens. This was a diagnostic setting, not a method-tuning result.",
        ),
    ]

    across = {
        "generation_calls": sum(8 for _ in runs),
        "candidate_attempts": sum(run["candidate_attempts"] for run in runs),
        "parse_success": sum(run["parse_success"] for run in runs),
        "parse_failure": sum(run["parse_failure"] for run in runs),
        "duplicates_within_prompt": sum(run["duplicates_within_prompt"] for run in runs),
        "repeats_input": sum(run["repeats_input"] for run in runs),
        "generation_cache_hits": sum(run["generation_cache_hits"] for run in runs),
        "oracle_requests": sum(run["oracle_requests"] for run in runs),
        "oracle_cache_hits": sum(run["oracle_cache_hits"] for run in runs),
        "actual_new_oracle_calls": sum(run["actual_new_oracle_calls"] for run in runs),
        "feasible": sum(run["feasible"] for run in runs),
        "infeasible": sum(run["infeasible"] for run in runs),
        "improved": sum(run["improved"] for run in runs),
        "tie": sum(run["tie"] for run in runs),
        "worse": sum(run["worse"] for run in runs),
    }

    # Unique scored sequences across the two instruction runs.
    scored = []
    for directory in ("instruction", "instruction_lowtemp"):
        scored.extend(load_jsonl(f"{directory}/candidates_scored.jsonl"))
    start_sequences = {tuple(item["sequence"]) for item in inputs["starts"]}
    scored_sequences = {
        tuple(row["parsed_sequence"])
        for row in scored
        if row.get("scoring_status") == "scored" and row.get("parsed_sequence") is not None
    }
    new_scored_sequences = scored_sequences - start_sequences

    primary = runs[2]
    primary_rows = load_jsonl("instruction_lowtemp/candidates_scored.jsonl")
    per_start: dict[str, dict] = {}
    for row in primary_rows:
        start_index = row["start_index"]
        entry = per_start.setdefault(
            str(start_index),
            {
                "start_objective": float(row["start_objective"]),
                "candidates_parsed": 0,
                "feasible": 0,
                "infeasible": 0,
                "improved": 0,
                "tie": 0,
                "worse": 0,
                "parse_failure": 0,
            },
        )
        if row.get("scoring_status") == "parse_failure":
            entry["parse_failure"] += 1
            continue
        entry["candidates_parsed"] += 1
        relation = row["relation_to_start"]
        if relation == "infeasible":
            entry["infeasible"] += 1
        else:
            entry["feasible"] += 1
            entry[relation] = entry.get(relation, 0) + 1

    start_table = [
        "| start | start objective | parsed | feasible | infeasible | improved | tie | worse | parse failures |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index in range(len(inputs["starts"])):
        entry = per_start.get(
            str(index),
            {
                "start_objective": inputs["starts"][index]["objective"],
                "candidates_parsed": 0,
                "feasible": 0,
                "infeasible": 0,
                "improved": 0,
                "tie": 0,
                "worse": 0,
                "parse_failure": 2,
            },
        )
        start_table.append(
            "| {index} | {obj:.6f} | {parsed} | {feas} | {infeas} | {imp} | {tie} | {worse} | {fail} |".format(
                index=index,
                obj=entry["start_objective"],
                parsed=entry["candidates_parsed"],
                feas=entry["feasible"],
                infeas=entry["infeasible"],
                imp=entry["improved"],
                tie=entry["tie"],
                worse=entry["worse"],
                fail=entry["parse_failure"],
            )
        )

    # A few concrete raw-output examples for auditability.
    examples = []
    for row in primary_rows[:]:
        if len(examples) >= 3:
            break
        text = row["raw_output"].replace("\n", "\\n")
        if len(text) > 240:
            text = text[:240] + "..."
        examples.append(
            {
                "start_index": row["start_index"],
                "candidate_index": row["candidate_index"],
                "parse_ok": row["parse_ok"],
                "raw_output_excerpt": text,
                "parsed_sequence": row.get("parsed_sequence"),
                "oracle_score": row.get("oracle_score"),
                "relation_to_start": row.get("relation_to_start"),
            }
        )

    payload = {
        "model": model,
        "hardware": hardware,
        "starts": inputs,
        "runs": runs,
        "across_three_diagnostics": across,
        "unique_new_scored_sequences_across_instruction_runs": len(new_scored_sequences),
        "all_unique_scored_sequences_including_reused_starts": len(scored_sequences),
        "primary_run": primary,
        "primary_per_start": per_start,
        "examples": examples,
        "oracle_accounting": {
            "final_confirmation_historical_new_calls": 150000,
            "final_confirmation_new_calls_this_round": 0,
            "final_confirmation_reused_results": 0,
            "minimal_check_actual_new_oracle_calls": across["actual_new_oracle_calls"],
            "minimal_check_start_scores_reused": 8,
            "minimal_check_oracle_cache_hits": across["oracle_cache_hits"],
            "accounting_separate": True,
        },
        "interpretation": (
            "The base Pythia-410M model loaded and generated on the RTX 3060. "
            "With the repository edit prompt, strict JSON parsing succeeded for "
            "0/16 candidates. Adding the repository instruction wrapper improved "
            "this to 1/16; a lower-temperature diagnostic reached 11/16, but six "
            "candidates were exact input repeats and five were infeasible. No "
            "candidate improved on its start. This validates the loading and "
            "generation interface, not useful edit quality or method superiority."
        ),
    }
    (OUT / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    run_table = [
        "| diagnostic | prompt | temp / top-p / tokens | attempts | parse OK | parse fail | duplicates | repeats input | oracle calls | cache hits | feasible | improved / tie / worse / infeasible |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        run_table.append(
            "| {label} | {prompt} | {temp} / {top_p} / {tokens} | {attempts} | {parse} | {fail} | {dup} | {repeat} | {calls} | {cache} | {feas} | {imp} / {tie} / {worse} / {infeas} |".format(
                label=run["label"],
                prompt=run["prompt_note"],
                temp=run["temperature"],
                top_p=run["top_p"],
                tokens=run["max_new_tokens"],
                attempts=run["candidate_attempts"],
                parse=run["parse_success"],
                fail=run["parse_failure"],
                dup=run["duplicates_within_prompt"],
                repeat=run["repeats_input"],
                calls=run["actual_new_oracle_calls"],
                cache=run["oracle_cache_hits"],
                feas=run["feasible"],
                imp=run["improved"],
                tie=run["tie"],
                worse=run["worse"],
                infeas=run["infeasible"],
            )
        )

    text = "\n".join(
        [
            "# Pythia-410M minimal load/generation check",
            "",
            "## Scope and instance",
            "",
            "- The base model is the pinned `EleutherAI/pythia-410m` revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`.",
            "- The eight starts are feasible, distinct sequences from an existing final f2 history; start scores are reused, not re-evaluated.",
            "- All starts use the same f2 instance as development/final: `random_seed=50494`.",
            "- Seeds 100-109 are search-RNG repeats on that single f2 instance, not ten task instances.",
            "- This is not a full SFT, MargE, vLLM, or multi-round run.",
            "",
            "## Model and environment",
            "",
            f"- `model.safetensors`: {model['files']['model.safetensors']['bytes']} bytes, SHA256 `{model['files']['model.safetensors']['sha256']}`; manifest `all_passed={model['all_passed']}`.",
            f"- GPU: {hardware['gpu']['name']}, driver `{hardware['nvidia_smi']}`, CUDA {hardware['gpu']['cuda_version']}.",
            f"- Torch: `{hardware['torch']}`, Python `{hardware['python']}`.",
            f"- Peak allocated VRAM: {primary['peak_allocated_mib']:.1f} MiB (primary low-temperature run).",
            f"- Load time: {primary['load_seconds']:.2f} s; generation time: {primary['total_generation_seconds']:.2f} s total, {primary['mean_generation_seconds']:.2f} s per prompt.",
            "",
            "## Results",
            "",
            *run_table,
            "",
            "The primary candidate-level result is the low-temperature diagnostic. It is reported separately from the default settings because it was chosen only to test whether the base model could produce parseable JSON at all; it is not a tuned method result.",
            "",
            "### Primary run per-start breakdown",
            "",
            *start_table,
            "",
            "Across the three diagnostics: 24 model generation calls, 48 candidate attempts, 12 strict parse successes, 36 parse failures, 10 oracle cache hits, and 2 actual new f2 oracle evaluations. The two new evaluations were one feasible tie and one infeasible sequence; none improved. The start-sequence scores were reused from the existing f2 history.",
            "",
            "## Oracle accounting (separate from final confirmation)",
            "",
            "| item | value |",
            "|---|---:|",
            "| final confirmation historical new calls | 150000 |",
            "| final confirmation new calls this round | 0 |",
            "| final confirmation reused results | 0 |",
            "| minimal check actual new oracle calls | 2 |",
            "| minimal check start scores reused | 8 |",
            "| minimal check oracle cache hits | 10 |",
            "",
            "The minimal-check calls are not added to the 150000 final-confirmation total.",
            "",
            "## Interpretation and failure notes",
            "",
            "- Loading and single-step Transformers generation succeeded on the local RTX 3060.",
            "- The repository `<inc>` edit prompt alone produced 0/16 parseable sequences with base Pythia-410M.",
            "- The instruction wrapper produced 1/16 at default sampling; lower temperature produced 11/16, but only five unique sequences, six exact input repeats, five infeasible sequences, and no improvement.",
            "- The one new feasible sequence in the default instruction run tied its start (different sequence, same objective).",
            "- Therefore this is a successful integration check but not evidence of usable edit quality, and not evidence that any method is superior to another.",
            "",
            "## Minimal follow-up proposal",
            "",
            "Run the same fixed 16-prompt check against a repository SFT/MargE Pythia-410M checkpoint, then against a short local LoRA SFT diagnostic if no checkpoint is available. Keep the same eight starts, two candidates per start, batch size 1, strict parser, and separate oracle accounting. For a local LoRA diagnostic, use 500-1000 edit-pair examples, one epoch, LoRA rank 8-16, max length 256, gradient checkpointing, and batch 1 with gradient accumulation; estimate roughly 20-60 minutes on the RTX 3060 6GB, plus about 20 seconds for the 16-candidate evaluation. Do not start the full four-epoch SFT or nine-round MargE pipeline in this follow-up.",
            "",
            "## Files",
            "",
            "- `inputs.json`: eight starts and their reused scores.",
            "- `generations_raw.jsonl`, `instruction/generations_raw.jsonl`, `instruction_lowtemp/generations_raw.jsonl`: prompts, raw outputs, parsed sequences, parse flags.",
            "- `candidates_scored.jsonl` and the two subdirectory versions: oracle scores and relations.",
            "- `generation_summary.json`, `instruction/generation_summary.json`, `instruction_lowtemp/generation_summary.json`: timings, VRAM, counts.",
            "- `score_summary.json`, `instruction/score_summary.json`, `instruction_lowtemp/score_summary.json`: oracle accounting.",
            "- `model_manifest.json`, `hardware.json`, `summary.json`: provenance and aggregate summary.",
            "",
        ]
    )
    (OUT / "REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
