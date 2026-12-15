"""Minimal Transformers generation check for Pythia-410M on Ehrlich f2 starts.

This is deliberately not a full LLOME run.  It reuses the repository's local
Pythia policy loader, edit-pair prompt, and JSON-list parser, then generates two
sampled candidates per feasible start.  Oracle scoring is a separate step so
the model environment does not need the f2/`holo` environment.

Difference from the shared baseline: the shared iterative-generation config is
greedy (``do_sample=False``, one return sequence); this check uses sampled
decoding with two return sequences to obtain two candidates per prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import StoppingCriteriaList, set_seed

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from es_only.core import parse_sequence  # noqa: E402
from es_only.policy import EndOfList, load_policy, prompt  # noqa: E402

INSTRUCTION = (
    "Make a small edit to improve the sequence.\n"
    "Return only a JSON array of exactly 32 integers from 0 to 31.\n"
    "The result must differ from the input. No code or explanation.\n\n"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--num-return-sequences", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--prompt-style",
        choices=["repo", "instruction"],
        default="repo",
        help="repo: repository <inc> edit prompt; instruction: add the ablation instruction wrapper",
    )
    args = parser.parse_args()

    if args.batch_size != 1:
        raise SystemExit("This minimal check intentionally starts with batch_size=1")
    if args.num_return_sequences != 2:
        raise SystemExit("This minimal check requests exactly two candidates per prompt")

    payload = json.loads(args.inputs.read_text(encoding="utf-8"))
    starts = payload["starts"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "generations_raw.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    model_path = args.model.resolve()
    config_path = model_path / "config.json"
    weight_path = model_path / "model.safetensors"
    tokenizer_path = model_path / "tokenizer.json"
    for path in (config_path, weight_path, tokenizer_path):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free_before, total = torch.cuda.mem_get_info()
        gpu_name = torch.cuda.get_device_name(0)
    else:
        free_before, total, gpu_name = None, None, None

    set_seed(args.seed)
    torch.manual_seed(args.seed)

    load_started = time.perf_counter()
    model, tokenizer = load_policy(model_path, device, local_only=True)
    load_seconds = time.perf_counter() - load_started
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        load_peak_allocated = torch.cuda.max_memory_allocated()

    rows = []
    prompt_records = []
    timing = []
    with raw_path.open("w", encoding="utf-8", buffering=1) as handle:
        for start_index, start in enumerate(starts):
            sequence = [int(x) for x in start["sequence"]]
            text = prompt(sequence)
            if args.prompt_style == "instruction":
                text = INSTRUCTION + text + "Output:\n"
            encoded = tokenizer(
                text,
                return_tensors="pt",
                return_token_type_ids=False,
                add_special_tokens=True,
            )
            input_ids = encoded.input_ids.to(device)
            attention_mask = encoded.attention_mask.to(device)
            start_column = input_ids.shape[-1]
            if start_column + args.max_new_tokens > model.config.max_position_embeddings:
                raise ValueError("Prompt plus generation exceeds model context")

            set_seed(args.seed + start_index)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            call_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=1,
                    num_return_sequences=args.num_return_sequences,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList(
                        [EndOfList(tokenizer, start_column)]
                    ),
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - call_started
            generated = output[:, start_column:]
            texts = tokenizer.batch_decode(generated, skip_special_tokens=True)

            seen: set[tuple[int, ...]] = set()
            prompt_records.append(
                {
                    "start_index": start_index,
                    "start_sequence": sequence,
                    "start_objective": start["objective"],
                    "source_seed": start["source_seed"],
                    "source_group": start["source_group"],
                    "prompt_style": args.prompt_style,
                    "prompt": text,
                    "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "prompt_tokens": int(input_ids.shape[-1]),
                    "elapsed_seconds": elapsed,
                    "candidates_returned": len(texts),
                }
            )
            timing.append(elapsed)
            for candidate_index, raw_text in enumerate(texts):
                parsed = parse_sequence(raw_text, dim=32, states=32)
                row = {
                    "start_index": start_index,
                    "candidate_index": candidate_index,
                    "start_sequence": sequence,
                    "start_objective": start["objective"],
                    "prompt_style": args.prompt_style,
                    "prompt": text,
                    "prompt_sha256": prompt_records[-1]["prompt_sha256"],
                    "raw_output": raw_text,
                    "raw_output_sha256": hashlib.sha256(raw_text.encode()).hexdigest(),
                    "parsed_sequence": list(parsed) if parsed is not None else None,
                    "parse_ok": parsed is not None,
                    "repeats_input": parsed is not None and tuple(sequence) == parsed,
                    "duplicate_within_prompt": parsed is not None and parsed in seen,
                    "generated_tokens": int(generated.shape[-1]),
                    "elapsed_seconds": elapsed,
                    "generation_seed": args.seed + start_index,
                }
                if parsed is not None:
                    seen.add(parsed)
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    parsed_rows = [row for row in rows if row["parse_ok"]]
    unique_parsed = {tuple(row["parsed_sequence"]) for row in parsed_rows}
    model_files = {}
    for path in (config_path, weight_path, tokenizer_path):
        model_files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_allocated = torch.cuda.max_memory_allocated()
        free_after, _ = torch.cuda.mem_get_info()
    else:
        peak_allocated = None
        free_after = None

    summary = {
        "check": "minimal Pythia-410M Transformers generation on Ehrlich f2 starts",
        "full_llome_pipeline": False,
        "model": {
            "path": str(model_path),
            "files": model_files,
            "revision_note": "pinned EleutherAI/pythia-410m revision from MARGE_410M.md",
            "dtype": "float32",
            "attention": "eager",
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": gpu_name,
            "gpu_total_bytes": total,
            "gpu_free_bytes_before_load": free_before,
            "gpu_free_bytes_after_generation": free_after,
            "peak_allocated_bytes": peak_allocated,
            "peak_allocated_mib": (
                peak_allocated / (1024 * 1024) if peak_allocated is not None else None
            ),
        },
        "generation": {
            "starts": len(starts),
            "batch_size": args.batch_size,
            "num_return_sequences": args.num_return_sequences,
            "candidate_attempts": len(rows),
            "parse_success": len(parsed_rows),
            "parse_success_rate": len(parsed_rows) / len(rows) if rows else None,
            "unique_parsed_sequences": len(unique_parsed),
            "duplicates_within_prompt": sum(
                row["duplicate_within_prompt"] for row in rows
            ),
            "repeats_input": sum(row["repeats_input"] for row in rows),
            "generation_cache_hits": 0,
            "generation_cache_note": "No generation cache is used; every candidate is a new decode.",
            "prompt_style": args.prompt_style,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "load_seconds": load_seconds,
            "generation_seconds": timing,
            "total_generation_seconds": sum(timing),
            "mean_generation_seconds": sum(timing) / len(timing) if timing else None,
            "peak_allocated_after_load_bytes": load_peak_allocated
            if torch.cuda.is_available()
            else None,
        },
        "baseline_difference": (
            "The shared iterative-generation config is greedy with one return "
            "sequence. This minimal check uses deterministic local HF loading but "
            "sampled decoding with two return sequences, because two candidates "
            "per prompt were requested. The instruction prompt style adds the "
            "repository ablation instruction wrapper; the repo style uses only "
            "the repository <inc> edit prompt. It does not run SFT, MargE, vLLM, "
            "or a multi-round pipeline."
        ),
        "raw_output_file": str(raw_path),
        "prompt_records": prompt_records,
        "errors": [],
    }
    summary_path = args.output_dir / "generation_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
