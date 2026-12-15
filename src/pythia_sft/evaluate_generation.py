"""Generate one greedy candidate per fixed evaluation start for base or LoRA SFT.

The prompt, token parser, stopping rule, model dtype, and greedy generation
settings are shared with the repository's ``es_only`` policy.  This script only
generates text; it never imports or calls the Ehrlich oracle.

Run once per variant with the isolated Pythia environment:

    .venv_llm410\\Scripts\\python.exe ...\\evaluate_generation.py \\
        --variant base --starts ...\\eval_starts.json \\
        --base-model ...\\models\\EleutherAI\\pythia-410m \\
        --output ...\\generations_base.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from es_only.policy import EndOfList, load_policy, prompt  # noqa: E402
from transformers import StoppingCriteriaList  # noqa: E402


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


def load_adapter(model, adapter_dir: Path):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=["base", "sft"])
    parser.add_argument("--starts", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.max_new_tokens != 128:
        raise SystemExit("fixed diagnostic requires max_new_tokens=128")
    if args.variant == "sft" and args.adapter is None:
        raise SystemExit("--adapter is required for the SFT variant")

    starts_payload = json.loads(args.starts.read_text(encoding="utf-8"))
    starts = starts_payload["starts"]
    if len(starts) != 32:
        raise SystemExit(f"expected 32 starts, found {len(starts)}")

    model, tokenizer = load_policy(args.base_model, args.device, local_only=True)
    if args.variant == "sft":
        model = load_adapter(model, args.adapter)
    model.requires_grad_(False)
    model.eval()

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    records = []
    chunk_times = []
    with torch.inference_mode():
        for chunk_start in range(0, len(starts), args.batch_size):
            chunk = starts[chunk_start:chunk_start + args.batch_size]
            prompts = [prompt(tuple(item["sequence"])) for item in chunk]
            batch = tokenizer(
                prompts,
                padding=True,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(args.device)
            prompt_length = batch["input_ids"].shape[1]
            if prompt_length + args.max_new_tokens > model.config.max_position_embeddings:
                raise SystemExit("prompt plus generation would exceed model context; no truncation")
            chunk_started = time.perf_counter()
            output = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([EndOfList(tokenizer, prompt_length)]),
            )
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            chunk_seconds = time.perf_counter() - chunk_started
            chunk_times.append(chunk_seconds)
            texts = tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)
            for item, text in zip(chunk, texts):
                from es_only.core import parse_sequence

                parsed = parse_sequence(text, 32, 32)
                records.append({
                    "variant": args.variant,
                    "start_index": item["start_index"],
                    "start_sequence": item["sequence"],
                    "start_objective": item["objective"],
                    "prompt": prompt(tuple(item["sequence"])),
                    "prompt_tokens": prompt_length,
                    "generated_tokens_upper_bound": int(output.shape[1] - prompt_length),
                    "raw_text": text,
                    "parsed_sequence": list(parsed) if parsed is not None else None,
                    "parse_ok": parsed is not None,
                    "copied_input": parsed is not None and tuple(parsed) == tuple(item["sequence"]),
                    "chunk_seconds": chunk_seconds,
                })
            print(json.dumps({
                "variant": args.variant,
                "start": chunk_start,
                "end": chunk_start + len(chunk),
                "seconds": chunk_seconds,
            }), flush=True)
    total_seconds = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2) if args.device.startswith("cuda") else None
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2) if args.device.startswith("cuda") else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "variant": args.variant,
        "starts": len(starts),
        "starts_sha256": sha256(args.starts),
        "base_model": str(args.base_model.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter is not None else None,
        "adapter_model_sha256": sha256(args.adapter / "adapter_model.safetensors") if args.adapter is not None else None,
        "prompt_source": "our_codes/es_only/policy.py:prompt",
        "parser_source": "our_codes/es_only/core.py:parse_sequence (dim=32, states=32)",
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "max_new_tokens": args.max_new_tokens,
            "stopping_criteria": "first closing bracket in decoded generated text",
            "batch_size": args.batch_size,
            "dtype": "float32",
        },
        "parse_ok": sum(record["parse_ok"] for record in records),
        "parse_failures": sum(not record["parse_ok"] for record in records),
        "copied_input": sum(record["copied_input"] for record in records),
        "prompt_tokens": sorted({record["prompt_tokens"] for record in records}),
        "total_seconds": total_seconds,
        "chunk_seconds": chunk_times,
        "peak_vram_allocated_mib": peak_allocated,
        "peak_vram_reserved_mib": peak_reserved,
        "new_oracle_calls": 0,
    }
    summary_path = args.summary or args.output.with_name(args.output.stem + "_summary.json")
    json_write(summary_path, summary)
    print(json.dumps({
        "status": "ok",
        "variant": args.variant,
        "parse_ok": summary["parse_ok"],
        "parse_failures": summary["parse_failures"],
        "copied_input": summary["copied_input"],
        "seconds": total_seconds,
        "peak_vram_mib": peak_allocated,
        "output": str(args.output.resolve()),
        "summary": str(summary_path.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
