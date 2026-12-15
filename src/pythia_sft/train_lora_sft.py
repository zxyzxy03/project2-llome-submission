"""Train one fixed LoRA SFT adapter on already-scored strict-improvement pairs.

This is the deliberately small diagnostic requested after the base-model
generation check.  It reuses the repository's prompt and SFT token/label
construction from ``our_codes/es_only/policy.py`` (same ``<inc> [...]\\n``
prompt, same target-only labels, same Pythia LoRA target module), but adds the
fixed one-epoch / batch-1 / gradient-accumulation-8 loop requested for this
diagnostic.

No oracle is imported or called here.  The script refuses to truncate a pair.

Run with the isolated Pythia environment:

    .venv_llm410\\Scripts\\python.exe ...\\train_lora_sft.py \\
        --data-dir final_confirmation\\minimal_410m_sft \\
        --base-model ...\\models\\EleutherAI\\pythia-410m \\
        --output-dir final_confirmation\\minimal_410m_sft\\training
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from es_only.policy import prompt  # noqa: E402  (repository's prompt serialization)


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


def percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def encode_pair(tokenizer, source: list[int], target: list[int]) -> tuple[list[int], list[int]]:
    """Exact target-only masking block from repository ``train_sft``.

    The prompt is the repository prompt.  The tokenizer is called with the same
    ``add_special_tokens=True`` behavior as ``es_only.policy.train_sft``.  The
    EOS token is appended to the target and is part of the supervised suffix.
    """
    text = prompt(tuple(source))
    prefix = tokenizer.encode(text, add_special_tokens=True)
    ids = tokenizer.encode(text + json.dumps(list(target)), add_special_tokens=True)
    n = next(
        (index for index, (left, right) in enumerate(zip(prefix, ids)) if left != right),
        min(len(prefix), len(ids)),
    )
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    if not 0 < n < len(ids):
        raise ValueError("could not isolate target tokens")
    return ids, [-100] * n + ids[n:]


def load_pairs(path: Path) -> list[dict]:
    pairs = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pairs.append(json.loads(line))
    if not pairs:
        raise SystemExit("no training pairs")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.epochs != 1.0 or args.batch_size != 1 or args.gradient_accumulation_steps != 8:
        raise SystemExit("fixed diagnostic configuration requires 1 epoch, batch 1, accumulation 8")
    if args.learning_rate != 1e-4 or args.lora_r != 8:
        raise SystemExit("fixed diagnostic configuration requires lr=1e-4 and LoRA rank 8")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_dir / "adapter"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_manifest_path = args.data_dir / "data_manifest.json"
    eval_starts_path = args.data_dir / "eval_starts.json"
    pairs_path = args.data_dir / "train_pairs.jsonl"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    eval_manifest = json.loads(eval_starts_path.read_text(encoding="utf-8"))
    pairs = load_pairs(pairs_path)

    reserved = {tuple(item["sequence"]) for item in eval_manifest["starts"]}
    for pair in pairs:
        source = tuple(pair["source_sequence"])
        target = tuple(pair["target_sequence"])
        if source in reserved or target in reserved:
            raise SystemExit("evaluation start leaked into training data")
        if not math.isfinite(pair["source_objective"]) or not math.isfinite(pair["target_objective"]):
            raise SystemExit("non-finite objective in training pair")
        if not pair["target_objective"] < pair["source_objective"]:
            raise SystemExit("training pair is not a strict improvement")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    encoded = []
    for pair in pairs:
        ids, labels = encode_pair(tokenizer, pair["source_sequence"], pair["target_sequence"])
        encoded.append((ids, labels))

    lengths = [len(ids) for ids, _ in encoded]
    actual_max_len = max(lengths)
    max_len = actual_max_len if args.max_len is None else args.max_len
    if max_len < actual_max_len:
        raise SystemExit(
            f"max_len={max_len} would truncate the longest pair ({actual_max_len} tokens)"
        )

    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).to(args.device)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["query_key_value"],
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    model.train()
    order = torch.randperm(len(encoded), generator=torch.Generator().manual_seed(args.seed)).tolist()
    microstep_losses = []
    optimizer_steps = []
    start_train = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    accumulation = 0
    step = 0
    for epoch in range(1):
        for item_index in order:
            ids, labels = encoded[item_index]
            batch = torch.tensor([ids], dtype=torch.long, device=args.device)
            label_batch = torch.tensor([labels], dtype=torch.long, device=args.device)
            loss = model(
                input_ids=batch,
                attention_mask=torch.ones_like(batch),
                labels=label_batch,
                use_cache=False,
            ).loss
            if not torch.isfinite(loss):
                raise SystemExit("non-finite SFT loss")
            (loss / args.gradient_accumulation_steps).backward()
            microstep_losses.append({
                "epoch": epoch,
                "microstep": step,
                "pair_index": item_index,
                "loss": float(loss.detach().cpu()),
                "tokens": len(ids),
                "target_tokens": sum(value != -100 for value in labels),
            })
            accumulation += 1
            step += 1
            if accumulation == args.gradient_accumulation_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps.append({
                    "optimizer_step": len(optimizer_steps) + 1,
                    "end_microstep": step,
                    "mean_loss": float(np.mean([row["loss"] for row in microstep_losses[-args.gradient_accumulation_steps:]])),
                })
                accumulation = 0
                print(json.dumps({"phase": "sft", "microstep": step, "loss": microstep_losses[-1]["loss"]}), flush=True)
    if accumulation:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps.append({
            "optimizer_step": len(optimizer_steps) + 1,
            "end_microstep": step,
            "mean_loss": float(np.mean([row["loss"] for row in microstep_losses[-accumulation:]])),
        })
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    training_seconds = time.perf_counter() - start_train
    total_seconds = time.perf_counter() - started
    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if args.device.startswith("cuda") else None
    )
    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2) if args.device.startswith("cuda") else None
    )

    model.eval()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    model_manifest = None
    if args.model_manifest is not None:
        model_manifest = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    gpu = None
    if args.device.startswith("cuda"):
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "total_memory_mib": torch.cuda.get_device_properties(0).total_memory / (1024 ** 2),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    config = {
        "scope": "small LoRA SFT diagnostic; one fixed configuration, no hyperparameter search",
        "base_model": str(args.base_model.resolve()),
        "base_model_manifest": model_manifest,
        "data_dir": str(args.data_dir.resolve()),
        "data_manifest": str(data_manifest_path.resolve()),
        "data_manifest_sha256": sha256(data_manifest_path),
        "eval_starts": str(eval_starts_path.resolve()),
        "eval_starts_sha256": sha256(eval_starts_path),
        "train_pairs": str(pairs_path.resolve()),
        "train_pairs_sha256": sha256(pairs_path),
        "pair_count": len(pairs),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": ["query_key_value"],
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "max_len": max_len,
        "actual_max_len": actual_max_len,
        "actual_min_len": min(lengths),
        "actual_median_len": statistics.median(lengths),
        "actual_p95_len": percentile(lengths, 0.95),
        "truncation": False,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "optimizer": "torch.optim.AdamW",
        "loss": "causal LM loss only on target tokens; prompt/padding labels are -100",
        "prompt_source": "our_codes/es_only/policy.py:prompt",
        "label_source": "our_codes/es_only/policy.py:train_sft (target-only mask, EOS appended)",
    }
    json_write(args.output_dir / "train_config.json", config)
    json_write(args.output_dir / "training_log.json", {
        "config": config,
        "microsteps": microstep_losses,
        "optimizer_steps": optimizer_steps,
        "mean_microstep_loss": float(np.mean([row["loss"] for row in microstep_losses])),
        "final_microstep_loss": microstep_losses[-1]["loss"],
        "last_8_mean_loss": float(np.mean([row["loss"] for row in microstep_losses[-8:]])),
        "training_seconds": training_seconds,
        "total_seconds": total_seconds,
        "peak_vram_allocated_mib": peak_allocated,
        "peak_vram_reserved_mib": peak_reserved,
        "gpu": gpu,
        "python": sys.version,
    })
    with (args.output_dir / "loss_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "microstep", "pair_index", "loss", "tokens", "target_tokens"])
        writer.writeheader()
        writer.writerows(microstep_losses)
    print(json.dumps({
        "status": "ok",
        "pairs": len(pairs),
        "max_len": max_len,
        "trainable_parameters": trainable,
        "mean_loss": float(np.mean([row["loss"] for row in microstep_losses])),
        "training_seconds": training_seconds,
        "peak_vram_mib": peak_allocated,
        "adapter_dir": str(adapter_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
