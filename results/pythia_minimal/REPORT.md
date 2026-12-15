# Pythia-410M minimal load/generation check

## Scope and instance

- The base model is the pinned `EleutherAI/pythia-410m` revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`.
- The eight starts are feasible, distinct sequences from an existing final f2 history; start scores are reused, not re-evaluated.
- All starts use the same f2 instance as development/final: `random_seed=50494`.
- Seeds 100-109 are search-RNG repeats on that single f2 instance, not ten task instances.
- This is not a full SFT, MargE, vLLM, or multi-round run.

## Model and environment

- `model.safetensors`: 911373632 bytes, SHA256 `3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b`; manifest `all_passed=True`.
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, driver `NVIDIA GeForce RTX 3060 Laptop GPU, 576.52, 6144 MiB, 5996 MiB`, CUDA 12.1.
- Torch: `2.3.1+cu121`, Python `3.11.7`.
- Peak allocated VRAM: 1868.2 MiB (primary low-temperature run).
- Load time: 3.40 s; generation time: 12.75 s total, 1.59 s per prompt.

## Results

| diagnostic | prompt | temp / top-p / tokens | attempts | parse OK | parse fail | duplicates | repeats input | oracle calls | cache hits | feasible | improved / tie / worse / infeasible |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| repo prompt, default sampling | Repository `<inc> [sequence]` prompt; temperature 0.8, top-p 0.95, 128 new tokens. | 0.8 / 0.95 / 128 | 16 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 |
| instruction prompt, default sampling | Repository ablation instruction wrapper; temperature 0.8, top-p 0.95, 128 new tokens. | 0.8 / 0.95 / 128 | 16 | 1 | 15 | 0 | 0 | 1 | 0 | 1 | 0 / 1 / 0 / 0 |
| instruction prompt, low-temperature diagnostic | Repository ablation instruction wrapper; temperature 0.3, top-p 0.9, 160 new tokens. This was a diagnostic setting, not a method-tuning result. | 0.3 / 0.9 / 160 | 16 | 11 | 5 | 4 | 6 | 1 | 10 | 6 | 0 / 6 / 0 / 5 |

The primary candidate-level result is the low-temperature diagnostic. It is reported separately from the default settings because it was chosen only to test whether the base model could produce parseable JSON at all; it is not a tuned method result.

### Primary run per-start breakdown

| start | start objective | parsed | feasible | infeasible | improved | tie | worse | parse failures |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -0.421875 | 1 | 1 | 0 | 0 | 1 | 0 | 1 |
| 1 | -0.421875 | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| 2 | -0.421875 | 2 | 2 | 0 | 0 | 2 | 0 | 0 |
| 3 | -0.316406 | 2 | 1 | 1 | 0 | 1 | 0 | 0 |
| 4 | -0.281250 | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| 5 | -0.187500 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| 6 | -0.140625 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| 7 | -0.003906 | 2 | 2 | 0 | 0 | 2 | 0 | 0 |

Across the three diagnostics: 24 model generation calls, 48 candidate attempts, 12 strict parse successes, 36 parse failures, 10 oracle cache hits, and 2 actual new f2 oracle evaluations. The two new evaluations were one feasible tie and one infeasible sequence; none improved. The start-sequence scores were reused from the existing f2 history.

## Oracle accounting (separate from final confirmation)

| item | value |
|---|---:|
| final confirmation historical new calls | 150000 |
| final confirmation new calls this round | 0 |
| final confirmation reused results | 0 |
| minimal check actual new oracle calls | 2 |
| minimal check start scores reused | 8 |
| minimal check oracle cache hits | 10 |

The minimal-check calls are not added to the 150000 final-confirmation total.

## Interpretation and failure notes

- Loading and single-step Transformers generation succeeded on the local RTX 3060.
- The repository `<inc>` edit prompt alone produced 0/16 parseable sequences with base Pythia-410M.
- The instruction wrapper produced 1/16 at default sampling; lower temperature produced 11/16, but only five unique sequences, six exact input repeats, five infeasible sequences, and no improvement.
- The one new feasible sequence in the default instruction run tied its start (different sequence, same objective).
- Therefore this is a successful integration check but not evidence of usable edit quality, and not evidence that any method is superior to another.

## Minimal follow-up proposal

Run the same fixed 16-prompt check against a repository SFT/MargE Pythia-410M checkpoint, then against a short local LoRA SFT diagnostic if no checkpoint is available. Keep the same eight starts, two candidates per start, batch size 1, strict parser, and separate oracle accounting. For a local LoRA diagnostic, use 500-1000 edit-pair examples, one epoch, LoRA rank 8-16, max length 256, gradient checkpointing, and batch 1 with gradient accumulation; estimate roughly 20-60 minutes on the RTX 3060 6GB, plus about 20 seconds for the 16-candidate evaluation. Do not start the full four-epoch SFT or nine-round MargE pipeline in this follow-up.

## Files

- `inputs.json`: eight starts and their reused scores.
- `generations_raw.jsonl`, `instruction/generations_raw.jsonl`, `instruction_lowtemp/generations_raw.jsonl`: prompts, raw outputs, parsed sequences, parse flags.
- `candidates_scored.jsonl` and the two subdirectory versions: oracle scores and relations.
- `generation_summary.json`, `instruction/generation_summary.json`, `instruction_lowtemp/generation_summary.json`: timings, VRAM, counts.
- `score_summary.json`, `instruction/score_summary.json`, `instruction_lowtemp/score_summary.json`: oracle accounting.
- `model_manifest.json`, `hardware.json`, `summary.json`: provenance and aggregate summary.
