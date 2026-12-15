# Project 2 submission: LLOME on Ehrlich f2, SFT, and generation-distribution ES

This is an independent course-code submission assembled from the existing
project results. It was not produced by rerunning experiments.

Key documents: [English report draft](docs/ENGLISH_REPORT_DRAFT.md),
[timeline](docs/TIMELINE.md), [direct-search report](results/direct_sequence_search/final_report.md),
[Pythia minimal check](results/pythia_minimal/REPORT.md),
[SFT diagnostic](results/pythia_sft/REPORT.md),
[inner-loop ES report](results/inner_loop_es/REPORT.md), and
[repeated-seed summary](results/inner_loop_es/repeats/SUMMARY.md).

## My contribution

My contribution is the code and analysis in `src/`, the result summaries in
`results/`, and the reports in `docs/`. I reused shared course infrastructure
but did not modify `llome-replication/`, and I do not present other students'
code or experimental results as my own.

The work has three distinct parts:

1. **Direct sequence search on f2**: random search, fixed Gaussian ES, and
   adaptive diagonal ES.
2. **Pythia-410M generation checks and LoRA SFT diagnostic**.
3. **LLM generation-distribution ES**: an inner-loop ES integration with
   `no_update`, fixed Gaussian, and adaptive diagonal arms, plus repeated
   search seeds.

## Repository layout

```text
src/
  direct_sequence_search/   f2 search, adaptive estimator, final runner, gradient checks
  pythia_minimal/           minimal Pythia-410M generation/score check
  pythia_sft/               edit-pair data, LoRA SFT, base-vs-SFT evaluation
  inner_loop_es/            inner-loop generation-distribution ES and repeats
  audit/                    read-only verification and summary utilities
configs/                    frozen final/development configs and inner-loop config
dependencies/               direct dependency pins and environment snapshot
external/                   minimal shared es_only interface + LLOME license/notice
results/                    compact result tables, summaries, oracle journals
docs/                       timeline, English draft, progress, provenance
audit/                      final-artifact verification and provenance JSON
```

## Report-to-code-to-results map

| Report part | Code | Results |
|---|---|---|
| Direct f2 sequence search | `src/direct_sequence_search/` | `results/direct_sequence_search/` |
| Ten additional search seeds | `src/direct_sequence_search/f2_final_confirm.py` | `results/direct_sequence_search/final_*.csv`, `final_report.md` |
| Read-only provenance audit | `src/audit/` | `audit/verification.json`, `docs/TIMELINE.md` |
| Pythia-410M minimal check | `src/pythia_minimal/` | `results/pythia_minimal/` |
| LoRA SFT diagnostic | `src/pythia_sft/` | `results/pythia_sft/` |
| Inner-loop ES, three arms | `src/inner_loop_es/` | `results/inner_loop_es/formal/` |
| Repeated search seeds | `src/inner_loop_es/run_repeats.py` | `results/inner_loop_es/repeats/` |
| Repeated-seed analysis | `src/inner_loop_es/analyze_repeats.py` | `results/inner_loop_es/repeats/analysis/` |

The English draft is `docs/ENGLISH_REPORT_DRAFT.md`; the consolidated review
summary is `docs/REVIEW_SUMMARY.md`.

## Environment installation

Two environments were kept separate. The course f2 environment already exists
in the project and is not recreated here.

### Pythia / LoRA environment

Python 3.11.7, CUDA 12.1:

```powershell
pip install torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r dependencies/llm410_requirements.txt
```

Direct pins: `dependencies/llm410_requirements.txt`.
The f2 environment's relevant packages are in
`dependencies/direct_search_environment.txt`.
Hardware and model revisions are in `dependencies/environment.md`.

## Model download

Pythia-410M weights and the trained adapter are **not** in this repository.
Download the pinned base model with:

```powershell
python src/pythia_minimal/download_model.py `
  --output-dir models/EleutherAI/pythia-410m `
  --manifest results/pythia_minimal/model_manifest.json
```

The pinned revision is `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`.
The trained LoRA adapter is also excluded as model weights. It can be obtained
from the review package
(`final_confirmation/minimal_410m_sft/training/adapter`) or retrained with the
SFT pipeline below.

## Reproduction commands

All commands assume the repository or the original project working directory
has the required data/model paths. Adjust paths in the JSON configs to your local
layout; the checked-in configs preserve the recorded paths.

For this standalone layout, set the path roots first:

```powershell
$env:PROJECT2_ROOT = (Get-Location).Path
$env:PYTHONPATH = "src;src/direct_sequence_search;external/our_codes"
```

Also set `oracle.f2_root` in the inner-loop config to
`src/direct_sequence_search` (or an absolute path). The only code difference
from the recorded project is this environment-variable fallback; see
`docs/CODE_DIFFERENCES.md`.

### Direct sequence search

```powershell
# Verify the frozen final artifacts without new f2 calls.
python src/direct_sequence_search/f2_final_confirm.py --mode selfcheck

# Rebuild the final tables/report from existing checkpoints.
python src/direct_sequence_search/f2_final_confirm.py --mode report
```

A full rerun of the ten-seed final phase is expensive and is not needed to read
the submitted results. The recorded commands are in `docs/PROGRESS.md`.

### Pythia-410M minimal check

```powershell
python src/pythia_minimal/prepare_inputs.py `
  --history f2_final_seed100_random_sideways_history.csv `
  --output results/pythia_minimal/inputs.json --count 8

python src/pythia_minimal/generate.py `
  --model models/EleutherAI/pythia-410m `
  --inputs results/pythia_minimal/inputs.json `
  --output-dir results/pythia_minimal/replay --prompt-style repo

python src/pythia_minimal/score.py `
  --generations results/pythia_minimal/replay/generations_raw.jsonl `
  --inputs results/pythia_minimal/inputs.json `
  --output-dir results/pythia_minimal/replay --f2-root .
```

### LoRA SFT diagnostic

```powershell
python src/pythia_sft/prepare_sft_data.py `
  --eval-history f2_final_seed100_random_sideways_history.csv `
  --train-history f2_plateau_history.csv f2_adaptive_es_history.csv `
  --output-dir results/pythia_sft/replay

python src/pythia_sft/train_lora_sft.py `
  --data-dir results/pythia_sft/replay `
  --base-model models/EleutherAI/pythia-410m `
  --output-dir results/pythia_sft/replay/training

python src/pythia_sft/evaluate_generation.py `
  --variant base --starts results/pythia_sft/replay/eval_starts.json `
  --base-model models/EleutherAI/pythia-410m `
  --output results/pythia_sft/replay/generations_base.jsonl

python src/pythia_sft/score_evaluation.py `
  --data-dir results/pythia_sft/replay --output-dir results/pythia_sft/replay
```

The recorded SFT run used 491 deduplicated strict-improvement pairs, 1 epoch,
LoRA rank 8, batch 1, gradient accumulation 8, and learning rate `1e-4`.

### Inner-loop generation-distribution ES

```powershell
$env:PYTHONPATH = "src;external/our_codes"

python -m inner_loop_es.select_starts `
  --history f2_final_history.csv `
  --training-pairs results/pythia_sft/train_pairs.jsonl `
  --output results/inner_loop_es/starts.json

python -m inner_loop_es.run_inner_loop_es `
  --config configs/inner_loop_es_f2.json `
  --arm no_update `
  --seed 20261214 `
  --out results/inner_loop_es/replay/seed_20261214/no_update

python -m inner_loop_es.run_repeats --seeds 20261214 20261215 20261216
python -m inner_loop_es.analyze_repeats `
  --root results/inner_loop_es/repeats `
  --starts results/inner_loop_es/starts.json `
  --output results/inner_loop_es/repeats/analysis
```

`configs/inner_loop_es_f2.json` and
`src/inner_loop_es/configs/inner_loop_es_f2.json` contain the recorded paths.
The `oracle_server.py` subprocess must run in the f2 environment, while the
model process runs in the Pythia environment.

## External/shared dependencies and attribution

- **LLOME replication**: shared course repository
  `llome-replication/`, external and not included. Recorded upstream commit
  `c15ef89dba98193110eda2b000c9cd30a73f3fd3`. MIT license, Copyright (c) 2025
  Roche: `external/llome-replication/LICENSE`. See
  `external/llome-replication/SOURCE.md`.
- **`es_only` interface**: minimal shared code copied unmodified from
  `our_codes/es_only` into `external/our_codes/es_only/` to satisfy imports.
  It is not my contribution. Source hashes are in `external/NOTICE.md`. No
  separate license file was present; all rights remain with the original
  authors.
- **Pythia-410M**: `EleutherAI/pythia-410m`, external Hugging Face model.
- **Holo / Botorch / PyTorch / Transformers / PEFT**: external pip packages,
  versions in `dependencies/`.

## Large files not packaged

These are intentionally excluded and must be obtained separately:

- Pythia-410M `model.safetensors` and tokenizer/config files (download above);
- the trained LoRA adapter weights (`adapter_model.safetensors`);
- virtual environments (`.venv`, `.venv_llm`, `.venv_llm410`);
- Hugging Face/Torch caches and credentials;
- binary ES `checkpoint.pt` files (they remain in the review package);
- the full 150000-row final f2 history (76 MB), the full sigma history, and
  other raw histories retained in `project2_review.zip`;
- the shared `llome-replication/` source tree.

## Actual scope and negative results

- All f2 work is on **one instance** (`random_seed=50494`). Multiple search
  seeds are repetitions on that instance, not multiple task instances.
- Direct sequence search: adaptive diagonal ES was not consistently better than
  random or fixed ES. Ten-seed means: random `-0.735938`, fixed `-0.545703`,
  adaptive `-0.725000` (lower is better).
- SFT diagnostic: the adapter parsed 32/32 outputs but copied the input 32/32
  times. Strict improvements: 0/32. It made 0 new oracle calls (all parsed
  candidates were cache hits).
- Inner-loop ES: the original seed found a best gain of `0.09375` only for
  start 6; the three repeated seeds had zero best gain for every start and arm.
  Probe outputs did not change and all copied their inputs. Start 0 is already
  optimal, and copying it is not counted as search success.
- No multi-instance validation was performed.
- The full multi-round LLOME pipeline, MargE training, and outer-loop
  reproduction were **not** completed.

## Licensing

The shared LLOME dependency is MIT-licensed (Roche). The minimal `es_only`
interface is included with attribution and without a separate license file.
My own submitted code has no additional license file in this draft repository.
