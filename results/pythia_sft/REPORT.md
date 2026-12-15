# Small LoRA SFT diagnostic: base vs SFT Pythia-410M

## Scope

This is a small diagnostic of LLM edit generation on one fixed Ehrlich f2
instance (`random_seed=50494`). It is **not** a full LLOME reproduction, not a
multi-round SFT/MargE pipeline, and not a tuned method result. The adapter was
trained once with a prespecified configuration and evaluated once; no
temperature, checkpoint, or hyperparameter search was performed on the
evaluation results.

## Data

- Evaluation starts: 32 distinct feasible sequences selected deterministically
  (evenly spaced by objective) from an already-scored f2 history. Their
  objectives span `-0.421875` to `-0.00390625` (median `-0.298828125`). No new
  oracle call was made to select them.
- Training pairs: **491** deduplicated strict-improvement edit pairs
  (`target_objective < source_objective`, both feasible), built from 376000
  already-scored history rows across four same-instance f2 histories
  (`f2_plateau`, `f2_adaptive_es`, `f2_local_search`, `f2_final`).
  All 491 pairs have Hamming distance 1; the objective gain ranges from
  `0.0078125` to `0.375` (median `0.046875`).
- The 32 evaluation starts were reserved before pair construction. Rows whose
  source or target was a reserved start were excluded; the manifest records
  **0** reserved starts on either side of the 491 selected pairs.
- Ties were never used as improvements. No oracle call was made to manufacture
  training data.

Prompt and target serialization follow the repository edit-pair format:

```text
<inc> [source sequence]
[target sequence]
```

The prompt comes from `our_codes/es_only/policy.py:prompt`. The label mask
follows `es_only.policy.train_sft`: the prompt tokens are `-100`, the target
tokens (including appended EOS) are supervised.

## Training

| Item | Value |
|---|---|
| Base model | `EleutherAI/pythia-410m`, revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` |
| LoRA | rank 8, alpha 16, dropout 0.0, target `query_key_value`, bias none |
| Trainable parameters | 786432 / 406120448 (0.1936%) |
| Epochs | 1 |
| Batch / accumulation | 1 / 8 |
| Learning rate | `1e-4` |
| Optimizer | AdamW, gradient clip 1.0 |
| `max_len` | **135** (actual maximum; every pair was 135 tokens; no truncation) |
| Microsteps / optimizer steps | 491 / 62 |
| Mean / final / last-8 loss | `0.16324` / `0.10189` / `0.12333` |
| Training time | 35.63 s (37.02 s including model setup) |
| Peak VRAM | 1933.4 MiB allocated, 1960.0 MiB reserved |
| Saved adapter | `training/adapter/` (3.15 MB safetensors; weights are not in the review ZIP) |

## Evaluation

The same 32 starts, prompts, parser (`es_only.core.parse_sequence`, dim=32,
states=32), greedy generation settings, and one candidate per start per model
were used for both variants: `do_sample=false`, `num_beams=1`,
`num_return_sequences=1`, `max_new_tokens=128`, stop at the first closing
bracket. The only difference is the LoRA adapter.

Rates are over **all 32 attempts per variant**, not conditioned on parsed
outputs. Feasible objective values use the same f2 oracle and cached scores.

| Metric | Base Pythia-410M | LoRA SFT |
|---|---:|---:|
| Attempts | 32 | 32 |
| Parse successes | 0 | 32 |
| Parse failures | 32 | 0 |
| Parse rate | 0.000 | 1.000 |
| Feasible candidates | 0 | 32 |
| Feasibility rate (all attempts) | 0.000 | 1.000 |
| Strict improvements | 0 | 0 |
| Strict-improvement rate (all attempts) | 0.000 | 0.000 |
| Ties | 0 | 32 |
| Parsed infeasible | 0 | 0 |
| Copied input | 0 | 32 |
| Copied-input rate (all attempts) | 0.000 | 1.000 |
| Mean real fitness gain (all attempts; no candidate = 0) | 0.000 | 0.000 |
| Mean fitness gain over feasible | n/a | 0.000 |
| New oracle calls | 0 | 0 |
| Cache hits for parsed candidates | 0 | 32 |

Generation took 9.49 s for base and 5.34 s for SFT (14.83 s total); scoring took
0.0036 s. Peak generation VRAM was 2246.2 MiB for base and 2089.4 MiB for SFT.
The 32 start scores were reused for both attempts (32 unique sequences, 64
attempts). The 32 SFT outputs were copies of their inputs and therefore cache
hits; `oracle_events.jsonl` is empty, so the new-oracle-call count is **0**.

## Interpretation

- The base model did not produce a parseable sequence in any of the 32 tries.
- The SFT adapter learned the output format: 32/32 parses. But every SFT output
  copied its input exactly. All 32 feasible outcomes are **ties**, not
  improvements; the real fitness gain is zero.
- The diagnostic therefore shows a format/behavior effect only. It gives no
  evidence that SFT improves edit quality or beats either ES baseline.
- The negative result is preserved; the adapter was not retrained or selected
  based on these results.

## Limitations

- One f2 instance and one fixed set of 32 starts; the starts are not an
  independent task sample.
- One adapter and one configuration; no hyperparameter search was allowed.
- The base output is mostly unparsable, so the base-vs-SFT comparison is
  dominated by format failure rather than edit quality.
- This is a minimal generation check, not a full reproduction of the course
  pipeline or a demonstration of method superiority.

## Artifacts and reproduction

- `data_manifest.json`, `eval_starts.json`, `train_pairs.jsonl`
- `training/train_config.json`, `training/training_log.json`,
  `training/loss_curve.csv`, `training/adapter/adapter_config.json`
- `generations_base.jsonl`, `generations_sft.jsonl`,
  `generation_summary_base.json`, `generation_summary_sft.json`
- `evaluation_results.jsonl`, `evaluation_summary.json`, `oracle_events.jsonl`

Commands (from the project root; training/evaluation used `.venv_llm410`,
scoring used `.venv`):

```powershell
.venv\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m_sft\prepare_sft_data.py `
  --eval-history f2_final_seed100_random_sideways_history.csv `
  --train-history f2_plateau_history.csv f2_adaptive_es_history.csv f2_local_search_history.csv f2_final_history.csv `
  --output-dir final_confirmation\minimal_410m_sft --starts 32 --max-pairs 500

.venv_llm410\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m_sft\train_lora_sft.py `
  --data-dir final_confirmation\minimal_410m_sft `
  --base-model project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --output-dir final_confirmation\minimal_410m_sft\training `
  --model-manifest final_confirmation\minimal_410m\model_manifest.json

.venv_llm410\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m_sft\evaluate_generation.py `
  --variant base --starts final_confirmation\minimal_410m_sft\eval_starts.json `
  --base-model project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --output final_confirmation\minimal_410m_sft\generations_base.jsonl `
  --summary final_confirmation\minimal_410m_sft\generation_summary_base.json --batch-size 8

.venv_llm410\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m_sft\evaluate_generation.py `
  --variant sft --starts final_confirmation\minimal_410m_sft\eval_starts.json `
  --base-model project2_6617_extracted\Project2-6617-changes-acceleration\models\EleutherAI\pythia-410m `
  --adapter final_confirmation\minimal_410m_sft\training\adapter `
  --output final_confirmation\minimal_410m_sft\generations_sft.jsonl `
  --summary final_confirmation\minimal_410m_sft\generation_summary_sft.json --batch-size 8

.venv\Scripts\python.exe project2_6617_extracted\Project2-6617-changes-acceleration\our_codes\minimal_410m_sft\score_evaluation.py `
  --data-dir final_confirmation\minimal_410m_sft --output-dir final_confirmation\minimal_410m_sft
```
