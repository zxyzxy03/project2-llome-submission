# Project 2 English report draft

## My contribution

My contribution in this project is the work documented in this review bundle:

- I built the read-only provenance and accounting audit for the Ehrlich f2
  direct sequence-search runs, and I framed the 2026-12-07 ten-seed run as an
  **additional-ten-seed evaluation**, not as an independently proven final
  confirmation.
- I ran and analyzed the f2 direct sequence-search comparison of random search,
  fixed Gaussian ES, and adaptive diagonal ES, including the per-seed and
  pairwise tables.
- I ran the small Pythia-410M LoRA SFT diagnostic on 491 strict-improvement
  edit pairs and evaluated base vs SFT on 32 fixed starts.
- I implemented the inner-loop generation-distribution ES adapter, its
  fixed/adaptive/no-update arms, the isolated start selection, the oracle
  accounting, and the repeated-seed runs.

I reused shared repository infrastructure but did not modify
`llome-replication/`. I do not include other students' ES results as my own
contribution.

## 1. Direct sequence search on f2

The direct sequence-search study compares three methods on the fixed Ehrlich
f2 instance (`random_seed=50494`):

- random search with sideways acceptance;
- fixed Gaussian ES;
- adaptive diagonal ES.

On the ten additional search seeds (search seeds 100-109, same instance), the
mean best objective was:

| method | mean best objective | std | median | optimal count |
|---|---:|---:|---:|---:|
| random | -0.735938 | 0.210464 | -0.750000 | 3 |
| fixed Gaussian ES | -0.545703 | 0.181584 | -0.460938 | 0 |
| adaptive diagonal ES | -0.725000 | 0.191395 | -0.750000 | 2 |

Lower is better. Adaptive vs random was mixed: 3/1/6 (A better/tie/B better),
mean delta `+0.010937`, median delta `-0.164062`. The development run had
adaptive worse than both baselines. The result is therefore not evidence that
adaptive diagonal ES is stably superior.

These are search-RNG repetitions on one f2 instance, not ten task instances.
The provenance audit retains the results but uses the conservative label
"additional-ten-seed evaluation" because an independent pre-evaluation freeze
and a no-post-result-tuning process cannot be proven from internal timestamps
alone. Search start 0 in the later LLM diagnostic is already optimal; copying
an optimal input is not counted as a new optimum.

## 2. Pythia-410M SFT diagnostic

The SFT diagnostic used:

- Pythia-410M revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`;
- 491 deduplicated strict-improvement edit pairs;
- 32 reserved feasible evaluation starts, with no exact overlap;
- one epoch, LoRA rank 8, batch 1, gradient accumulation 8, learning rate
  `1e-4`;
- `max_len=135` from real token lengths, with no truncation;
- loss only on target tokens.

Training took 35.63 s and peaked at 1933.4 MiB VRAM.

| metric over 32 attempts | base | SFT |
|---|---:|---:|
| parse rate | 0.000 | 1.000 |
| feasibility rate | 0.000 | 1.000 |
| strict-improvement rate | 0.000 | 0.000 |
| copied-input rate | 0.000 | 1.000 |
| ties | 0 | 32 |
| mean real fitness gain | 0.000 | 0.000 |

The SFT adapter learned the output format but copied every input. It did not
improve edit quality. Evaluation made 0 new oracle calls: the 32 parsed
candidates were cache hits and the 32 start scores were reused for 64 attempts.
This is a negative diagnostic result, not a tuned method result.

## 3. LLM generation-distribution ES

I connected an ES loop to the inner-loop candidate-generation view of the
shared `iterative_generation.py` entry point. This optimizes the LLM generation
distribution; it is not a completion of the full LLOME pipeline.

Setup:

- same Pythia-410M and the same trained LoRA adapter;
- adapter active and frozen;
- 76800 searchable parameters: output-head task-token rows plus final
  LayerNorm;
- 8 search starts and 8 separate probe starts, all isolated by Hamming
  distance at least 4 from every SFT training pair and at least 4 from each
  other;
- 20 ES steps, 8 prompts per step, 4 antithetic directions, greedy generation,
  `max_new_tokens=128`;
- 1280 search candidates plus 16 probe candidates per arm;
- arms: no update (perturb but do not retain), fixed Gaussian ES, adaptive
  diagonal ES.

The mean-gradient estimate is the antithetic estimator. The adaptive
log-sigma estimator uses the leave-one-direction-out baseline:

```text
q_i = (r̄⁺_i + r̄⁻_i) / 2
b_minus_i = Σ_{j≠i} q_j / (D - 1)
g_logσ = mean_i((q_i - b_minus_i) * (z_i ⊙ z_i - 1))
```

The original single-seed formal run had 3888 attempts: 271 new oracle calls,
3602 cache hits (3554 search + 48 probe), and 15 parse failures. Its per-start
best gain was 0 for seven starts and 0.09375 for start 6, in all arms. Start 0
was already optimal; the first reward-1 candidate copied it.

I then ran three additional search seeds (20261214, 20261215, 20261216) with the
same adapter, instance, starts, settings, and estimators. All nine runs
completed and validated:

- 11664 candidate attempts;
- 799 new oracle calls;
- 10783 cache hits;
- 82 parse failures.

Across the three new seeds, the average per-start best gain was 0 for every
arm and every start. The paired best-gain difference relative to `no_update`
was 0 in all 48 start comparisons. Every probe output, initial and final, was a
copy of its input; probe output changes were 0 and probe reward changes were 0.
Fixed and adaptive had small copy-rate differences from `no_update`, but no
best-gain difference.

`best - mean` is reported only as a descriptive statistic. It is not a causal
selection gain and is not summed into a total benefit.

## 4. Overall conclusion

The evidence in this project is mostly negative:

- direct sequence search: adaptive diagonal ES is not consistently better than
  random or fixed ES;
- SFT: the adapter learns format but copies inputs and yields no strict
  improvements;
- LLM generation-distribution ES: parameter updates did not change greedy
  probe outputs within the fixed budget, and repeated seeds produced zero
  per-start best gain.

There is no basis for claiming a new optimum, stable superiority, or a full
LLOME reproduction.

## 5. Limitations and missing work

- All experiments use one f2 instance; the multiple seeds are search
  repetitions, not multiple task instances.
- There is no multi-instance validation.
- The SFT diagnostic uses one adapter and one fixed configuration.
- The generation-distribution ES study uses one adapter, one model, one start
  set, and a small fixed budget.
- The full multi-round LLOME pipeline, MargE training, and outer-loop
  reproduction were not completed.
- No temperature or hyperparameter search was performed on evaluation results.

## 6. Artifact map

- `TIMELINE.md`: provenance timeline and proof limits.
- `final_audit/`: read-only verification, per-seed tables, hashes.
- `minimal_410m_sft/REPORT.md`: SFT diagnostic.
- `inner_loop_es/REPORT.md`: generation-distribution ES report.
- `inner_loop_es/repeats/analysis/`: repeated-seed metrics and pairwise tables.
- `project2_review.zip`: review package without model weights or environments.
