# Project 2 review bundle

This bundle contains the added/modified code, configuration snapshots,
per-seed tables, the historical final report, provenance timeline, the small
Pythia-410M LoRA SFT diagnostic, key curves, and call accounting.

It does **not** contain model weights, virtual environments, caches,
credentials, or the shared `llome-replication/` repository.

## Headline results

### Ten additional search seeds on the same f2 instance

These are search-RNG repetitions on one fixed f2 instance
(`random_seed=50494`), not ten different task instances.  The historical files
call this a "final confirmation"; the conservative label in this bundle is
**"an evaluation of ten additional search seeds"** because independent
pre-evaluation freezing and no-post-result-tuning cannot be proven.  See
`TIMELINE.md`.

| method | n | mean best objective | std | median | objective=-1 |
|---|---:|---:|---:|---:|---:|
| random | 10 | -0.735938 | 0.210464 | -0.750000 | 3 |
| fixed Gaussian ES | 10 | -0.545703 | 0.181584 | -0.460938 | 0 |
| adaptive diagonal ES | 10 | -0.725000 | 0.191395 | -0.750000 | 2 |

Pairwise counts (A better / tie / B better):

- random vs fixed: 7 / 0 / 3 (mean delta B-A `+0.190234`)
- random vs adaptive: 3 / 1 / 6 (mean delta B-A `+0.010937`, median `-0.164062`)
- fixed vs adaptive: 2 / 3 / 5 (mean delta B-A `-0.179297`)

Lower objective is better.  Negative delta means B is better on average.  The
adaptive-vs-random comparison is mixed: the mean delta is near zero while the
median favors adaptive.

### Small LoRA SFT diagnostic (Pythia-410M)

Fixed configuration: 491 deduplicated strict-improvement edit pairs, 32
reserved feasible starts (0 overlap), 1 epoch, LoRA rank 8, batch 1,
accumulation 8, learning rate `1e-4`, `max_len=135` with no truncation.
Training took 35.63 s and peaked at 1933.4 MiB VRAM.

| metric over all 32 attempts | base | LoRA SFT |
|---|---:|---:|
| parse rate | 0.000 | 1.000 |
| feasibility rate | 0.000 | 1.000 |
| strict-improvement rate | 0.000 | 0.000 |
| copied-input rate | 0.000 | 1.000 |
| ties | 0 | 32 |
| mean real fitness gain | 0.000 | 0.000 |

The SFT adapter learned the output format, but every parsed output copied the
input exactly.  All 32 feasible outcomes are ties, not improvements.  The
diagnostic provides no evidence of edit-quality improvement.  It made **0 new
oracle calls**; the 32 parsed candidates were cache hits and the 32 start
scores were reused for 64 attempts.

### Inner-loop generation-distribution ES

A separate 20-step, three-arm diagnostic optimized the inner-loop generation
distribution of the same Pythia-410M + adapter policy over 76800 selected
parameters (output-head task rows + final LayerNorm). The adapter stayed active
and frozen. The arms were `no_update` (perturb but do not retain an update),
fixed Gaussian ES, and adaptive diagonal ES with a leave-one-direction-out
log-sigma baseline.

- 8 search starts and 8 separate probe starts, all isolated: minimum Hamming
  distance 4 from every SFT training pair and 21 pairwise.
- 1280 search candidates + 16 probe candidates per arm; 3888 attempts total.
- Actual oracle accounting: 271 new calls (193 feasible, 78 infeasible),
  3602 cache hits (3554 search + 48 probe), 15 parse failures.
- Three additional search seeds (20261214-16) completed 9 runs and 11664
  attempts: 799 new calls, 10783 cache hits, 82 parse failures. Average per-start
  best gain was 0 for every arm and start; paired best-gain differences versus
  `no_update` were 0 in all 48 start comparisons. Every probe output copied its
  input.
- Probe parameter-update delta was **0.0** for all three arms; every probe
  output (initial and final) was a copy of its input and did not change.
- Search start 0 was already optimal (fitness 1.0). The first reward-1 candidate
  copied that input, so it is not a newly discovered optimum. Overall maximum
  reward is supplementary only; the main per-start table uses best gain.
- Per-start best gain was 0 for seven starts and 0.09375 for start 6, in all
  three arms.
- Fixed/adaptive each had 10/1280 corresponding search candidates different
  from `no_update`; fixed and adaptive were identical (0/1280 differences).
- `best - mean` is descriptive only and is not summed as a total benefit.
- The result is a zero/negative result; it does not demonstrate method
  superiority. See `inner_loop_es/REPORT.md`.

## Main files

- `TIMELINE.md`: config-freeze, execution, first-view, and archive times, with
  what is and is not proven.
- `ENGLISH_REPORT_DRAFT.md`: English draft with personal contribution first and
  the three workstreams separated.
- `PROGRESS.md`: consolidated progress notes and result paths.
- `final_audit/`: read-only verification, compact per-seed table, provenance,
  hashes, and the archive README.
- `configs/`: final frozen config and development frozen config.
- `final_results/`: per-seed/aggregate/pairwise CSVs, historical final report,
  validation, call account/ledger, sigma summary, and key curves.
- `sft/`: data manifest, evaluation starts, training pairs, training config and
  logs, adapter config (not weights), base/SFT generations, evaluation summary,
  oracle events, report, and dependency notes.
- `inner_loop_es/`: inner-loop ES code/config provenance, isolated starts,
  pilot, formal three-arm results, oracle journals, checkpoints, checks, and
  report.
- `code/our_codes/`: the newly added diagnostic scripts only.
- `pythia_minimal_410m/`: earlier load/generation check report and hardware
  snapshot.
- `checksums/SHA256SUMS.txt`: hashes of the bundle files.

## Important limitations

- All searches and diagnostics use one f2 instance; there is no cross-instance
  claim.
- The ten-seed evaluation is not an independent final confirmation.
- The SFT diagnostic is a single fixed configuration on 32 fixed starts, not a
  full course-pipeline reproduction and not evidence of method superiority.
- Other students' ES experiments are not included or counted as this project's
  contribution.
- No full SFT, MargE, vLLM, or multi-round pipeline was run in this bundle.
