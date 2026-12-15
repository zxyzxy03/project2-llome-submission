# Provenance timeline: the ten extra search seeds

This note resolves the earlier contradiction between
`final_confirmation_not_run=true` and the existing 2026-12-07 final artifacts.
It is a read-only audit: it makes no f2 calls and does not rerun the final
evaluation.

## Terminology

The historical files use the name "final confirmation".  In this review bundle
that name is preserved only as a filename.  The evidence below is not strong
enough to call the run an independent final confirmation, so the conservative
label is **"an evaluation of ten additional search seeds"**
("额外十个搜索种子的评估").  All results are retained unchanged.

## Four different times

| Time | Recorded value | Evidence | What it does and does not prove |
|---|---|---|---|
| Configuration freeze | 2026-12-07 14:51:57Z created; 14:52:22Z last write | `f2_final_config.json` file metadata; canonical frozen hash `43cf28e9...b3040` | The config existed before the run. It does not by itself prove that no earlier result-dependent choice was made. |
| Frozen-config self-check | 2026-12-07 14:52:04Z created; 14:52:28Z last write | `f2_final_selfcheck.json`; it records the same canonical config hash and code hashes | The runner verified the config/code hashes before the first run checkpoint. It is internal evidence, not an external timestamp. |
| Actual execution | 2026-12-07 14:52:57Z to 14:57:03Z wall clock | `f2_final_run.log` file times; 30 per-run `created_utc` values span 14:53:08Z-14:56:57Z; sum of per-run `elapsed_sec` is 226.03 s | The 30 runs were executed in this interval. The ledger invocation is timestamped 14:56:57Z with 150000 new calls. |
| First result viewed | **Not recorded** | No view/interaction log exists. Earliest automatic result artifact: 14:56:59Z; report file created 14:57:03Z; report last edited 15:21:31Z | The exact first human view time is unknown and is not claimed. The earlier stale status at 14:35:26Z predates the run. |
| Current archive | 2026-12-13 | `final_confirmation/` assembled 02:08-02:28; SFT diagnostic 03:44-03:49; review ZIP generated afterwards | This is the review/archive time, not the experiment time. |

## Why the earlier report said `final_confirmation_not_run=true`

`f2_adaptive_es_call_account.json` was last written at
**2026-12-07 14:35:26Z**.  Its `final_confirmation.status` is `not_run`.
The frozen final config was created at **14:51:57Z**, the final run started at
**14:52:57Z**, and the ledger recorded the completed 150000 calls at
**14:56:57Z**.  The `not_run` entry is therefore a stale development-round
status written before the final-phase run; it is not a statement about the
later artifacts.  The existence of the later run does not depend on file
modification times alone: the 30 per-run checkpoints, the ledger, and the
validation all agree on 30 runs and 150000 calls.

## What is proven and what is not

Proven from internal records:

- The final config has a canonical frozen hash and the self-check recorded the
  same hash before the run.
- Every validated final checkpoint carries the frozen config hash; the
  read-only audit reports 30 runs, 150000 history rows, and one ledger
  invocation with 150000 new calls.
- No `f2_final_repair_log.json` exists, so there is no recorded refreeze after
  an intentional repair.
- The earlier `not_run` status predates the final run.

Not proven:

- That a human had not seen related development results before freezing.
- That no manual tuning or selection happened after results were viewed.
- An exact first-view time.

Filesystem timestamps and internal hashes can be edited by someone with access,
and there is no external append-only timestamp or view log.  For that reason the
results are kept, but they are labeled as an additional-ten-seed evaluation
rather than an independent final confirmation.

## Related files

- `../f2_adaptive_es_call_account.json` (stale `not_run` status)
- `../f2_final_config.json` (frozen config)
- `../f2_final_selfcheck.json` (pre-run hash check)
- `../f2_final_call_ledger.json` (150000-call invocation)
- `../f2_final_run.log` (runner output)
- `../f2_final_seed*_meta.json` (per-run `created_utc` and elapsed time)
- `verification.json` (read-only final-artifact audit)
