# Code differences from the recorded project

The submitted code is copied from the working project. There is one small
path-resolution compatibility change, and no change to any estimator,
generation setting, budget, or training logic.

## Path resolution only

In the working project, three scripts computed the project root as
`Path(__file__).resolve().parents[4]`. That layout does not hold when the code
is placed under `src/` in this standalone repository.

The submitted copies of:

- `src/inner_loop_es/inner_loop.py`
- `src/inner_loop_es/run_repeats.py`
- `src/pythia_sft/score_evaluation.py`

now use:

```python
PROJECT_ROOT = Path(
    os.environ.get("PROJECT2_ROOT", Path(__file__).resolve().parents[4])
).resolve()
```

The fallback is the original expression. For this repository layout, set:

```powershell
$env:PROJECT2_ROOT = (Get-Location).Path
```

No recorded result was regenerated. This change does not alter model
parameters, candidate generation, rewards, estimators, or oracle accounting.

## Import paths

The shared `es_only` interface is under `external/our_codes/es_only`, and the
f2 implementation is under `src/direct_sequence_search`. A replay should set:

```powershell
$env:PYTHONPATH = "src;src/direct_sequence_search;external/our_codes"
```

The `inner_loop_es` config also needs `oracle.f2_root` set to
`src/direct_sequence_search` (or an absolute path) so the oracle subprocess can
import `f2_plateau_search`.
