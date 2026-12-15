# External and shared components

This directory contains only the shared components needed to import the
submitted code. They are **not** my contribution.

## `our_codes/es_only`

Minimal copy of the shared `es_only` package interface used by `inner_loop_es`
and the SFT diagnostic:

```text
__init__.py  sha256 8d6edd5e2144219a80f20436647aa3244a052f3ee7c27059f959d92941d72ac7
core.py      sha256 4c3bd38c118c604b1f8994b106158c9aa916d31b23c12b7c94ee08fb9876b557
policy.py    sha256 aa799579546fbe26fe895bfe0dfb85ea38e72bc379088b870adc46cffdb65a52
```

Source: shared course repository `Project2-6617-changes-acceleration/our_codes/es_only`.
No separate license file was present in that package. All rights remain with
the original authors; it is included unmodified only to satisfy imports.

## `llome-replication`

The shared LLOME replication code is an external dependency and is **not**
included in this submission. Its MIT license is copied in
`external/llome-replication/LICENSE` (Copyright (c) 2025 Roche). The inner-loop
entry point referenced by the report is
`llome-replication/iterative_generation.py`.

Upstream commit recorded in the f2 configuration:
`c15ef89dba98193110eda2b000c9cd30a73f3fd3`.

## Pythia-410M

`EleutherAI/pythia-410m` is an external model dependency, revision
`9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`. Model weights are not included.
