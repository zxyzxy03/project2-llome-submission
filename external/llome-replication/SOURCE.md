# Shared LLOME replication dependency

This directory does not contain the shared `llome-replication` source.

- Source: `Project2-6617-changes-acceleration/llome-replication`
- Recorded upstream commit: `c15ef89dba98193110eda2b000c9cd30a73f3fd3`
- License: MIT, Copyright (c) 2025 Roche (see `LICENSE`)
- Relevant entry point: `iterative_generation.py::run_iterative_generation`
- Why not bundled: it is a shared external repository and is not my code.

The submission reimplements only the minimal inner-loop interface needed to
study the generation distribution, using the prompt format documented in
`src/inner_loop_es/shared_adapter.py`.
