# Final and development compact tables

## Final per-seed best objective (seeds 100-109)

| seed | random | fixed Gaussian ES | adaptive diagonal ES |
|---:|---:|---:|---:|
| 100 | -0.421875 | -0.750000 | -0.562500 |
| 101 | -0.562500 | -0.750000 | -0.750000 |
| 102 | -0.750000 | -0.421875 | -1.000000 |
| 103 | -0.562500 | -0.750000 | -0.750000 |
| 104 | -1.000000 | -0.750000 | -0.750000 |
| 105 | -1.000000 | -0.421875 | -0.375000 |
| 106 | -1.000000 | -0.316406 | -0.562500 |
| 107 | -0.750000 | -0.500000 | -0.750000 |
| 108 | -0.750000 | -0.421875 | -1.000000 |
| 109 | -0.562500 | -0.375000 | -0.750000 |

## Final aggregate

| method | n | mean best | std best | median best | objective=-1 count | mean regret | mean feasible | mean duplicate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 10 | -0.735938 | 0.210464 | -0.750000 | 3 | 0.264062 | 0.621540 | 0.004700 |
| fixed | 10 | -0.545703 | 0.181584 | -0.460938 | 0 | 0.454297 | 0.639240 | 0.006360 |
| adaptive | 10 | -0.725000 | 0.191395 | -0.750000 | 2 | 0.275000 | 0.668560 | 0.009300 |

## Final pairwise comparisons

| comparison | n | A better | tie | B better | mean delta best (B-A) | median delta best | mean delta feasible | mean delta duplicate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_sideways_vs_fixed_gaussian_es_sideways | 10 | 7 | 0 | 3 | 0.190234 | 0.250000 | 0.017700 | 0.001660 |
| random_sideways_vs_adaptive_diagonal_es_sideways | 10 | 3 | 1 | 6 | 0.010937 | -0.164062 | 0.047020 | 0.004600 |
| fixed_gaussian_es_sideways_vs_adaptive_diagonal_es_sideways | 10 | 2 | 3 | 5 | -0.179297 | -0.123047 | 0.029320 | 0.002940 |

## Development aggregate (seeds 42-46; separate)

| method | n | mean best | std best | median best | objective=-1 count | mean feasible | mean duplicate |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 5 | -0.796875 | 0.282549 | -1.000000 | 3 | 0.626360 | 0.004400 |
| fixed | 5 | -0.712500 | 0.195656 | -0.750000 | 1 | 0.639080 | 0.006280 |
| adaptive | 5 | -0.500781 | 0.106563 | -0.562500 | 0 | 0.671200 | 0.010040 |

Lower objective is better. Final and development are search-RNG repeats on the same f2 instance, not separate task instances.
