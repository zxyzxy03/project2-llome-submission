# Repeated-seed summary

Three new search seeds on the same f2 instance: 20261214, 20261215, 20261216.
They are search repetitions, not three task instances.

## Per-run metrics

| seed | arm | avg best gain | parse rate | feasible rate | copy rate | probe changed | probe reward delta | new calls | cache hits | parse failures | time (s) | peak VRAM (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261214 | no_update | 0 | 0.9930 | 0.9648 | 0.8812 | 0 | 0 | 86 | 1201 | 9 | 283.23 | 2276.1 |
| 20261214 | fixed_gaussian_es | 0 | 0.9930 | 0.9664 | 0.8875 | 0 | 0 | 84 | 1203 | 9 | 267.79 | 2276.4 |
| 20261214 | adaptive_diagonal_es | 0 | 0.9930 | 0.9664 | 0.8875 | 0 | 0 | 84 | 1203 | 9 | 270.99 | 2277.0 |
| 20261215 | no_update | 0 | 0.9938 | 0.9648 | 0.8875 | 0 | 0 | 92 | 1196 | 8 | 277.80 | 2276.1 |
| 20261215 | fixed_gaussian_es | 0 | 0.9945 | 0.9656 | 0.8906 | 0 | 0 | 89 | 1200 | 7 | 274.70 | 2276.4 |
| 20261215 | adaptive_diagonal_es | 0 | 0.9945 | 0.9656 | 0.8906 | 0 | 0 | 89 | 1200 | 7 | 273.79 | 2277.0 |
| 20261216 | no_update | 0 | 0.9914 | 0.9609 | 0.8883 | 0 | 0 | 93 | 1192 | 11 | 272.28 | 2276.1 |
| 20261216 | fixed_gaussian_es | 0 | 0.9914 | 0.9609 | 0.8938 | 0 | 0 | 91 | 1194 | 11 | 254.26 | 2276.4 |
| 20261216 | adaptive_diagonal_es | 0 | 0.9914 | 0.9609 | 0.8938 | 0 | 0 | 91 | 1194 | 11 | 276.40 | 2277.0 |

## Mean best gain by start (averaged over three seeds)

| start | start fitness | no_update | fixed | adaptive |
|---:|---:|---:|---:|---:|
| 0 | 1 | 0 | 0 | 0 |
| 1 | 0.75 | 0 | 0 | 0 |
| 2 | 0.5625 | 0 | 0 | 0 |
| 3 | 0.421875 | 0 | 0 | 0 |
| 4 | 0.375 | 0 | 0 | 0 |
| 5 | 0.28125 | 0 | 0 | 0 |
| 6 | 0.1875 | 0 | 0 | 0 |
| 7 | 0.09375 | 0 | 0 | 0 |

## Probe outputs

| seed | arm | initial mean | final mean | delta | changed outputs | initial copies | final copies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20261214 | no_update | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261214 | fixed_gaussian_es | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261214 | adaptive_diagonal_es | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261215 | no_update | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261215 | fixed_gaussian_es | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261215 | adaptive_diagonal_es | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261216 | no_update | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261216 | fixed_gaussian_es | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |
| 20261216 | adaptive_diagonal_es | 0.368652 | 0.368652 | 0 | 0 | 8 | 8 |

## Totals

- Attempts: 11664
- New calls: 799
- Cache hits: 10783
- Parse failures: 82
- Start 0 is already optimal; copying it is not counted as search success.
- `best - mean` is descriptive only and is not summed as a causal selection gain.
