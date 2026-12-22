# Benchmark Summary (`bankai-auto-arima` vs `statsforecast` vs R `forecast`)

Speedups and memory ratios compare profiles with the **same approximation mode**. `Time` is end-to-end (conversion + fit/forecast + assembly); `Fit` is the pure engine time. `PSS` is the physical memory of the whole process tree. Speedups marked with `*` involve a run shorter than 1 s and are excluded from speedup ranges.

## Time and physical memory

| Dataset | Series | Threads | Method | Time (s) | Fit (s) | Series/s | vs sf | vs R | PSS (MiB) | cgroup peak (MiB) | RSS sum (MiB) | PSS saving vs sf |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m3_quarterly | 756 | 1 | `bankai_exact` | 7.839 | 7.800 | 96.4 | 15.75x | 11.02x | 87.8 | 163.3 | 115.9 | 2.33x |
| m3_quarterly | 756 | 1 | `r_exact` | 86.348 | 86.332 | 8.8 | 1.43x | — | 345.5 | 462.1 | 375.8 | 0.59x |
| m3_quarterly | 756 | 1 | `sf_exact` | 123.429 | 123.424 | 6.1 | — | 0.70x | 204.6 | 305.6 | 232.8 | — |
| m3_quarterly | 756 | 2 | `bankai_exact` | 4.147 | 4.108 | 182.3 | 14.97x | 10.63x | 87.8 | 462.1 | 115.9 | 2.57x |
| m3_quarterly | 756 | 2 | `r_exact` | 44.083 | 44.060 | 17.1 | 1.41x | — | 759.0 | 882.3 | 849.8 | 0.30x |
| m3_quarterly | 756 | 2 | `sf_exact` | 62.069 | 62.063 | 12.2 | — | 0.71x | 226.1 | 462.1 | 522.6 | — |
| m3_quarterly | 756 | 4 | `bankai_exact` | 2.336 | 2.297 | 323.6 | 13.20x | 9.94x | 88.3 | 882.3 | 117.3 | 2.87x |
| m3_quarterly | 756 | 4 | `r_exact` | 23.214 | 23.190 | 32.6 | 1.33x | — | 1173.3 | 1303.7 | 1330.3 | 0.22x |
| m3_quarterly | 756 | 4 | `sf_exact` | 30.847 | 30.841 | 24.5 | — | 0.75x | 253.8 | 882.3 | 822.6 | — |
| m3_quarterly | 756 | 8 | `bankai_exact` | 1.095 | 1.055 | 690.5 | 14.48x | 11.67x | 89.4 | 1303.7 | 117.7 | 3.31x |
| m3_quarterly | 756 | 8 | `r_exact` | 12.772 | 12.748 | 59.2 | 1.24x | — | 1754.2 | 1882.9 | 2293.8 | 0.17x |
| m3_quarterly | 756 | 8 | `sf_exact` | 15.855 | 15.849 | 47.7 | — | 0.81x | 295.5 | 1303.7 | 1417.8 | — |
| m3_quarterly | 756 | 16 | `bankai_exact` | 0.588 | 0.549 | 1286.0 | 14.18x* | 12.12x* | 90.4 | 1882.9 | 118.9 | 4.28x |
| m3_quarterly | 756 | 16 | `r_exact` | 7.127 | 7.103 | 106.1 | 1.17x | — | 2803.1 | 2963.5 | 4167.6 | 0.14x |
| m3_quarterly | 756 | 16 | `sf_exact` | 8.335 | 8.329 | 90.7 | — | 0.86x | 386.5 | 1882.9 | 2616.3 | — |
| m3_quarterly | 756 | 32 | `bankai_exact` | 0.422 | 0.383 | 1790.5 | 11.72x* | 10.83x* | 92.0 | 2963.5 | 119.5 | 6.17x |
| m3_quarterly | 756 | 32 | `r_exact` | 4.573 | 4.550 | 165.3 | 1.08x | — | 5150.3 | 5346.0 | 7871.3 | 0.11x |
| m3_quarterly | 756 | 32 | `sf_exact` | 4.950 | 4.944 | 152.7 | — | 0.92x | 567.6 | 2963.5 | 5012.0 | — |

## Accuracy and intervals (primary metric: MASE)

| Dataset | Method | MASE | p50 MASE | MSIS 80 | MSIS 95 | Cov. 80 | Cov. 95 | Native metric | NaN | Extreme |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| m3_quarterly | `bankai_exact` | 1.1910 | 0.8355 | 6.503 | 12.865 | 65.9% | 81.6% | sMAPE 10.02% · OWA 0.975 | 0 | 0 |
| m3_quarterly | `r_exact` | 1.1851 | 0.8299 | 6.420 | 12.436 | 66.4% | 82.6% | sMAPE 9.96% · OWA 0.970 | 0 | 0 |
| m3_quarterly | `sf_exact` | 1.1916 | 0.8230 | 6.507 | 12.548 | 66.3% | 81.4% | sMAPE 10.09% · OWA 0.979 | 0 | 0 |
| m3_quarterly | `bankai_exact` | 1.1910 | 0.8355 | 6.503 | 12.865 | 65.9% | 81.6% | sMAPE 10.02% · OWA 0.975 | 0 | 0 |
| m3_quarterly | `r_exact` | 1.1851 | 0.8299 | 6.420 | 12.436 | 66.4% | 82.6% | sMAPE 9.96% · OWA 0.970 | 0 | 0 |
| m3_quarterly | `sf_exact` | 1.1916 | 0.8230 | 6.507 | 12.548 | 66.3% | 81.4% | sMAPE 10.09% · OWA 0.979 | 0 | 0 |
| m3_quarterly | `bankai_exact` | 1.1910 | 0.8355 | 6.503 | 12.865 | 65.9% | 81.6% | sMAPE 10.02% · OWA 0.975 | 0 | 0 |
| m3_quarterly | `r_exact` | 1.1851 | 0.8299 | 6.420 | 12.436 | 66.4% | 82.6% | sMAPE 9.96% · OWA 0.970 | 0 | 0 |
| m3_quarterly | `sf_exact` | 1.1916 | 0.8230 | 6.507 | 12.548 | 66.3% | 81.4% | sMAPE 10.09% · OWA 0.979 | 0 | 0 |
| m3_quarterly | `bankai_exact` | 1.1910 | 0.8355 | 6.503 | 12.865 | 65.9% | 81.6% | sMAPE 10.02% · OWA 0.975 | 0 | 0 |
| m3_quarterly | `r_exact` | 1.1851 | 0.8299 | 6.420 | 12.436 | 66.4% | 82.6% | sMAPE 9.96% · OWA 0.970 | 0 | 0 |
| m3_quarterly | `sf_exact` | 1.1916 | 0.8230 | 6.507 | 12.548 | 66.3% | 81.4% | sMAPE 10.09% · OWA 0.979 | 0 | 0 |
| m3_quarterly | `bankai_exact` | 1.1910 | 0.8355 | 6.503 | 12.865 | 65.9% | 81.6% | sMAPE 10.02% · OWA 0.975 | 0 | 0 |
| m3_quarterly | `r_exact` | 1.1851 | 0.8299 | 6.420 | 12.436 | 66.4% | 82.6% | sMAPE 9.96% · OWA 0.970 | 0 | 0 |
| m3_quarterly | `sf_exact` | 1.1916 | 0.8230 | 6.507 | 12.548 | 66.3% | 81.4% | sMAPE 10.09% · OWA 0.979 | 0 | 0 |
| m3_quarterly | `bankai_exact` | 1.1910 | 0.8355 | 6.503 | 12.865 | 65.9% | 81.6% | sMAPE 10.02% · OWA 0.975 | 0 | 0 |
| m3_quarterly | `r_exact` | 1.1851 | 0.8299 | 6.420 | 12.436 | 66.4% | 82.6% | sMAPE 9.96% · OWA 0.970 | 0 | 0 |
| m3_quarterly | `sf_exact` | 1.1916 | 0.8230 | 6.507 | 12.548 | 66.3% | 81.4% | sMAPE 10.09% · OWA 0.979 | 0 | 0 |

## Panel inference on per-series MASE

### m3_quarterly (threads=1, N=756)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1205, Friedman p=0.588): best = `sf_exact`; not significantly worse: `bankai_exact`, `r_exact`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `sf_exact` | 1.972 | [1.911, 2.032] | 0.705 | yes |
| `bankai_exact` | 2.011 | [1.950, 2.071] | 0.705 | yes |
| `r_exact` | 2.018 | [1.958, 2.078] | 1.000 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0000, +0.0008] | 6.31e-44 | -0.0005 | 2.18e-06 | 922% | 283/304/169 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.67e-78 | +0.0060 | 9.64e-10 | 22% | 291/291/174 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0005, +0.0000] | 2.94e-47 | +0.0065 | 2.41e-05 | 119% | 301/278/177 |

### m3_quarterly (threads=2, N=756)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1205, Friedman p=0.588): best = `sf_exact`; not significantly worse: `bankai_exact`, `r_exact`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `sf_exact` | 1.972 | [1.911, 2.032] | 0.705 | yes |
| `bankai_exact` | 2.011 | [1.950, 2.071] | 0.705 | yes |
| `r_exact` | 2.018 | [1.958, 2.078] | 1.000 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0000, +0.0008] | 6.31e-44 | -0.0005 | 2.18e-06 | 922% | 283/304/169 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.67e-78 | +0.0060 | 9.64e-10 | 22% | 291/291/174 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0005, +0.0000] | 2.94e-47 | +0.0065 | 2.41e-05 | 119% | 301/278/177 |

### m3_quarterly (threads=4, N=756)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1205, Friedman p=0.588): best = `sf_exact`; not significantly worse: `bankai_exact`, `r_exact`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `sf_exact` | 1.972 | [1.911, 2.032] | 0.705 | yes |
| `bankai_exact` | 2.011 | [1.950, 2.071] | 0.705 | yes |
| `r_exact` | 2.018 | [1.958, 2.078] | 1.000 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0000, +0.0008] | 6.31e-44 | -0.0005 | 2.18e-06 | 922% | 283/304/169 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.67e-78 | +0.0060 | 9.64e-10 | 22% | 291/291/174 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0005, +0.0000] | 2.94e-47 | +0.0065 | 2.41e-05 | 119% | 301/278/177 |

### m3_quarterly (threads=8, N=756)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1205, Friedman p=0.588): best = `sf_exact`; not significantly worse: `bankai_exact`, `r_exact`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `sf_exact` | 1.972 | [1.911, 2.032] | 0.705 | yes |
| `bankai_exact` | 2.011 | [1.950, 2.071] | 0.705 | yes |
| `r_exact` | 2.018 | [1.958, 2.078] | 1.000 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0000, +0.0008] | 6.31e-44 | -0.0005 | 2.18e-06 | 922% | 283/304/169 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.67e-78 | +0.0060 | 9.64e-10 | 22% | 291/291/174 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0005, +0.0000] | 2.94e-47 | +0.0065 | 2.41e-05 | 119% | 301/278/177 |

### m3_quarterly (threads=16, N=756)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1205, Friedman p=0.588): best = `sf_exact`; not significantly worse: `bankai_exact`, `r_exact`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `sf_exact` | 1.972 | [1.911, 2.032] | 0.705 | yes |
| `bankai_exact` | 2.011 | [1.950, 2.071] | 0.705 | yes |
| `r_exact` | 2.018 | [1.958, 2.078] | 1.000 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0000, +0.0008] | 6.31e-44 | -0.0005 | 2.18e-06 | 922% | 283/304/169 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.67e-78 | +0.0060 | 9.64e-10 | 22% | 291/291/174 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0005, +0.0000] | 2.94e-47 | +0.0065 | 2.41e-05 | 119% | 301/278/177 |

### m3_quarterly (threads=32, N=756)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1205, Friedman p=0.588): best = `sf_exact`; not significantly worse: `bankai_exact`, `r_exact`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `sf_exact` | 1.972 | [1.911, 2.032] | 0.705 | yes |
| `bankai_exact` | 2.011 | [1.950, 2.071] | 0.705 | yes |
| `r_exact` | 2.018 | [1.958, 2.078] | 1.000 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0000, +0.0008] | 6.31e-44 | -0.0005 | 2.18e-06 | 922% | 283/304/169 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.67e-78 | +0.0060 | 9.64e-10 | 22% | 291/291/174 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0005, +0.0000] | 2.94e-47 | +0.0065 | 2.41e-05 | 119% | 301/278/177 |

