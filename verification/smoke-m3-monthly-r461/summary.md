# Benchmark Summary (`bankai-auto-arima` vs `statsforecast` vs R `forecast`)

Speedups and memory ratios compare profiles with the **same approximation mode**. `Time` is end-to-end (conversion + fit/forecast + assembly); `Fit` is the pure engine time. `PSS` is the physical memory of the whole process tree. Speedups marked with `*` involve a run shorter than 1 s and are excluded from speedup ranges.

## Time and physical memory

| Dataset | Series | Threads | Method | Time (s) | Fit (s) | Series/s | vs sf | vs R | PSS (MiB) | cgroup peak (MiB) | RSS sum (MiB) | PSS saving vs sf |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m3_monthly | 1428 | 4 | `bankai_approx` | 33.943 | 33.852 | 42.1 | 2.54x | 7.38x | — | — | 117.8 | — |
| m3_monthly | 1428 | 4 | `bankai_exact` | 121.992 | 121.901 | 11.7 | 1.99x | 5.63x | — | — | 117.5 | — |
| m3_monthly | 1428 | 4 | `r_approx` | 250.625 | 250.568 | 5.7 | 0.34x | — | — | — | 1656.3 | — |
| m3_monthly | 1428 | 4 | `r_exact` | 686.377 | 686.320 | 2.1 | 0.35x | — | — | — | 1257.8 | — |
| m3_monthly | 1428 | 4 | `sf_approx` | 86.258 | 86.246 | 16.6 | — | 2.91x | — | — | 1007.8 | — |
| m3_monthly | 1428 | 4 | `sf_exact` | 242.684 | 242.671 | 5.9 | — | 2.83x | — | — | 1030.3 | — |

## Accuracy and intervals (primary metric: MASE)

| Dataset | Method | MASE | p50 MASE | MSIS 80 | MSIS 95 | Cov. 80 | Cov. 95 | Native metric | NaN | Extreme |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| m3_monthly | `bankai_approx` | 0.8813 | 0.7370 | 4.411 | 7.206 | 76.3% | 90.7% | sMAPE 15.86% · OWA 0.897 | 0 | 0 |
| m3_monthly | `bankai_exact` | 0.8669 | 0.7271 | 4.310 | 7.098 | 76.1% | 90.4% | sMAPE 15.39% · OWA 0.876 | 0 | 0 |
| m3_monthly | `r_approx` | 0.8768 | 0.7185 | 4.391 | 7.110 | 77.9% | 91.6% | sMAPE 14.89% · OWA 0.866 | 0 | 0 |
| m3_monthly | `r_exact` | 0.8677 | 0.7158 | 4.326 | 7.040 | 77.6% | 91.5% | sMAPE 15.01% · OWA 0.866 | 0 | 0 |
| m3_monthly | `sf_approx` | 0.8997 | 0.7419 | 4.603 | 7.480 | 77.0% | 90.9% | sMAPE 15.65% · OWA 0.900 | 0 | 0 |
| m3_monthly | `sf_exact` | 0.8766 | 0.7314 | 4.349 | 7.086 | 77.3% | 91.2% | sMAPE 15.27% · OWA 0.877 | 0 | 0 |

## Panel inference on per-series MASE

### m3_monthly (threads=4, N=1428)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=0.1995, Friedman p=0.59): best = `r_exact`; not significantly worse: `bankai_approx`, `bankai_exact`, `r_approx`, `r_exact`, `sf_approx`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `r_exact` | 3.454 | [3.354, 3.554] | 0.858 | yes |
| `r_approx` | 3.475 | [3.375, 3.575] | 0.105 | yes |
| `sf_exact` | 3.480 | [3.380, 3.579] | 0.068 | no |
| `bankai_exact` | 3.488 | [3.388, 3.588] | 1.000 | yes |
| `bankai_approx` | 3.547 | [3.448, 3.647] | 0.023 | no |
| `sf_approx` | 3.557 | [3.457, 3.656] | 0.000 | no |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_approx` | `sf_approx` | -0.0010 | [-0.0043, +0.0003] | 6.76e-36 | -0.0184 | 4.18e-06 | 46% | 696/674/58 |
| `bankai_exact` | `sf_exact` | -0.0003 | [-0.0020, +0.0000] | 9.83e-60 | -0.0097 | 5.16e-19 | 56% | 678/638/112 |
| `bankai_approx` | `r_approx` | +0.0000 | [+0.0000, +0.0000] | 4.89e-57 | +0.0045 | 4.71e-16 | -180% | 650/713/65 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0000, +0.0000] | 1.18e-98 | -0.0008 | 7.15e-29 | 347% | 624/683/121 |
| `sf_approx` | `r_approx` | +0.0019 | [+0.0002, +0.0048] | 1.02e-46 | +0.0230 | 9.25e-06 | 38% | 662/706/60 |
| `sf_exact` | `r_exact` | +0.0000 | [-0.0001, +0.0009] | 3.73e-82 | +0.0089 | 2.61e-28 | 23% | 645/666/117 |

