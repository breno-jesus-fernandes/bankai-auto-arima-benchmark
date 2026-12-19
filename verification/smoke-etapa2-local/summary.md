# Benchmark Summary (`bankai-auto-arima` vs `statsforecast` vs R `forecast`)

Speedups and memory ratios compare profiles with the **same approximation mode**. `Time` is end-to-end (conversion + fit/forecast + assembly); `Fit` is the pure engine time. `PSS` is the physical memory of the whole process tree. Speedups marked with `*` involve a run shorter than 1 s and are excluded from speedup ranges.

## Time and physical memory

| Dataset | Series | Threads | Method | Time (s) | Fit (s) | Series/s | vs sf | vs R | PSS (MiB) | cgroup peak (MiB) | RSS sum (MiB) | PSS saving vs sf |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tourism_small | 89 | 2 | `bankai_approx` | 0.023 | 0.017 | 3842.0 | 238.54x* | 82.58x* | 88.6 | 3288.1 | 124.6 | 2.57x |
| tourism_small | 89 | 2 | `bankai_auto` | 0.039 | 0.035 | 2310.8 | 129.36x* | 54.32x* | 88.7 | 3288.4 | 124.5 | 2.57x |
| tourism_small | 89 | 2 | `bankai_exact` | 0.034 | 0.029 | 2655.4 | 174.67x* | 72.90x* | 88.6 | 3288.7 | 124.4 | 2.58x |
| tourism_small | 89 | 2 | `r_approx` | 1.913 | 1.888 | 46.5 | 2.89x | — | 504.3 | 3694.7 | 628.6 | 0.45x |
| tourism_small | 89 | 2 | `r_auto` | 2.092 | 2.065 | 42.5 | 2.38x | — | 523.0 | 3713.7 | 628.8 | 0.44x |
| tourism_small | 89 | 2 | `r_exact` | 2.443 | 2.418 | 36.4 | 2.40x | — | 525.5 | 3713.9 | 628.7 | 0.43x |
| tourism_small | 89 | 2 | `sf_approx` | 5.526 | 5.521 | 16.1 | — | 0.35x | 227.9 | 3391.5 | 549.5 | — |
| tourism_small | 89 | 2 | `sf_auto` | 4.982 | 4.978 | 17.9 | — | 0.42x | 227.5 | 3391.1 | 548.4 | — |
| tourism_small | 89 | 2 | `sf_exact` | 5.855 | 5.849 | 15.2 | — | 0.42x | 228.1 | 3391.4 | 549.5 | — |

## Accuracy and intervals (primary metric: MASE)

| Dataset | Method | MASE | p50 MASE | MSIS 80 | MSIS 95 | Cov. 80 | Cov. 95 | Native metric | NaN | Extreme |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| tourism_small | `bankai_approx` | 1.1191 | 0.9934 | 5.278 | 8.450 | 79.3% | 92.5% | sMAPE 29.32% · OWA 0.864 | 0 | 0 |
| tourism_small | `bankai_auto` | 1.1154 | 0.9934 | 5.258 | 8.414 | 79.5% | 92.6% | sMAPE 29.22% · OWA 0.862 | 0 | 0 |
| tourism_small | `bankai_exact` | 1.1154 | 0.9934 | 5.258 | 8.414 | 79.5% | 92.6% | sMAPE 29.22% · OWA 0.862 | 0 | 0 |
| tourism_small | `r_approx` | 1.1649 | 0.9844 | 5.288 | 7.755 | 82.5% | 94.5% | sMAPE 28.29% · OWA 0.866 | 0 | 0 |
| tourism_small | `r_auto` | 1.2244 | 0.9902 | 5.463 | 8.018 | 82.6% | 94.5% | sMAPE 28.99% · OWA 0.899 | 0 | 0 |
| tourism_small | `r_exact` | 1.2244 | 0.9902 | 5.463 | 8.018 | 82.6% | 94.5% | sMAPE 28.99% · OWA 0.899 | 0 | 0 |
| tourism_small | `sf_approx` | 1.2158 | 1.0105 | 5.583 | 8.147 | 80.1% | 92.8% | sMAPE 29.61% · OWA 0.905 | 0 | 0 |
| tourism_small | `sf_auto` | 1.2178 | 0.9902 | 5.482 | 8.153 | 81.6% | 93.4% | sMAPE 29.08% · OWA 0.898 | 0 | 0 |
| tourism_small | `sf_exact` | 1.2178 | 0.9902 | 5.482 | 8.153 | 81.6% | 93.4% | sMAPE 29.08% · OWA 0.898 | 0 | 0 |

## Panel inference on per-series MASE

### tourism_small (threads=2, N=89)

**MCB** (Friedman/Nemenyi, alpha=0.05, CD=1.2734, Friedman p=0.857): best = `r_approx`; not significantly worse: `bankai_approx`, `bankai_auto`, `bankai_exact`, `r_approx`, `r_auto`, `r_exact`, `sf_approx`, `sf_auto`, `sf_exact`.

| Method | Mean rank | Interval | MCS p-value | In MCS |
| --- | ---: | --- | ---: | :---: |
| `r_approx` | 4.669 | [4.032, 5.305] | 0.487 | yes |
| `sf_approx` | 4.758 | [4.122, 5.395] | 0.279 | yes |
| `sf_auto` | 4.927 | [4.290, 5.564] | 0.279 | yes |
| `sf_exact` | 4.927 | [4.290, 5.564] | 0.279 | yes |
| `bankai_auto` | 5.112 | [4.476, 5.749] | 1.000 | yes |
| `bankai_exact` | 5.112 | [4.476, 5.749] | 1.000 | yes |
| `r_auto` | 5.157 | [4.521, 5.794] | 0.146 | yes |
| `r_exact` | 5.157 | [4.521, 5.794] | 0.146 | yes |
| `bankai_approx` | 5.180 | [4.543, 5.816] | 0.466 | yes |

MCS: iid_series resampling (block length 1), B=1000, alpha=0.1, backend `bankai-fast-mcs`.

**TOST** on paired ΔMASE (candidate − reference), margin ±0.05 (provisional until PREREGISTRATION.md (PLAN.md, Etapa 3.3)):

| Candidate | Reference | Hodges–Lehmann | 90% CI | Wilcoxon TOST p | Mean Δ | Mean TOST p | Tail share of mean | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `bankai_approx` | `sf_approx` | +0.0000 | [-0.0575, +0.0501] | 0.0707 | -0.0967 | 0.738 | 33% | 38/44/7 |
| `bankai_auto` | `sf_auto` | +0.0000 | [-0.0336, +0.0603] | 0.0875 | -0.1024 | 0.746 | 30% | 34/36/19 |
| `bankai_exact` | `sf_exact` | +0.0000 | [-0.0336, +0.0603] | 0.0875 | -0.1024 | 0.746 | 30% | 34/36/19 |
| `bankai_approx` | `r_approx` | +0.0105 | [-0.0000, +0.0715] | 0.213 | -0.0458 | 0.478 | 78% | 28/41/20 |
| `bankai_auto` | `r_auto` | +0.0000 | [-0.0096, +0.0604] | 0.0908 | -0.1091 | 0.765 | 33% | 30/37/22 |
| `bankai_exact` | `r_exact` | +0.0000 | [-0.0096, +0.0604] | 0.0908 | -0.1091 | 0.765 | 33% | 30/37/22 |
| `sf_approx` | `r_approx` | +0.0000 | [-0.0004, +0.0037] | 2.18e-06 | +0.0509 | 0.513 | 31% | 32/36/21 |
| `sf_auto` | `r_auto` | -0.0000 | [-0.0000, +0.0000] | 2.23e-08 | -0.0067 | 0.000273 | -125% | 25/15/49 |
| `sf_exact` | `r_exact` | -0.0000 | [-0.0000, +0.0000] | 2.23e-08 | -0.0067 | 0.000273 | -125% | 25/15/49 |

