# Triple audit of differencing and selected orders (`R` × `statsforecast` × `bankai`)

Versions: R 4.6.1, forecast 9.1.0, bankai-auto-arima 0.2.0a7, statsforecast 2.1.1. Exact stepwise search (`approximation = False`). R is the reference.

## Agreement with R

| Dataset | Engine | Series | `ndiffs` test | `nsdiffs` test | Selected `d` | Selected `D` | `d` and `D` | Full order |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m1_monthly | `statsforecast` | 100 | 99.0% | 100.0% | 99.0% | 100.0% | 99.0% | 62.0% |
| m1_monthly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 71.0% |
| m1_quarterly | `statsforecast` | 100 | 99.0% | 100.0% | 100.0% | 100.0% | 100.0% | 81.0% |
| m1_quarterly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 81.0% |
| m1_yearly | `statsforecast` | 100 | 97.0% | 100.0% | 97.0% | 100.0% | 97.0% | 77.0% |
| m1_yearly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 88.0% |
| m3_monthly | `statsforecast` | 100 | 100.0% | 99.0% | 100.0% | 99.0% | 99.0% | 55.0% |
| m3_monthly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 64.0% |
| m3_quarterly | `statsforecast` | 100 | 97.0% | 98.0% | 97.0% | 98.0% | 96.0% | 79.0% |
| m3_quarterly | `bankai` | 100 | 100.0% | 99.0% | 99.0% | 99.0% | 99.0% | 83.0% |
| m3_yearly | `statsforecast` | 100 | 95.0% | 100.0% | 95.0% | 100.0% | 95.0% | 85.0% |
| m3_yearly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 96.0% |
| tourism_small | `statsforecast` | 89 | 100.0% | 31.5% | 100.0% | 100.0% | 100.0% | 71.9% |
| tourism_small | `bankai` | 89 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 86.5% |

## Named series

| Dataset | Series | n | Engine | `ndiffs` | `nsdiffs` | Selected model | AICc |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| m3_yearly | Y49 | — | — | — | — | series not available | — |
| m3_yearly | Y168 | — | — | — | — | series not available | — |
| m3_yearly | Y172 | — | — | — | — | series not available | — |
| tourism_small | vic-hol | 24 | `r` | 0 | 0 | (0,0,0)+c | 441.94 |
| tourism_small | vic-hol | 24 | `statsforecast` | 0 | 1 | (0,0,1)+c | 435.60 |
| tourism_small | vic-hol | 24 | `bankai` | 0 | 0 | (2,0,2)+c | 422.99 |
