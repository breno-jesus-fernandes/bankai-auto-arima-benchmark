# Triple audit of differencing and selected orders (`R` × `statsforecast` × `bankai`)

Versions: R 4.3.3, forecast 8.21.1, bankai-auto-arima 0.2.0a7, statsforecast 2.1.1. Exact stepwise search (`approximation = False`). R is the reference.

## Agreement with R

| Dataset | Engine | Series | `ndiffs` test | `nsdiffs` test | Selected `d` | Selected `D` | `d` and `D` | Full order |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m4_monthly | `statsforecast` | 100 | 99.0% | 100.0% | 99.0% | 100.0% | 99.0% | 54.0% |
| m4_monthly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 66.0% |
| m4_quarterly | `statsforecast` | 100 | 99.0% | 100.0% | 99.0% | 100.0% | 99.0% | 72.0% |
| m4_quarterly | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 67.0% |
| tourism_large | `statsforecast` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 58.0% |
| tourism_large | `bankai` | 100 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 58.0% |
| tourism_small | `statsforecast` | 89 | 100.0% | 31.5% | 100.0% | 100.0% | 100.0% | 73.0% |
| tourism_small | `bankai` | 89 | 100.0% | 31.5% | 85.4% | 31.5% | 31.5% | 29.2% |
| vn1 | `statsforecast` | 15 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 66.7% |
| vn1 | `bankai` | 15 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 60.0% |

## Named series

| Dataset | Series | n | Engine | `ndiffs` | `nsdiffs` | Selected model | AICc |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| tourism_small | vic-hol | 24 | `r` | 0 | 0 | (0,0,0)+c | 441.94 |
| tourism_small | vic-hol | 24 | `statsforecast` | 0 | 1 | (0,0,1)+c | 435.60 |
| tourism_small | vic-hol | 24 | `bankai` | 0 | 1 | (0,0,0)(0,1,0) | 190.08 |
| m3_yearly | Y49 | — | — | — | — | series not available | — |
| m3_yearly | Y168 | — | — | — | — | series not available | — |
| m3_yearly | Y172 | — | — | — | — | series not available | — |
