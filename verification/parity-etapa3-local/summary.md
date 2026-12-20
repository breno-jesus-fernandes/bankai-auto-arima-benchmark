# Fixed-order estimator parity (`R forecast::Arima` × `statsforecast` × `bankai`)

Versions: R 4.3.3, forecast 8.21.1, bankai-auto-arima 0.2.0a7, statsforecast 2.1.1.

Forecast and interval differences are divided by the in-sample seasonal-naive MAE of each series. `p50`/`p95`/`max` are over the tasks where both engines returned a finite fit.

## Engine failures

| Dataset | Method | Engine | Tasks | Failed |
| --- | --- | --- | ---: | ---: |
| m4_monthly | CSS-ML | `bankai` | 400 | 0 |
| m4_monthly | CSS-ML | `r` | 400 | 9 |
| m4_monthly | CSS-ML | `statsforecast` | 400 | 7 |
| m4_monthly | ML | `bankai` | 400 | 0 |
| m4_monthly | ML | `r` | 400 | 8 |
| m4_monthly | ML | `statsforecast` | 400 | 6 |
| m4_quarterly | CSS-ML | `bankai` | 398 | 0 |
| m4_quarterly | CSS-ML | `r` | 398 | 32 |
| m4_quarterly | CSS-ML | `statsforecast` | 398 | 36 |
| m4_quarterly | ML | `bankai` | 398 | 0 |
| m4_quarterly | ML | `r` | 398 | 2 |
| m4_quarterly | ML | `statsforecast` | 398 | 4 |
| tourism_large | CSS-ML | `bankai` | 400 | 0 |
| tourism_large | CSS-ML | `r` | 400 | 15 |
| tourism_large | CSS-ML | `statsforecast` | 400 | 6 |
| tourism_large | ML | `bankai` | 400 | 0 |
| tourism_large | ML | `r` | 400 | 13 |
| tourism_large | ML | `statsforecast` | 400 | 1 |
| tourism_small | CSS-ML | `bankai` | 240 | 0 |
| tourism_small | CSS-ML | `r` | 240 | 0 |
| tourism_small | CSS-ML | `statsforecast` | 240 | 9 |
| tourism_small | ML | `bankai` | 240 | 0 |
| tourism_small | ML | `r` | 240 | 0 |
| tourism_small | ML | `statsforecast` | 240 | 0 |
| vn1 | CSS-ML | `bankai` | 100 | 0 |
| vn1 | CSS-ML | `r` | 100 | 15 |
| vn1 | CSS-ML | `statsforecast` | 100 | 10 |
| vn1 | ML | `bankai` | 100 | 0 |
| vn1 | ML | `r` | 100 | 10 |
| vn1 | ML | `statsforecast` | 100 | 0 |

## `statsforecast` optimizer status

Share of fits where `scipy.optimize.minimize` returned a non-zero status (2 = desired error not achieved due to precision loss), split by total differencing `d + D`.

| Dataset | Method | d + D | Fits | Non-zero status |
| --- | --- | ---: | ---: | ---: |
| m4_monthly | CSS-ML | 0 | 39 | 33 (84.6%) |
| m4_monthly | CSS-ML | 1 | 274 | 273 (99.6%) |
| m4_monthly | CSS-ML | 2 | 80 | 75 (93.8%) |
| m4_monthly | ML | 0 | 34 | 26 (76.5%) |
| m4_monthly | ML | 1 | 280 | 276 (98.6%) |
| m4_monthly | ML | 2 | 80 | 78 (97.5%) |
| m4_quarterly | CSS-ML | 0 | 29 | 21 (72.4%) |
| m4_quarterly | CSS-ML | 1 | 253 | 251 (99.2%) |
| m4_quarterly | CSS-ML | 2 | 80 | 78 (97.5%) |
| m4_quarterly | ML | 0 | 36 | 30 (83.3%) |
| m4_quarterly | ML | 1 | 278 | 272 (97.8%) |
| m4_quarterly | ML | 2 | 80 | 77 (96.2%) |
| tourism_large | CSS-ML | 0 | 40 | 24 (60.0%) |
| tourism_large | CSS-ML | 1 | 274 | 259 (94.5%) |
| tourism_large | CSS-ML | 2 | 80 | 76 (95.0%) |
| tourism_large | ML | 0 | 39 | 27 (69.2%) |
| tourism_large | ML | 1 | 280 | 257 (91.8%) |
| tourism_large | ML | 2 | 80 | 76 (95.0%) |
| tourism_small | CSS-ML | 0 | 34 | 20 (58.8%) |
| tourism_small | CSS-ML | 1 | 157 | 155 (98.7%) |
| tourism_small | CSS-ML | 2 | 40 | 39 (97.5%) |
| tourism_small | ML | 0 | 40 | 20 (50.0%) |
| tourism_small | ML | 1 | 160 | 150 (93.8%) |
| tourism_small | ML | 2 | 40 | 40 (100.0%) |
| vn1 | CSS-ML | 0 | 10 | 9 (90.0%) |
| vn1 | CSS-ML | 1 | 60 | 51 (85.0%) |
| vn1 | CSS-ML | 2 | 20 | 16 (80.0%) |
| vn1 | ML | 0 | 10 | 8 (80.0%) |
| vn1 | ML | 1 | 70 | 61 (87.1%) |
| vn1 | ML | 2 | 20 | 15 (75.0%) |

## All datasets

| Pair | Method | Both ok | |Δ logL| p50 | p95 | max | |Δ AICc| p95 | |Δ ŷ| p95 | max | |Δ CI95| p95 | max | |Δ logL| ≤ 1e-3 | ≤ 0.1 | Higher logL (1st / 2nd) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bankai_vs_r` | CSS-ML | 1467/1538 | 1.68e-05 | 0.4054 | 389.4848 | 0.8108 | 0.2276 | 107.4777 | 0.5536 | 183.3531 | 81.3% | 92.2% | 51 / 64 |
| `bankai_vs_r` | ML | 1505/1538 | 1.64e-05 | 0.1008 | 321.3178 | 0.2015 | 0.1099 | 3.9597 | 0.3991 | 11.1824 | 83.3% | 94.9% | 53 / 24 |
| `bankai_vs_statsforecast` | CSS-ML | 1470/1538 | 0.3891 | 12.1637 | 381.7376 | 24.3274 | 1.6025 | 104.9469 | 7.2237 | 179.7502 | 14.5% | 38.2% | 675 / 234 |
| `bankai_vs_statsforecast` | ML | 1527/1538 | 9.9537 | 140.3455 | 1.33e+03 | 280.6910 | 6.2612 | 84.1165 | 61.1757 | 588.8268 | 10.0% | 11.7% | 1143 / 206 |
| `statsforecast_vs_r` | CSS-ML | 1452/1538 | 0.3624 | 11.7053 | 134.7443 | 23.4106 | 1.5752 | 23.2760 | 7.0093 | 98.4080 | 14.3% | 38.4% | 226 / 668 |
| `statsforecast_vs_r` | ML | 1494/1538 | 9.4542 | 135.3664 | 1.33e+03 | 270.7329 | 6.2719 | 84.1253 | 62.3624 | 586.8443 | 9.0% | 11.0% | 214 / 1115 |

## Per dataset

| Dataset | Pair | Method | Both ok | |Δ logL| p50 | p95 | max | |Δ AICc| p95 | |Δ ŷ| p95 | max | |Δ CI95| p95 | max | |Δ logL| ≤ 1e-3 | ≤ 0.1 | Higher logL (1st / 2nd) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m4_monthly | `bankai_vs_r` | CSS-ML | 391/400 | 3.53e-05 | 0.1462 | 34.7013 | 0.2924 | 0.0709 | 2.6184 | 0.3434 | 8.2641 | 80.6% | 94.4% | 12 / 10 |
| m4_monthly | `bankai_vs_r` | ML | 392/400 | 2.57e-05 | 0.0145 | 321.3178 | 0.0290 | 0.0247 | 3.9597 | 0.2694 | 8.2615 | 80.1% | 97.2% | 8 / 3 |
| m4_monthly | `bankai_vs_statsforecast` | CSS-ML | 393/400 | 0.1572 | 5.8996 | 32.8108 | 11.7993 | 0.8887 | 3.6380 | 2.9450 | 30.0747 | 22.1% | 46.8% | 191 / 18 |
| m4_monthly | `bankai_vs_statsforecast` | ML | 394/400 | 18.4224 | 310.0311 | 1.33e+03 | 620.0623 | 6.3820 | 84.1165 | 64.9994 | 450.9529 | 7.6% | 9.1% | 340 / 18 |
| m4_monthly | `statsforecast_vs_r` | CSS-ML | 391/400 | 0.1636 | 5.9016 | 34.7013 | 11.8032 | 0.9616 | 3.6365 | 2.9672 | 29.9852 | 19.9% | 46.3% | 22 / 188 |
| m4_monthly | `statsforecast_vs_r` | ML | 386/400 | 17.7931 | 312.8774 | 1.33e+03 | 625.7548 | 6.4177 | 84.1253 | 66.1693 | 450.8817 | 7.0% | 9.1% | 18 / 333 |
| m4_quarterly | `bankai_vs_r` | CSS-ML | 366/398 | 1.21e-05 | 0.0353 | 389.4848 | 0.0705 | 0.0642 | 107.4777 | 0.2880 | 183.3531 | 91.5% | 95.4% | 5 / 12 |
| m4_quarterly | `bankai_vs_r` | ML | 396/398 | 1.44e-05 | 0.0470 | 14.4962 | 0.0939 | 0.1106 | 3.6020 | 0.2494 | 4.7909 | 90.7% | 95.5% | 13 / 5 |
| m4_quarterly | `bankai_vs_statsforecast` | CSS-ML | 362/398 | 0.0662 | 4.2500 | 381.7376 | 8.5001 | 0.8937 | 104.9469 | 2.3043 | 179.7502 | 15.2% | 53.0% | 139 / 31 |
| m4_quarterly | `bankai_vs_statsforecast` | ML | 394/398 | 9.4367 | 72.6538 | 134.2793 | 145.3077 | 3.4473 | 23.4005 | 21.2659 | 119.3941 | 8.9% | 9.4% | 327 / 30 |
| m4_quarterly | `statsforecast_vs_r` | CSS-ML | 361/398 | 0.0616 | 3.5735 | 134.7443 | 7.1470 | 0.8112 | 7.1947 | 2.0595 | 10.0025 | 15.5% | 53.5% | 27 / 141 |
| m4_quarterly | `statsforecast_vs_r` | ML | 392/398 | 9.4847 | 72.9255 | 134.2793 | 145.8510 | 3.4748 | 23.3758 | 20.7931 | 119.3559 | 7.4% | 7.9% | 34 / 327 |
| tourism_large | `bankai_vs_r` | CSS-ML | 385/400 | 2.24e-05 | 0.2076 | 13.3923 | 0.4151 | 0.1729 | 1.0927 | 0.2014 | 1.7242 | 70.6% | 90.6% | 24 / 12 |
| tourism_large | `bankai_vs_r` | ML | 387/400 | 2.67e-05 | 0.2282 | 17.0653 | 0.4565 | 0.1715 | 0.9934 | 0.2012 | 4.8812 | 73.1% | 91.7% | 24 / 8 |
| tourism_large | `bankai_vs_statsforecast` | CSS-ML | 394/400 | 1.0336 | 26.5384 | 70.6848 | 53.0768 | 1.0639 | 5.4305 | 4.3991 | 74.6868 | 9.4% | 24.9% | 199 / 97 |
| tourism_large | `bankai_vs_statsforecast` | ML | 399/400 | 34.4749 | 177.1196 | 379.2957 | 354.2392 | 8.7553 | 40.7256 | 138.5868 | 569.8006 | 9.5% | 12.0% | 261 / 90 |
| tourism_large | `statsforecast_vs_r` | CSS-ML | 385/400 | 0.9397 | 25.5843 | 70.6848 | 51.1686 | 1.0294 | 5.6179 | 4.4726 | 74.6325 | 8.8% | 24.9% | 99 / 190 |
| tourism_large | `statsforecast_vs_r` | ML | 386/400 | 32.0485 | 176.9348 | 379.2960 | 353.8697 | 8.7635 | 40.4884 | 140.0971 | 569.7466 | 8.8% | 11.4% | 94 / 248 |
| tourism_small | `bankai_vs_r` | CSS-ML | 240/240 | 1.07e-05 | 1.8354 | 90.9249 | 3.6708 | 0.8365 | 48.4563 | 1.7419 | 146.7817 | 82.1% | 87.1% | 8 / 23 |
| tourism_small | `bankai_vs_r` | ML | 240/240 | 8.25e-06 | 0.0210 | 3.7706 | 0.0419 | 0.0929 | 2.2204 | 0.8816 | 11.1824 | 91.2% | 95.8% | 6 / 4 |
| tourism_small | `bankai_vs_statsforecast` | CSS-ML | 231/240 | 0.6774 | 6.2214 | 13.5830 | 12.4427 | 4.4662 | 26.8771 | 36.9964 | 100.4917 | 10.0% | 31.6% | 142 / 16 |
| tourism_small | `bankai_vs_statsforecast` | ML | 240/240 | 5.5606 | 17.0335 | 19.8912 | 34.0670 | 10.2754 | 53.9006 | 175.1912 | 588.8268 | 16.2% | 17.9% | 188 / 9 |
| tourism_small | `statsforecast_vs_r` | CSS-ML | 231/240 | 0.6241 | 6.0676 | 12.0807 | 12.1352 | 4.4653 | 23.2760 | 36.4096 | 98.4080 | 13.0% | 32.9% | 7 / 148 |
| tourism_small | `statsforecast_vs_r` | ML | 240/240 | 5.5169 | 16.1393 | 19.8912 | 32.2787 | 10.2751 | 53.9007 | 174.6968 | 586.8443 | 14.6% | 17.5% | 9 / 189 |
| vn1 | `bankai_vs_r` | CSS-ML | 85/100 | 3.38e-06 | 0.9836 | 12.8107 | 1.9673 | 0.5266 | 24.2527 | 0.9990 | 26.3721 | 85.9% | 89.4% | 2 / 7 |
| vn1 | `bankai_vs_r` | ML | 90/100 | 7.44e-06 | 0.1317 | 14.6916 | 0.2635 | 0.0824 | 0.6050 | 0.5228 | 2.4254 | 87.8% | 93.3% | 2 / 4 |
| vn1 | `bankai_vs_statsforecast` | CSS-ML | 90/100 | 0.5018 | 22.0802 | 34.4070 | 44.1604 | 1.1510 | 24.1970 | 1.7654 | 26.3189 | 12.2% | 15.6% | 4 / 72 |
| vn1 | `bankai_vs_statsforecast` | ML | 100/100 | 1.0392 | 47.2045 | 97.8818 | 94.4090 | 4.8886 | 26.2963 | 11.1104 | 44.1382 | 10.0% | 14.0% | 27 / 59 |
| vn1 | `statsforecast_vs_r` | CSS-ML | 84/100 | 0.5013 | 21.5869 | 22.2727 | 43.1738 | 0.3498 | 0.6578 | 0.4006 | 0.9937 | 11.9% | 14.3% | 71 / 1 |
| vn1 | `statsforecast_vs_r` | ML | 90/100 | 0.5034 | 29.6060 | 97.8818 | 59.2119 | 3.1913 | 26.3003 | 4.9752 | 26.7520 | 11.1% | 14.4% | 59 / 18 |
