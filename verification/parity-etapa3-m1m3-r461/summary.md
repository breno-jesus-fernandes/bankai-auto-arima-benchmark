# Fixed-order estimator parity (`R forecast::Arima` × `statsforecast` × `bankai`)

Versions: R 4.6.1, forecast 9.1.0, bankai-auto-arima 0.2.0a7, statsforecast 2.1.1.

Forecast and interval differences are divided by the in-sample seasonal-naive MAE of each series. `p50`/`p95`/`max` are over the tasks where both engines returned a finite fit.

## Engine failures

| Dataset | Method | Engine | Tasks | Failed |
| --- | --- | --- | ---: | ---: |
| m1_monthly | CSS-ML | `bankai` | 396 | 0 |
| m1_monthly | CSS-ML | `r` | 396 | 21 |
| m1_monthly | CSS-ML | `statsforecast` | 396 | 21 |
| m1_monthly | ML | `bankai` | 396 | 0 |
| m1_monthly | ML | `r` | 396 | 3 |
| m1_monthly | ML | `statsforecast` | 396 | 2 |
| m1_quarterly | CSS-ML | `bankai` | 360 | 0 |
| m1_quarterly | CSS-ML | `r` | 360 | 40 |
| m1_quarterly | CSS-ML | `statsforecast` | 360 | 53 |
| m1_quarterly | ML | `bankai` | 360 | 0 |
| m1_quarterly | ML | `r` | 360 | 1 |
| m1_quarterly | ML | `statsforecast` | 360 | 0 |
| m1_yearly | CSS-ML | `bankai` | 126 | 0 |
| m1_yearly | CSS-ML | `r` | 126 | 8 |
| m1_yearly | CSS-ML | `statsforecast` | 126 | 9 |
| m1_yearly | ML | `bankai` | 126 | 0 |
| m1_yearly | ML | `r` | 126 | 0 |
| m1_yearly | ML | `statsforecast` | 126 | 0 |
| m3_monthly | CSS-ML | `bankai` | 400 | 0 |
| m3_monthly | CSS-ML | `r` | 400 | 7 |
| m3_monthly | CSS-ML | `statsforecast` | 400 | 9 |
| m3_monthly | ML | `bankai` | 400 | 0 |
| m3_monthly | ML | `r` | 400 | 2 |
| m3_monthly | ML | `statsforecast` | 400 | 2 |
| m3_quarterly | CSS-ML | `bankai` | 376 | 0 |
| m3_quarterly | CSS-ML | `r` | 376 | 20 |
| m3_quarterly | CSS-ML | `statsforecast` | 376 | 25 |
| m3_quarterly | ML | `bankai` | 376 | 0 |
| m3_quarterly | ML | `r` | 376 | 2 |
| m3_quarterly | ML | `statsforecast` | 376 | 0 |
| m3_yearly | CSS-ML | `bankai` | 160 | 0 |
| m3_yearly | CSS-ML | `r` | 160 | 2 |
| m3_yearly | CSS-ML | `statsforecast` | 160 | 8 |
| m3_yearly | ML | `bankai` | 160 | 0 |
| m3_yearly | ML | `r` | 160 | 0 |
| m3_yearly | ML | `statsforecast` | 160 | 0 |

## `statsforecast` optimizer status

Share of fits where `scipy.optimize.minimize` returned a non-zero status (2 = desired error not achieved due to precision loss), split by total differencing `d + D`.

| Dataset | Method | d + D | Fits | Non-zero status |
| --- | --- | ---: | ---: | ---: |
| m1_monthly | CSS-ML | 0 | 34 | 17 (50.0%) |
| m1_monthly | CSS-ML | 1 | 261 | 260 (99.6%) |
| m1_monthly | CSS-ML | 2 | 80 | 79 (98.8%) |
| m1_monthly | ML | 0 | 38 | 30 (78.9%) |
| m1_monthly | ML | 1 | 276 | 276 (100.0%) |
| m1_monthly | ML | 2 | 80 | 76 (95.0%) |
| m1_quarterly | CSS-ML | 0 | 26 | 14 (53.8%) |
| m1_quarterly | CSS-ML | 1 | 209 | 207 (99.0%) |
| m1_quarterly | CSS-ML | 2 | 72 | 69 (95.8%) |
| m1_quarterly | ML | 0 | 36 | 24 (66.7%) |
| m1_quarterly | ML | 1 | 252 | 249 (98.8%) |
| m1_quarterly | ML | 2 | 72 | 70 (97.2%) |
| m1_yearly | CSS-ML | 0 | 20 | 14 (70.0%) |
| m1_yearly | CSS-ML | 1 | 76 | 69 (90.8%) |
| m1_yearly | CSS-ML | 2 | 21 | 20 (95.2%) |
| m1_yearly | ML | 0 | 22 | 13 (59.1%) |
| m1_yearly | ML | 1 | 83 | 78 (94.0%) |
| m1_yearly | ML | 2 | 21 | 17 (81.0%) |
| m3_monthly | CSS-ML | 0 | 38 | 31 (81.6%) |
| m3_monthly | CSS-ML | 1 | 273 | 272 (99.6%) |
| m3_monthly | CSS-ML | 2 | 80 | 78 (97.5%) |
| m3_monthly | ML | 0 | 38 | 25 (65.8%) |
| m3_monthly | ML | 1 | 280 | 277 (98.9%) |
| m3_monthly | ML | 2 | 80 | 75 (93.8%) |
| m3_quarterly | CSS-ML | 0 | 34 | 27 (79.4%) |
| m3_quarterly | CSS-ML | 1 | 241 | 241 (100.0%) |
| m3_quarterly | CSS-ML | 2 | 76 | 74 (97.4%) |
| m3_quarterly | ML | 0 | 40 | 29 (72.5%) |
| m3_quarterly | ML | 1 | 260 | 259 (99.6%) |
| m3_quarterly | ML | 2 | 76 | 74 (97.4%) |
| m3_yearly | CSS-ML | 0 | 25 | 18 (72.0%) |
| m3_yearly | CSS-ML | 1 | 103 | 101 (98.1%) |
| m3_yearly | CSS-ML | 2 | 24 | 23 (95.8%) |
| m3_yearly | ML | 0 | 27 | 22 (81.5%) |
| m3_yearly | ML | 1 | 109 | 108 (99.1%) |
| m3_yearly | ML | 2 | 24 | 23 (95.8%) |

## All datasets

| Pair | Method | Both ok | |Δ logL| p50 | p95 | max | |Δ AICc| p95 | |Δ ŷ| p95 | max | |Δ CI95| p95 | max | |Δ logL| ≤ 1e-3 | ≤ 0.1 | Higher logL (1st / 2nd) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bankai_vs_r` | CSS-ML | 1720/1818 | 1.32e-05 | 0.5552 | 228.3932 | 1.1104 | 0.2958 | 215.7414 | 1.0006 | 683.9881 | 86.7% | 92.9% | 26 / 96 |
| `bankai_vs_r` | ML | 1810/1818 | 1.18e-05 | 0.0143 | 31.8261 | 0.0285 | 0.0337 | 4.6923 | 0.5845 | 11.7559 | 89.8% | 96.2% | 39 / 30 |
| `bankai_vs_statsforecast` | CSS-ML | 1693/1818 | 0.1576 | 6.0392 | 228.3932 | 12.0785 | 1.6923 | 217.1799 | 5.7277 | 685.9161 | 14.8% | 45.9% | 791 / 125 |
| `bankai_vs_statsforecast` | ML | 1814/1818 | 7.2833 | 55.4682 | 193.5035 | 110.9364 | 6.1368 | 77.8064 | 36.6239 | 422.7528 | 10.5% | 12.9% | 1486 / 94 |
| `statsforecast_vs_r` | CSS-ML | 1683/1818 | 0.1379 | 5.6390 | 73.7324 | 11.2780 | 1.5303 | 12.0231 | 4.8342 | 41.0590 | 15.2% | 46.8% | 101 / 795 |
| `statsforecast_vs_r` | ML | 1806/1818 | 7.2470 | 55.5472 | 193.5008 | 111.0945 | 6.0946 | 77.8068 | 36.3680 | 422.6356 | 10.0% | 12.5% | 98 / 1483 |

## Per dataset

| Dataset | Pair | Method | Both ok | |Δ logL| p50 | p95 | max | |Δ AICc| p95 | |Δ ŷ| p95 | max | |Δ CI95| p95 | max | |Δ logL| ≤ 1e-3 | ≤ 0.1 | Higher logL (1st / 2nd) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m1_monthly | `bankai_vs_r` | CSS-ML | 375/396 | 1.49e-05 | 0.0827 | 27.6203 | 0.1654 | 0.0384 | 8.1254 | 0.6403 | 16.6653 | 88.8% | 95.2% | 5 / 13 |
| m1_monthly | `bankai_vs_r` | ML | 393/396 | 1.49e-05 | 0.0095 | 6.8514 | 0.0190 | 0.0074 | 0.5319 | 0.5461 | 2.6519 | 89.1% | 96.9% | 8 / 4 |
| m1_monthly | `bankai_vs_statsforecast` | CSS-ML | 375/396 | 0.1824 | 5.9139 | 49.0304 | 11.8279 | 1.1992 | 8.1377 | 5.5038 | 29.7244 | 14.7% | 44.5% | 195 / 13 |
| m1_monthly | `bankai_vs_statsforecast` | ML | 394/396 | 9.7094 | 63.5761 | 169.2632 | 127.1521 | 5.9438 | 45.0696 | 69.6408 | 422.7528 | 9.1% | 9.6% | 347 / 9 |
| m1_monthly | `statsforecast_vs_r` | CSS-ML | 372/396 | 0.1803 | 5.7496 | 24.7848 | 11.4991 | 1.1382 | 3.6268 | 5.0608 | 27.7673 | 14.2% | 44.9% | 12 / 193 |
| m1_monthly | `statsforecast_vs_r` | ML | 391/396 | 9.6868 | 60.2208 | 169.2605 | 120.4417 | 5.8029 | 45.0673 | 69.8652 | 422.6356 | 9.2% | 9.7% | 9 / 344 |
| m1_quarterly | `bankai_vs_r` | CSS-ML | 320/360 | 1.13e-05 | 1.3069 | 228.3932 | 2.6138 | 0.3509 | 189.3124 | 0.8828 | 572.3298 | 86.2% | 90.9% | 5 / 24 |
| m1_quarterly | `bankai_vs_r` | ML | 359/360 | 1.36e-05 | 0.2213 | 31.7857 | 0.4426 | 0.1670 | 2.5401 | 0.4378 | 4.3901 | 87.5% | 94.7% | 7 / 12 |
| m1_quarterly | `bankai_vs_statsforecast` | CSS-ML | 307/360 | 0.1294 | 7.3025 | 228.3932 | 14.6051 | 1.8086 | 189.3132 | 4.2257 | 572.3300 | 9.4% | 46.6% | 132 / 32 |
| m1_quarterly | `bankai_vs_statsforecast` | ML | 360/360 | 8.7215 | 43.4045 | 92.2208 | 86.8091 | 6.9791 | 41.2718 | 19.4932 | 172.3982 | 9.4% | 12.5% | 290 / 25 |
| m1_quarterly | `statsforecast_vs_r` | CSS-ML | 306/360 | 0.1203 | 6.0267 | 57.3956 | 12.0534 | 1.6706 | 7.2923 | 3.8041 | 22.3714 | 9.8% | 47.1% | 26 / 136 |
| m1_quarterly | `statsforecast_vs_r` | ML | 359/360 | 8.7857 | 44.1600 | 92.2207 | 88.3200 | 6.9856 | 41.2715 | 19.1336 | 172.1741 | 8.4% | 11.4% | 25 / 293 |
| m1_yearly | `bankai_vs_r` | CSS-ML | 118/126 | 1.68e-06 | 0.7599 | 82.5505 | 1.5198 | 1.0184 | 215.7414 | 2.6686 | 683.9881 | 85.6% | 89.8% | 0 / 12 |
| m1_yearly | `bankai_vs_r` | ML | 126/126 | 1.56e-06 | 0.0383 | 5.4882 | 0.0766 | 0.1861 | 4.2236 | 1.0419 | 7.2117 | 94.4% | 96.0% | 4 / 1 |
| m1_yearly | `bankai_vs_statsforecast` | CSS-ML | 117/126 | 0.0802 | 4.1681 | 90.8924 | 8.3362 | 3.0597 | 217.1799 | 7.9063 | 685.9161 | 14.5% | 50.4% | 28 / 30 |
| m1_yearly | `bankai_vs_statsforecast` | ML | 126/126 | 0.7506 | 8.9397 | 31.0172 | 17.8794 | 8.1737 | 13.2767 | 25.7866 | 48.9620 | 14.3% | 23.8% | 65 / 31 |
| m1_yearly | `statsforecast_vs_r` | CSS-ML | 115/126 | 0.0729 | 3.6740 | 9.6738 | 7.3481 | 2.3083 | 12.0231 | 7.1756 | 16.3220 | 16.5% | 52.2% | 27 / 28 |
| m1_yearly | `statsforecast_vs_r` | ML | 126/126 | 0.7560 | 8.9397 | 31.0174 | 17.8793 | 7.6710 | 12.6815 | 25.6133 | 50.6025 | 13.5% | 23.0% | 32 / 65 |
| m3_monthly | `bankai_vs_r` | CSS-ML | 393/400 | 2.09e-05 | 0.0361 | 173.3761 | 0.0722 | 0.0463 | 27.3760 | 0.3525 | 80.5990 | 87.8% | 95.9% | 7 / 9 |
| m3_monthly | `bankai_vs_r` | ML | 398/400 | 1.85e-05 | 0.0124 | 31.8261 | 0.0249 | 0.0382 | 2.3162 | 0.3165 | 8.3701 | 88.4% | 95.7% | 9 / 8 |
| m3_monthly | `bankai_vs_statsforecast` | CSS-ML | 391/400 | 0.3017 | 8.3212 | 173.3761 | 16.6425 | 1.3890 | 27.3760 | 4.5661 | 80.5989 | 16.6% | 41.4% | 206 / 23 |
| m3_monthly | `bankai_vs_statsforecast` | ML | 398/400 | 14.2800 | 101.4420 | 193.5035 | 202.8839 | 7.0599 | 77.8064 | 84.9300 | 325.3550 | 8.8% | 9.3% | 343 / 18 |
| m3_monthly | `statsforecast_vs_r` | CSS-ML | 390/400 | 0.2917 | 8.3603 | 41.2475 | 16.7206 | 1.3694 | 5.7671 | 3.7840 | 35.0009 | 16.7% | 42.3% | 20 / 205 |
| m3_monthly | `statsforecast_vs_r` | ML | 396/400 | 13.8675 | 101.9935 | 193.5008 | 203.9869 | 6.8541 | 77.8068 | 85.2002 | 325.2701 | 8.6% | 9.3% | 18 / 341 |
| m3_quarterly | `bankai_vs_r` | CSS-ML | 356/376 | 1.92e-05 | 0.7091 | 171.8474 | 1.4182 | 0.3792 | 170.3380 | 1.0553 | 520.2904 | 86.0% | 92.4% | 5 / 22 |
| m3_quarterly | `bankai_vs_r` | ML | 374/376 | 1.44e-05 | 0.0074 | 3.4206 | 0.0148 | 0.0213 | 4.1962 | 0.3973 | 9.8029 | 91.4% | 97.6% | 7 / 2 |
| m3_quarterly | `bankai_vs_statsforecast` | CSS-ML | 351/376 | 0.1967 | 5.0323 | 171.8474 | 10.0645 | 1.8177 | 170.3370 | 6.4878 | 520.2901 | 13.7% | 42.5% | 188 / 14 |
| m3_quarterly | `bankai_vs_statsforecast` | ML | 376/376 | 7.2232 | 35.8147 | 72.7311 | 71.6294 | 5.5861 | 45.0294 | 29.4683 | 299.0400 | 10.6% | 11.2% | 331 / 3 |
| m3_quarterly | `statsforecast_vs_r` | CSS-ML | 348/376 | 0.1455 | 4.1982 | 73.7324 | 8.3965 | 1.5209 | 8.6388 | 3.8881 | 41.0590 | 14.9% | 44.5% | 4 / 189 |
| m3_quarterly | `statsforecast_vs_r` | ML | 374/376 | 7.2233 | 35.1419 | 72.7311 | 70.2838 | 5.5910 | 45.0297 | 29.3004 | 297.5032 | 10.2% | 10.7% | 4 / 330 |
| m3_yearly | `bankai_vs_r` | CSS-ML | 158/160 | 4.48e-06 | 1.3966 | 21.4016 | 2.7932 | 2.0019 | 8.4808 | 4.8312 | 13.9212 | 82.3% | 87.3% | 4 / 16 |
| m3_yearly | `bankai_vs_r` | ML | 160/160 | 3.27e-06 | 0.0073 | 1.9218 | 0.0145 | 0.0458 | 4.6923 | 0.9691 | 11.7559 | 92.5% | 95.6% | 4 / 3 |
| m3_yearly | `bankai_vs_statsforecast` | CSS-ML | 152/160 | 0.0289 | 3.3770 | 14.4892 | 6.7540 | 2.3217 | 6.0607 | 5.3510 | 14.7799 | 23.7% | 63.8% | 42 / 13 |
| m3_yearly | `bankai_vs_statsforecast` | ML | 160/160 | 0.9700 | 14.8179 | 28.3476 | 29.6359 | 5.2507 | 8.4851 | 21.9729 | 49.5263 | 16.9% | 26.2% | 110 / 8 |
| m3_yearly | `statsforecast_vs_r` | CSS-ML | 152/160 | 0.0317 | 3.7767 | 14.4892 | 7.5534 | 2.3256 | 8.4854 | 5.0761 | 13.7943 | 24.3% | 63.2% | 12 / 44 |
| m3_yearly | `statsforecast_vs_r` | ML | 160/160 | 1.1468 | 14.8793 | 28.3478 | 29.7585 | 5.3813 | 8.4854 | 21.9237 | 49.4251 | 15.6% | 25.0% | 10 / 110 |
