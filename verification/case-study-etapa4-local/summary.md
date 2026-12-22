# Etapa 4 — Equal-Budget Case Study Pilot (Candidate A vs Candidate B)

## Candidate A — Rolling-Origin Model Selection Stability (Tashman 2000, M3 Monthly N=200)

- **Compute budget $B$:** `statsforecast` ($K=1$ origin, 8 cores) = **31.57 s**
- **`bankai` ($K=10$ rolling origins, 8 cores):** **26.43 s** (**1.19× faster** even doing 10× more origins!)
- **Independent future best model:** `AutoARIMA` (`MASE` = 0.5567)
- **Single-origin ($K=1$) winner hit rate:** **100.0%** | MCS pairwise Jaccard stability: **1.000** | AutoARIMA MASE std across origins: **0.0353**
- **Rolling-origin ($K=10$) winner:** `AutoARIMA` (matches future best: **True**) | MCS LOO Jaccard stability: **1.000** | MCS set: `['AutoARIMA']`

## Candidate B — Full Hierarchy vs Top-Down Disaggregation (TourismLarge, 555 nodes)

- **`bankai` (ALL 555 nodes, 8 cores):** **15.16 s**
- **`statsforecast` (TOP 35 aggregate nodes only, 8 cores):** **21.43 s**
- **Overall MASE (555 nodes):** `sf Top-Down` = **1.0396** vs `bankai Bottom-Up` = **0.8974** vs `bankai MinT (OLS)` = **1.0578**
- **Bottom-level MASE (304 nodes):** `sf Top-Down` = **0.9896** vs `bankai Bottom-Up` = **0.8971** vs `bankai MinT (OLS)` = **1.1267**
