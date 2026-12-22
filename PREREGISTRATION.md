# Scientific Preregistration — Definitive Scale Campaign (Etapa 6)

> **Preregistration Date:** `2026-12-22` (committed prior to Etapa 5 stable release freeze and Etapa 6 definitive AWS/ARM64 campaign)  
> **Protocol:** `arima-foresight-v2`  
> **Repository:** `breno-jesus-fernandes/bankai-auto-arima-benchmark`  
> **Engines Compared:** `bankai-auto-arima` (frozen stable tag from Etapa 5), Nixtla `statsforecast` (`2.1.1`), R `forecast::auto.arima` (`R 4.6.1`, `forecast 9.1.0`).

---

## 1. Research Hypotheses & Two-Regime Reporting Commitment

We commit to reporting **two strictly separated speedup regimes** in the abstract, tables, and text:

1. **Strict Algorithmic Parity (`exact` vs `exact`):** `approximation = False`, `stepwise = True`, `nmodels = 94`, `ic = "aicc"`, `levels = [80, 95]`. Speedup and physical memory (`PSS`) compare `bankai_exact` against `sf_exact` and `r_exact`.
2. **Combined Speedup (`approx` / `auto` vs Python default `sf_exact`):** explicitly decomposed via factorial ablation into runtime, parallelism, and CSS screening + top-3 exact Kalman MLE refit.

No sub-second execution (`forecast_seconds < 1.0`) is included in headline speedup ranges (marked with `*` in tables). No `1k` diagnostic subsets are pooled into the full-benchmark series total.

---

## 2. Benchmark Datasets (Full Panels)

| Dataset | Series ($N$) | Seasonality ($m$) | Horizon ($h$) | Primary Metric | Native Competition Metric | `sMAPE` TOST Allowed? |
| :--- | ---: | ---: | ---: | :--- | :--- | :---: |
| `m1_yearly` | 181 | 1 | 6 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m1_quarterly` | 198 | 4 | 8 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m1_monthly` | 617 | 12 | 18 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m3_yearly` | 645 | 1 | 6 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m3_quarterly` | 756 | 4 | 8 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m3_monthly` | 1,428 | 12 | 18 | `MASE` | `sMAPE` / `OWA` | Yes |
| `tourism_small` | 89 | 12 | 12 | `MASE` | `sMAPE` / `OWA` | Yes |
| `tourism_large` | 555 | 12 | 12 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m4_quarterly` | 24,000 | 4 | 8 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m4_monthly` | 48,000 | 12 | 18 | `MASE` | `sMAPE` / `OWA` | Yes |
| `m5` (full) | 30,490 | 7 | 28 | `MASE` | `WAPE` / `RMSSE` | **NO (banned — intermittent zeros)** |
| `vn1` (full) | 15,053 | 52 | 13 | `MASE` | `VN1 Score (WAPE + \|Bias%\|)` | **NO (banned — intermittent zeros)** |

---

## 3. Tiered Repeat & Timeout Protocol (`Furo #13`)

To guarantee statistical stability without wasteful multi-day cloud burn:

- **Tier 1 (Median wall time `< 5 minutes`):** **5 independent process-isolated repeats**, reporting median and IQR.
- **Tier 2 (Median wall time `>= 5 minutes`):** **3 independent process-isolated repeats**, with a hard per-trial timeout of **4 hours (`14,400 s`)**. Trials exceeding 4 hours are recorded explicitly as `TIMEOUT (>4h)` rather than omitted.
- **Warmup & I/O Separation:** All 3 engines run an explicit untimed warmup before the timed region. Data conversion (`prep_seconds`), pure engine fit+predict (`engine_seconds`), and DataFrame assembly (`post_seconds`) are logged separately.
- **Same-Machine Accuracy Rule:** Because `statsforecast` is not bit-reproducible across CPU architectures (observed in Etapa 2), all paired accuracy comparisons are computed exclusively from runs executed on the **same hardware and container image**.

---

## 4. Physical Memory Measurement (`Furo #11`)

- Primary memory metric on Linux (`c7a.8xlarge`, `c7g.8xlarge`): **tree-summed `PSS` (`Proportional Set Size`)** from `/proc/<pid>/smaps_rollup` + **container `cgroup` watermark (`memory.peak` / `memory.max_usage_in_bytes`)**.
- Secondary diagnostic: single-process max RSS and legacy summed RSS (reported solely to quantify the shared-page overcounting factor).

---

## 5. Preregistered Equivalence Margins & Panel Inference (`Furos #03–#06`)

1. **Primary Universal Accuracy Metric:** per-series **`MASE`** (scaled by in-sample seasonal-naive MAE).
2. **Equivalence Testing (Paired TOST, Schuirmann 1987, $\alpha = 0.05$):**
   - **Primary (outlier-robust) test:** **Non-parametric Wilcoxon / Hodges–Lehmann TOST** on the paired per-series difference $\Delta\text{MASE}_s = \text{MASE}_{\text{cand}, s} - \text{MASE}_{\text{ref}, s}$.
   - **Secondary (sensitivity) test:** Parametric paired TOST + 10% Yuen trimmed mean + top-1% tail share decomposition (exposing short $I(2)$ series outliers).
   - **Preregistered equivalence bounds ($\Delta_{\text{TOST}}$):**
     - **Strict parity (`exact` vs `exact`):** $\pm 0.02$ MASE (tight), with $\pm 0.05$ MASE reported as practical equivalence ceiling.
     - **Approximate mode (`approx` vs `exact`):** $\pm 0.05$ MASE.
     - **Native metrics:** $\pm 0.50\text{ pp}$ for `sMAPE` (M1/M3/M4/Tourism only), $\pm 0.50\text{ pp}$ for `WAPE` (M5) and `VN1 Score` (VN1). **`sMAPE` TOST is strictly prohibited on M5 and VN1.**
3. **Multiple Comparisons Across Engines:**
   - **MCB (Koning et al., 2005):** Friedman test + Nemenyi critical distance on per-series `MASE` ranks ($\alpha = 0.05$).
   - **MCS (`bankai-fast-mcs`, Barde 2025):** Cross-sectional i.i.d. resampling (`block_length = 1`, $B = 1000$, $\alpha = 0.10$) over independent series (never block-bootstrapped across arbitrary `unique_id` ordering).
   - **No series-by-series Diebold–Mariano / HLN** on short horizons ($h \le 18$).
4. **Prediction Intervals (`level = [80, 95]`):**
   - Strictly proper scoring rule: **`MSIS` (Mean Scaled Interval Score — scaled Winkler Score)** at 80% and 95%, alongside empirical coverage and scaled width.
   - Equivalence bound on `MSIS`: $\pm 5\%$ relative to the R `forecast` reference.

---

## 6. Hardware & Reproducibility Lock

- **Primary x86_64 host (`[TODO — AWS]`):** AWS EC2 `c7a.8xlarge` (32 physical AMD EPYC cores, SMT off, `ThreadsPerCore=1`, 64 GiB RAM), immutable Docker image with pinned `R 4.6.1`, `forecast 9.1.0`, `statsforecast 2.1.1`, and the single frozen stable release of `bankai-auto-arima` from Etapa 5.
- **Secondary ARM64 hosts:** Apple Silicon (8 cores) + AWS Graviton `c7g` (`[TODO — AWS]`).
- **One-command replication:** `make replicate-paper` regenerates all `tables/*.tex` and `figures/*.pdf` directly from raw CSV/JSON artifacts with zero manual transcription.
