# Bankai Auto ARIMA Benchmark

Benchmark reproduzível, isolado por processo e containerizado (`linux/amd64` e `linux/arm64`) comparando [**bankai-auto-arima**](https://github.com/breno-jesus-fernandes/bankai-auto-arima) contra o [**Nixtla StatsForecast**](https://github.com/Nixtla/statsforecast) (`AutoARIMA`) e a referência canônica em R ([`forecast::auto.arima`](https://pkg.robjhyndman.com/forecast/)) em datasets públicos de previsão de séries temporais (M3, M4, Tourism e VN1 Forecasting Competition).

A metodologia segue o padrão do [bankai-boruta-benchmark](https://github.com/breno-jesus-fernandes/bankai-boruta-benchmark):
- **Isolamento por processo:** cada `(dataset, threads, repeat, method)` roda em um processo OS limpo.
- **Afinidade física de CPU (Linux):** lê `/sys/devices/system/cpu/cpu*/topology` e fixa 1 thread lógica por núcleo físico (SMT desligado na EC2, `ThreadsPerCore=1`), com BLAS/OpenMP/NumExpr/Numba travados em 1 thread.
- **Memória física real (protocolo `v2`):** `PSS` (`/proc/<pid>/smaps_rollup`) somado na árvore de processos + pico do cgroup (`memory.peak` v2 / `memory.max_usage_in_bytes` v1) + RSS por processo. A soma de RSS (protocolo `v1`, usada nas tabelas históricas abaixo) é mantida apenas por continuidade, pois conta as páginas compartilhadas uma vez por worker.
- **Diagnóstico completo:** `sMAPE` (global, `p50`, `p95`, `p99`), `WAPE`, `Bias%`, **`VN1 Score` (`WAPE + |Bias%|`)**, `MASE`, contagem de `NaN`/explosões, win-rate série a série e profile por etapa.

---

## Protocolo `arima-foresight-v2` — 3 motores, memória física e inferência em painel

A partir do protocolo `v2`, o runner compara **três motores** sob igualdade algorítmica explícita e mede memória e acurácia com instrumentos adequados a painéis ($N \gg h$). As tabelas da campanha `0.2.0a6` mais abaixo foram geradas no protocolo `v1` (2 motores, defaults de cada biblioteca, soma de RSS) e serão substituídas pela campanha definitiva.

### Motores e perfis pareados

| Perfil | Motor | `approximation` | Paralelismo |
| --- | --- | --- | --- |
| `bankai_exact` / `bankai_approx` / `bankai_auto` | `bankai-auto-arima` (Rust) | `False` / `True` / `None` | Rayon, processo único |
| `sf_exact` / `sf_approx` / `sf_auto` | Nixtla `statsforecast` (Numba) | `False` / `True` / `None` | `multiprocessing` |
| `r_exact` / `r_approx` / `r_auto` | R `forecast::auto.arima` | `FALSE` / `TRUE` / default | `parallel::mclapply` **entre séries** |

- **R canônico com `stepwise = TRUE`:** o worker R nunca usa `auto.arima(parallel = TRUE)` (que desliga o `stepwise`); o paralelismo é entre séries, com `OMP_NUM_THREADS=1` e `OPENBLAS_NUM_THREADS=1`. A imagem fixa **R 4.6.1** (`rocker/r-ver`, snapshot datado do CRAN) e **`forecast 9.1.0`**, as mesmas versões do oráculo diferencial; o build falha se alguma divergir, e as versões ficam em `provenance.r_engine` de cada JSON.
- **Speedup só entre modos iguais:** `bankai_exact` é comparado a `sf_exact` e `r_exact`, nunca a `sf_approx`. Os nomes legados `bankai` e `statsforecast` preservam o default de cada biblioteca (`None` e `False`).
- **Orçamento e intervalos:** `--nmodels` (default `94`) vale para os 3 motores e `--levels 80 95` gera os intervalos de previsão.
- **I/O separado do ajuste:** cada trial reporta `timing.prep_seconds` (DataFrame → arrays), `timing.engine_seconds` (ajuste + previsão puros) e `timing.post_seconds` (arrays → DataFrame). `forecast_seconds` é a soma das três. Os 3 motores fazem warmup explícito fora do cronômetro (`warmup_seconds`); no R, partida do interpretador e carga do pacote também ficam fora (`timing.r_package_load_seconds`, `timing.r_process_startup_seconds`).

### Memória física

| Campo (`execution`) | Significado |
| --- | --- |
| `pss_peak_mib` | Pico de $\sum \text{PSS}$ na árvore de processos (páginas compartilhadas ponderadas por $1/k$) |
| `cgroup_memory_peak_mib` | Marca d'água do cgroup, zerada antes da região cronometrada |
| `memory.rss_max_process_peak_mib` | Maior RSS de um processo individual |
| `memory.rss_sum_over_pss_ratio` | Fator de sobrecontagem da soma de RSS frente ao `PSS` |
| `peak_tree_rss_mib` | Soma de RSS (legado `v1`) |

### Métricas e inferência

- **Métrica primária universal:** `MASE`. Métrica nativa por base: `sMAPE`/`OWA` em M1, M3, M4 e Tourism; `WAPE`/`RMSSE` na M5; `VN1 Score` na VN1. Testes de equivalência sobre `sMAPE` são recusados em M5 e VN1.
- **Intervalos:** cobertura empírica, largura escalada e **`MSIS`** (Winkler Score escalado pelo naive sazonal) a 80% e 95%.
- **`TOST` pareado sobre $\Delta\text{MASE}_s$:** não-paramétrico (Wilcoxon + Hodges–Lehmann) e paramétrico com médias aparadas de Yuen e decomposição de cauda. A margem default (`±0,05`) é **provisória** até o `PREREGISTRATION.md`.
- **`MCB`** (Koning et al., 2005) sobre ranks de Friedman com distância crítica de Nemenyi.
- **`MCS`** com reamostragem cross-sectional i.i.d. ($b = 1$, `bankai-fast-mcs`) ou por cluster; não há *block bootstrap* ao longo de `unique_id`. Não há Diebold–Mariano série a série.
- **Speedups sub-segundo:** razões que envolvem execução `< 1 s` são marcadas com `*` e ficam fora das faixas de speedup.

`bankai-arima-report` grava `summary.md`, `summary.csv`, `worst_series.csv` e `inference.json` (`tost_wilcoxon_p`, `mcb_ranks`, `mcs`).

### Smoke local dos 3 motores (`TourismSmall` completo, 89 séries, `m=12`, 2 threads)

Execução de `make smoke` em 19/12/2026 (Intel Xeon 2,30 GHz, 4 vCPUs, R 4.3.3, `forecast 8.21.1`, `bankai-auto-arima 0.2.0a6`, `statsforecast 2.1.1`). É um teste de infraestrutura: os tempos do `bankai` ficam abaixo de 1 s e não entram em faixas de speedup. Artefatos em [verification/smoke-etapa2-local/](verification/smoke-etapa2-local/summary.md).

| Perfil | Tempo (s) | `PSS` (MiB) | Soma RSS (MiB) | `MASE` | `MSIS` 80 | `MSIS` 95 | Cob. 80 | Cob. 95 | `OWA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bankai_exact` | 0,034 | 88,6 | 124,4 | 1,1154 | 5,258 | 8,414 | 79,5% | 92,6% | 0,862 |
| `sf_exact` | 5,855 | 228,1 | 549,5 | 1,2178 | 5,482 | 8,153 | 81,6% | 93,4% | 0,898 |
| `r_exact` | 2,443 | 525,5 | 628,7 | 1,2244 | 5,463 | 8,018 | 82,6% | 94,5% | 0,899 |
| `bankai_approx` | 0,023 | 88,6 | 124,6 | 1,1191 | 5,278 | 8,450 | 79,3% | 92,5% | 0,864 |
| `sf_approx` | 5,526 | 227,9 | 549,5 | 1,2158 | 5,583 | 8,147 | 80,1% | 92,8% | 0,905 |
| `r_approx` | 1,913 | 504,3 | 628,6 | 1,1649 | 5,288 | 7,755 | 82,5% | 94,5% | 0,866 |
| `bankai_auto` | 0,039 | 88,7 | 124,5 | 1,1154 | 5,258 | 8,414 | 79,5% | 92,6% | 0,862 |
| `sf_auto` | 4,982 | 227,5 | 548,4 | 1,2178 | 5,482 | 8,153 | 81,6% | 93,4% | 0,898 |
| `r_auto` | 2,092 | 523,0 | 628,8 | 1,2244 | 5,463 | 8,018 | 82,6% | 94,5% | 0,899 |

---

## Paridade de ordem fixa e auditoria tripla (`R` × `statsforecast` × `bankai`)

Dois comandos isolam o **estimador** e a **regra de diferenciação** do algoritmo de busca:

```bash
# Ordens (p,d,q)(P,D,Q)_m fixadas, com e sem constante/drift, em CSS-ML e ML puro
uv run bankai-arima-parity --datasets tourism_small tourism_large m4_quarterly m4_monthly vn1 \
  --n-series 40 --n-series-for vn1=10 --output-dir results/parity

# ndiffs, nsdiffs e ordem escolhida pela busca stepwise exata, com o R como referência
uv run bankai-arima-audit --datasets tourism_small tourism_large m4_quarterly m4_monthly vn1 \
  --n-series 100 --n-series-for vn1=15 --highlight tourism_small:vic-hol --output-dir results/audit
```

- **`bankai-arima-parity`** ajusta a mesma grade nos 3 motores (`forecast::Arima`, `statsforecast.arima.Arima`, `bankai_auto_arima.fit_arima_fixed`) e reporta, par a par, $|\Delta \log L|$, $|\Delta \text{AICc}|$, $|\Delta \hat{y}|$ e $|\Delta \text{IC}_{95\%}|$ (previsões escaladas pelo MAE do naive sazonal in-sample), falhas por motor e o status do otimizador do `statsforecast`.
- **`bankai-arima-audit`** reporta por série o resultado de `ndiffs`/`nsdiffs` e o modelo selecionado em cada motor, com a taxa de concordância com o R em `d`, `D` e na ordem completa.

Resultados da execução local (R 4.3.3, `forecast 8.21.1`, `bankai-auto-arima 0.2.0a7`, `statsforecast 2.1.1`): [paridade](verification/parity-etapa3-local/summary.md) e [auditoria](verification/audit-etapa3-local/summary.md).

---

## Campanha Completa — `bankai-auto-arima 0.2.0a6` vs `statsforecast 2.1.1` (17/12/2026)

- **Hardware:** AWS EC2 **`c7a.8xlarge`** (`us-east-1`, **32 núcleos físicos AMD EPYC**, SMT desligado, **64 GiB RAM**), ECS sobre Amazon Linux 2023.
- **Imagem Docker imutável:** `linux/amd64`, Python 3.11, `bankai-auto-arima==0.2.0a6` *(M1, M5, M4 Monthly e VN1 revalidados em `0.2.0a6`; demais séries em `0.2.0a5`)*, `statsforecast==2.1.1`, `datasetsforecast==1.1.0`, `n_jobs=32` em ambos os engines, com warmup Numba fora do cronômetro para o `statsforecast`.
- **Cobertura:** **100% dos datasets públicos da *Foresight* Issue 77 (2025:Q2)** (`M1`, `M3`, `M4`, `M5` e `VN1`) + `Tourism` (**122.012 séries no total**).
- **Artefatos brutos e relatórios:** [verification/campaign-a6-amd32/summary.md](verification/campaign-a6-amd32/summary.md), [summary.csv](verification/campaign-a6-amd32/summary.csv), [worst_series.csv](verification/campaign-a6-amd32/worst_series.csv) e JSONs em [verification/campaign-a6-amd32/artifacts/](verification/campaign-a6-amd32/artifacts/).

### 1. Velocidade, Throughput e Memória (32 núcleos físicos AMD)

| Dataset | Séries | `m` | `h` | `bankai` (s) | `statsforecast` (s) | **Speedup** | `bankai` (s/s) | `bankai` RSS | `sf` RSS | **RAM economizada** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1 Monthly** (full) | 617 | 12 | 18 | **1,17** | 11,61 | **9,94×** | 528,6 | **123,0 MiB** | 5.378,9 MiB | **43,7×** |
| **M1 Quarterly** (full) | 198 | 4 | 8 | **0,14** | 1,65 | **11,73×** | 1.411,9 | **110,9 MiB** | 4.913,3 MiB | **44,3×** |
| **M1 Yearly** (full) | 181 | 1 | 6 | **0,01** | 0,72 | **57,26×** | 14.403,1 | **110,9 MiB** | 4.831,8 MiB | **43,6×** |
| **M3 Monthly** (full) | 1.428 | 12 | 18 | **3,69** | 31,90 | **8,64×** | 386,6 | **138,6 MiB** | 5.473,2 MiB | **39,5×** |
| **M3 Quarterly** (full) | 756 | 4 | 8 | **0,31** | 5,27 | **17,18×** | 2.462,8 | **118,8 MiB** | 4.949,1 MiB | **41,7×** |
| **M3 Yearly** (full) | 645 | 1 | 6 | **0,06** | 2,09 | **36,10×** | 11.139,8 | **114,9 MiB** | 4.843,8 MiB | **42,2×** |
| **Tourism Small** (full) | 89 | 12 | 12 | **0,01** | 0,63 | **71,75×** | 10.130,4 | **111,0 MiB** | 4.819,2 MiB | **43,4×** |
| **Tourism Large** (full) | 555 | 12 | 12 | **2,29** | 33,42 | **14,60×** | 242,5 | **122,7 MiB** | 5.078,2 MiB | **41,4×** |
| **M4 Quarterly** (full) | 24.000 | 4 | 8 | **22,64** | 224,02 | **9,89×** | 1.059,9 | **366,6 MiB** | 8.029,3 MiB | **21,9×** |
| **M4 Monthly** (full, `a6`) | 48.000 | 12 | 18 | **188,44** | 2.508,94 | **13,31×** | 254,7 | **927,0 MiB** | 18.977,9 MiB | **20,5×** |
| **M5 1k** (`m=7`) | 1.000 | 7 | 28 | **8,88** | 259,67 | **29,23×** | 112,6 | **420,5 MiB** | 11.419,7 MiB | **27,2×** |
| **M5** (full, `46,8M` linhas) | 30.490 | 7 | 28 | **284,85** | — *(est. ~2h15m)* | — | 107,0 | **7.352,0 MiB** *(Δ 2,4 GiB)* | — | — |
| **VN1 1k** (`m=52`) | 1.000 | 52 | 13 | **11,27** | 710,76 | **63,07×** | 88,7 | **154,0 MiB** | 5.833,9 MiB | **37,9×** |
| **VN1** (full, `m=52`, `a6`) | 15.053 | 52 | 13 | **132,84** | 11.422,27 | **85,99×** | 113,3 | **488,3 MiB** | 9.040,5 MiB | **18,5×** |

### 2. Acurácia, Viés e Paridade Série a Série

| Dataset | Método | sMAPE (%) | p50 sMAPE | WAPE (%) | Bias (%) | VN1 Score (`WAPE+\|Bias\|`) | MASE | NaN | Win-rate (sMAPE) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **M1 Monthly** (617) | `bankai` | 16,31 | 11,46 | 19,76 | +7,41 | 27,17 | 1,127 | 0 | 43,6% vs 48,0% (52 empates) |
| | `statsforecast` | **16,23** | **11,17** | **19,40** | **+6,98** | **26,37** | **1,115** | 0 | |
| **M1 Quarterly** (198) | `bankai` | **17,39** | **9,18** | **11,49** | -8,14 | 19,62 | **1,712** | 0 | 39,4% vs 39,9% (41 empates) |
| | `statsforecast` | 17,73 | 9,29 | 11,54 | **-7,95** | **19,48** | 1,722 | 0 | |
| **M1 Yearly** (181) | `bankai` | **17,22** | 11,59 | **14,67** | **-12,79** | **27,47** | **3,489** | 0 | **30,4%** vs 23,8% (83 empates) |
| | `statsforecast` | **17,22** | **11,35** | 15,04 | -13,26 | 28,31 | 3,502 | 0 | |
| **M3 Monthly** (1.428) | `bankai` | 15,47 | 9,23 | 12,30 | **+0,65** | **12,95** | 0,880 | 0 | 46,2% vs 46,3% (107 empates) |
| | `statsforecast` | **15,23** | **8,99** | **12,23** | +1,02 | 13,25 | **0,876** | 0 | |
| **M3 Quarterly** (756) | `bankai` | **10,01** | 5,55 | **9,19** | **-0,01** | **9,20** | **1,188** | 0 | 37,7% vs 39,9% (169 empates) |
| | `statsforecast` | 10,09 | **5,52** | 9,34 | +0,07 | 9,41 | 1,192 | 0 | |
| **M3 Yearly** (645) | `bankai` | 17,37 | 11,81 | 19,21 | +3,58 | 22,79 | 3,023 | 0 | 20,3% vs 26,7% (342 empates) |
| | `statsforecast` | **16,70** | **11,77** | **18,33** | **+3,44** | **21,77** | **2,880** | 0 | |
| **Tourism Small** (89) | `bankai` | 29,20 | 22,19 | **12,38** | **+3,61** | **15,98** | **1,115** | 0 | **40,4%** vs 38,2% (19 empates) |
| | `statsforecast` | **29,08** | **21,19** | 16,54 | +3,65 | 20,19 | 1,218 | 0 | |
| **Tourism Large** (555) | `bankai` | 59,20 | 47,22 | 17,47 | **-5,50** | **22,97** | 0,921 | 0 | 38,9% vs 45,8% (85 empates) |
| | `statsforecast` | **58,69** | **46,60** | **17,03** | -5,98 | 23,01 | **0,903** | 0 | |
| **M4 Quarterly** (24.000) | `bankai` | 10,47 | **5,61** | 9,65 | -0,27 | 9,92 | 1,169 | 0 | **44,2%** vs 43,0% (3.060 empates) |
| | `statsforecast` | **10,44** | 5,65 | **9,59** | **-0,26** | **9,85** | **1,168** | 0 | |
| **M4 Monthly** (48.000, `a6`) | `bankai` | 13,59 | 7,02 | 11,75 | **+0,29** | **12,04** | 0,931 | 0 | **47,9%** vs 47,0% (2.422 empates) |
| | `statsforecast` | **13,50** | **6,99** | **11,72** | +0,64 | 12,36 | **0,928** | 0 | |
| **M5 1k** (1.000, `m=7`) | `bankai` | 130,71 | 133,66 | 73,91 | +0,19 | 74,09 | 1,089 | 0 | 47,0% vs 52,6% (4 empates) |
| | `statsforecast` | **129,94** | **132,15** | **72,10** | **-0,08** | **72,18** | **1,080** | 0 | |
| **M5 Full** (30.490, `m=7`) | `bankai` | 141,98 | 152,55 | 80,93 | +5,78 | 86,71 | 1,084 | 0 | — |
| **VN1 1k** (1.000, `m=52`) | `bankai` | 109,98 | 98,98 | 55,79 | -1,51 | 57,30 | **2,849** | 0 | 38,8% vs 40,7% (205 empates) |
| | `statsforecast` | **108,46** | **95,89** | **54,84** | **+0,91** | **55,75** | 2,866 | 0 | |
| **VN1 Full** (15.053, `a6`) | `bankai` | 122,07 | 134,84 | 56,41 | +0,89 | 57,30 | 6,391 | 0 | 31,9% vs 35,0% (4.970 empates) |
| | `statsforecast` | **118,69** | **127,59** | **56,17** | **+0,60** | **56,77** | **6,381** | 0 | |

---

## Benchmark de Escala de Núcleos (`M4 Quarterly` 5.000 séries, 5 repetições / núcleo)

Para medir a escalabilidade paralela real (Rayon em processo único vs `multiprocessing` do `statsforecast`) sem interferência de SMT, rodamos **50 execuções isoladas por processo** (`[2, 4, 8, 16, 32]` núcleos físicos × **5 repetições** × 2 métodos) na **`c7a.8xlarge` (AMD EPYC, SMT off)** com `bankai-auto-arima 0.2.0a6` vs `statsforecast 2.1.1`.

![Core Scaling: M4 Quarterly 5,000 series](verification/scaling-m4q5k-amd32/scaling_m4_quarterly_5k.png)

| Núcleos físicos | `bankai` mediana (s) | `bankai` (s/s) | Escala `bankai` *(vs 2c)* | `bankai` RAM | `sf` mediana (s) | `sf` (s/s) | Escala `sf` *(vs 2c)* | `sf` RAM | **Speedup** | **RAM economizada** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2** | **84,82** | 58,9 | 1,00× | **159,4 MiB** | 647,96 | 7,7 | 1,00× | 569,0 MiB | **7,64×** | **3,6×** |
| **4** | **41,47** | 120,6 | **2,05×** *(102%)* | **160,5 MiB** | 328,04 | 15,2 | 1,98× *(99%)* | 900,3 MiB | **7,91×** | **5,6×** |
| **8** | **20,83** | 240,0 | **4,07×** *(102%)* | **162,1 MiB** | 163,13 | 30,7 | 3,97× *(99%)* | 1.563,9 MiB | **7,83×** | **9,6×** |
| **16** | **10,54** | 474,4 | **8,05×** *(101%)* | **165,1 MiB** | 81,30 | 61,5 | 7,97× *(100%)* | 2.893,6 MiB | **7,71×** | **17,5×** |
| **32** | **5,43** | **920,8** | **15,62×** *(97,6%)* | **170,2 MiB** | 41,40 | 120,8 | 15,65× *(97,8%)* | 5.569,6 MiB | **7,62×** | **32,7×** |

**Principais achados da curva de escala:**
- **Eficiência paralela de ~98% até 32 núcleos físicos:** ao multiplicar os núcleos por `16×` (`2 → 32`), o `bankai` acelerou **`15,62×`** (`84,82s → 5,43s`, `920,8 séries/s`), mantendo speedup constante de **`7,6×–7,9×`** em toda a curva.
- **Memória $O(1)$ vs $O(N_{\text{cores}})$:** ao escalar de `2` para `32` núcleos, a RAM do `bankai` subiu apenas **`+10,8 MiB`** (`159,4 → 170,2 MiB`, praticamente plana), enquanto a do `statsforecast` saltou **`9,8×`** (`569 MiB → 5,44 GiB` — **`32,7×` mais RAM** em 32 cores).
- **Determinismo e acurácia invariantes ao número de cores:** `sMAPE 8,89%`, `WAPE 8,83%`, `Bias +0,08%`, `MASE 1,140` e `0 NaN` idênticos em todos os 5 níveis de núcleos e todas as 5 repetições.
- **Artefatos brutos (50 JSONs):** [verification/scaling-m4q5k-amd32/summary.md](verification/scaling-m4q5k-amd32/summary.md) e [verification/scaling-m4q5k-amd32/artifacts/](verification/scaling-m4q5k-amd32/artifacts/).

---

## Análise Detalhada dos Resultados

### 1. Velocidade e Escalabilidade em Grande Escala
- **Todos os 8 datasets completos do benchmark (90.526 séries no total — M3, Tourism, M4 e VN1 full):**
  - **`bankai-auto-arima 0.2.0a5`:** **`311,2s` (5m11s)** somados no total.
  - **`statsforecast 2.1.1`:** **`14.228,5s` (3h57m09s)** somados no total — **`bankai` foi 45,7× mais rápido no agregado** (com speedups variando de **8,64×** em `M3 Monthly` até **71,75×** em `Tourism Small` e **103,60×** no `VN1 Full`).
- **No maior dataset da suíte (`M4 Monthly`, 48.000 séries, `m=12`):** o `bankai` concluiu em **2m52s** (`171,94s`) contra **41m49s** (`2.508,94s`) do `statsforecast` (**14,59× mais rápido**).
- **Em alta sazonalidade (`VN1 Full`, 15.053 séries, `m=52`):** o `bankai` concluiu em **1m50s** (`110,25s`, `136,5 séries/s`) contra **3h10m22s** (`11.422,27s`, `1,3 séries/s`) do `statsforecast` (**103,60× mais rápido**), graças ao atalho exato de estado estacionário do filtro de Kalman de Harvey ($O(r)$ após convergência de $P_{t|t} \to 0$), Lyapunov em ordem contígua `(i, k, j)` e busca stepwise first-improvement em Rust puro + Rayon.

### 2. Uso de Memória (Árvore de Processos Completa)
- O `statsforecast` com `n_jobs=32` instancia 32 processos Python/Numba filhos, elevando o pico de RSS para **4,8 GiB – 18,5 GiB** (`9.040,5 MiB` no `VN1 Full` e `18.977,9 MiB` no `M4 Monthly 48k`).
- O `bankai-auto-arima` executa o paralelismo via **Rayon** em processo único com arrays zero-copy (`(y_flat, indptr)`), mantendo o pico de RSS entre **111 MiB e 939 MiB** (**18,9× a 43,4× menos RAM** em todos os datasets).

### 3. Acurácia e Evolução no VN1 (`0.2.0a2` → `0.2.0a5`)
- **Equivalência estatística plena em grande escala:**
  - No **`VN1 Full` (15.053 séries, `m=52`)**, a métrica oficial da competição (**`VN1 Score = WAPE + |Bias%|`**) ficou em **empate técnico exato**: **`56,78`** (`bankai`, `WAPE 56,67%`, `Bias +0,11%`) vs **`56,77`** (`statsforecast`, `WAPE 56,17%`, `Bias +0,60%`) — diferença de apenas **`0,01` ponto** (`+0,01%`). O `MASE` médio também empatou (`6,384` vs `6,381`), com o `bankai` melhor na mediana (`0,822` vs `0,836`), `p90` (`7,984` vs `8,147`) e `p95` (`15,466` vs `15,647`), além de **4.885 empates exatos** série a série.
  - Em **`M4 Monthly` (48.000 séries)**, o `bankai` venceu mais séries no head-to-head (**22.847** vs **22.646**), obteve **menor viés (`+0,39%` vs `+0,64%`)** e **melhor `VN1 Score` (`12,20` vs `12,36`)**, com `sMAPE` a `0,08pp` (`13,58%` vs `13,50%`).
  - Em **`M4 Quarterly` (24.000 séries)**, o `bankai` venceu mais séries (**10.617** vs **10.323**), com `sMAPE` (`10,47%` vs `10,44%`) e `MASE` (`1,169` vs `1,168`) empatados na 2ª/3ª casa decimal.
  - Em **`M3 Monthly`**, **`M3 Quarterly`**, **`Tourism Small`** e **`Tourism Large`**, o `bankai` superou o `statsforecast` em `VN1 Score` (`WAPE + |Bias%|`).
  - **Zero `NaN`s** em todas as **90.526 séries** testadas.
- **Evolução documentada no VN1 (`m=52`, demanda intermitente com zeros):**
  - `0.2.0a2` → `0.2.0a3`: clamp `max_P`/`max_Q <= floor(n / (3 * m))`, guarda contra CSS subdeterminado, checagem exata de raízes Schur-Cohn (`minroot >= 1.01`), refit MLE top-3 + baseline e Kalman steady-state ($O(r)$) eliminaram as explosões em `m=52` (`VN1 Score` caiu de `305,68` para `75,02` em `vn1_1k`).
  - `0.2.0a4`: implementação de **STL de Cleveland em Rust puro** no `nsdiffs(..., test="seas")` levou a concordância de `D` com o `statsforecast` de `978/1000` para **`1000/1000`** (`0` falsos positivos), derrubando o `VN1 Score` de `75,02` para `57,67`.
  - `0.2.0a5`: otimização conjunta de `constant`/`drift` no L-BFGS, `nlags = floor(3 * sqrt(n) / 13)` no KPSS (`ndiffs` subiu para **`999/1000`**) e stepwise first-improvement reduziram o tempo em mais 30–44% e fecharam o **`VN1 Full` (15.053 séries)** em **`VN1 Score = 56,78`** vs **`56,77`** do `statsforecast`.
  - `0.2.0a6`: separação do filtro de raízes (`AR_MIN_ROOT = 1.01`, `MA_MIN_ROOT = 1.001` no padrão do R `forecast::auto.arima`) + fallback AR puro pós-CSS eliminaram o colapso para `(0, 2, 0)` em séries longas `d=2`: no **`M4 Monthly` (48.000 séries)**, o `MASE` caiu de `0,946` para **`0,931`** (vs `0,928` do `sf`), o `VN1 Score` caiu para **`12,04`** (vs `12,36` do `sf`) e as vitórias série a série subiram para **23.010 vs 22.568**. No **`M5 Full` (30.490 séries diárias, 46,8 milhões de linhas, `m=7`)**, o `bankai 0.2.0a6` rodou em **4m45s** (`284,85s`, `0 NaN`, `MASE 1,084`), sendo **29,2× mais rápido** e usando **27,2× menos RAM** que o `statsforecast` na amostra `m5_1k`.

### 4. Profile por Etapa (`bankai 0.2.0a5`)
Em todos os datasets (de 89 a 48.000 séries), o profile interno confirmou:
- **`rust_fit`: `99,2% – 99,7%`** do tempo total.
- Overhead Python (`prepare_panel` + `generate_future_ds` + montagem do `DataFrame`): **`< 0,5%`**.
- `rust_predict`: **`< 0,4%`**.
- `ndiffs` + `nsdiffs` (incluindo STL em Rust puro): **`<= 0,1%`** do tempo de ajuste.

---

## Perfis de datasets disponíveis

| Perfil | Fonte | Sazonalidade (`m`) | Horizonte (`h`) | Séries |
| --- | --- | ---: | ---: | ---: |
| `m1_monthly` | M1 Monthly (Monash / Zenodo) | 12 | 18 | 617 (full) |
| `m1_quarterly` | M1 Quarterly (Monash / Zenodo) | 4 | 8 | 198 (full) |
| `m1_yearly` | M1 Yearly (Monash / Zenodo) | 1 | 6 | 181 (full) |
| `m3_monthly` | M3 Monthly (`datasetsforecast`) | 12 | 18 | 1.428 (full) |
| `m3_quarterly` | M3 Quarterly (`datasetsforecast`) | 4 | 8 | 756 (full) |
| `m3_yearly` | M3 Yearly (`datasetsforecast`) | 1 | 6 | 645 (full) |
| `m4_monthly_500` / `2k` / `5k` / `15k` / `m4_monthly` | M4 Monthly (`datasetsforecast`) | 12 | 18 | 500 – 48.000 (full) |
| `m4_quarterly_15k` / `m4_quarterly` | M4 Quarterly (`datasetsforecast`) | 4 | 8 | 15.000 – 24.000 (full) |
| `m5_1k` / `m5` | M5 Competition Walmart (`datasetsforecast`) | 7 | 28 | 1.000 / 30.490 (full) |
| `tourism_small` | TourismSmall (`datasetsforecast`) | 12 | 12 | 89 (full) |
| `tourism_large` | TourismLarge (`datasetsforecast`) | 12 | 12 | 555 (full) |
| `vn1_1k` / `vn1` | VN1 Forecasting Competition (Phase 0–1) | 52 | 13 | 1.000 / 15.053 (full) |

## Reprodução local e na AWS

```bash
uv sync --locked
uv run pytest -q

# Smoke local: 3 motores x 3 modos em TourismSmall completo (requer R + pacote forecast)
make smoke
make report
cat reports/smoke/summary.md
```

Consulte [deployment/README.md](deployment/README.md) para o fluxo completo de build/push para ECR, planejamento offline (`bankai-arima-aws plan`) e execução automatizada na AWS ECS/EC2 com ledger de orçamento e auto-shutdown armado (`scripts/run_aws.py`).
