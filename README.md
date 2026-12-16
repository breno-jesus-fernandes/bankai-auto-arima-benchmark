# Bankai Auto ARIMA Benchmark

Benchmark reproduzível, isolado por processo e containerizado (`linux/amd64`) comparando [**bankai-auto-arima**](https://github.com/breno-jesus-fernandes/bankai-auto-arima) contra o [**Nixtla StatsForecast**](https://github.com/Nixtla/statsforecast) (`AutoARIMA`) em datasets públicos de previsão de séries temporais (M3, M4 — incluindo recortes de 15k séries e full — e Tourism).

Inspirado na metodologia do [bankai-boruta-benchmark](https://github.com/breno-jesus-fernandes/bankai-boruta-benchmark):

- **Isolamento por processo:** cada `(dataset, threads, repeat, method)` executa em um processo OS limpo, com métodos intercalados entre repetições.
- **Afinidade física de CPU (Linux):** lê a topologia física (`/sys/devices/system/cpu/cpu*/topology`) e fixa 1 thread lógica por núcleo físico; BLAS/OpenMP/NumExpr/Numba ficam em 1 thread para evitar oversubscription.
- **Memória justa (árvore de processos):** o processo pai amostra o RSS total da árvore de processos (incluindo workers filhos criados pelo `statsforecast` via `n_jobs`) a cada 5 ms, além de registrar `VmHWM` no Linux.
- **Diagnóstico de acurácia e cauda:** mede `sMAPE` global, `MASE`, `MAE`, `RMSE`, `WAPE`, quantis por série (`p50`, `p90`, `p95`, `p99`, `max`), contagem de séries com `NaN`/`Inf`/explosão (`> 10× max(|y_train|)`), e exporta `worst_series.csv` com as séries onde o `bankai-auto-arima` mais diverge do `statsforecast`.
- **Docker + AWS ECS sobre EC2 (`c7a.*`):** container `linux/amd64` determinístico e provisionamento via CloudFormation com SMT desligado (`ThreadsPerCore=1`), teto de tempo com auto-shutdown armado no AutoScaling antes de subir capacidade paga e upload automático dos artefatos para S3.

## Perfis de datasets disponíveis

| Perfil | Fonte (`datasetsforecast`) | Sazonalidade (`m`) | Horizonte (`h`) | Séries |
| --- | --- | ---: | ---: | ---: |
| `m3_monthly` | M3 Monthly | 12 | 18 | 1.428 (full) |
| `m3_quarterly` | M3 Quarterly | 4 | 8 | 756 (full) |
| `m3_yearly` | M3 Yearly | 1 | 6 | 645 (full) |
| `m4_monthly_15k` | M4 Monthly | 12 | 18 | 15.000 |
| `m4_monthly` | M4 Monthly | 12 | 18 | 48.000 (full) |
| `m4_quarterly_15k` | M4 Quarterly | 4 | 8 | 15.000 |
| `m4_quarterly` | M4 Quarterly | 4 | 8 | 24.000 (full) |
| `tourism_small` | TourismSmall | 12 | 12 | 89 (full) |
| `tourism_large` | TourismLarge | 12 | 12 | 555 (full) |

Qualquer perfil aceita `--max-series N` e `--seed S` para recortes determinísticos.

## Uso local

```bash
uv sync --locked
uv run pytest -q

# Smoke rápido (10 séries do M3 Monthly, 2 threads, salvando métricas por série)
make smoke
make report
cat reports/smoke/summary.md
```

### Rodando em escala localmente ou em uma EC2 via Docker

```bash
# Build da imagem linux/amd64 reproduzível
make docker-build

# Smoke dentro do container
make docker-smoke

# Rodada customizada (ex.: M4 Monthly 15k séries em 16 núcleos físicos, salvando worst_series.csv)
docker run --rm --platform linux/amd64 \
  -v "$PWD/results:/results" \
  bankai-arima-benchmark:dev \
  --datasets m4_monthly_15k \
  --threads 16 \
  --repeats 1 \
  --save-series-metrics \
  --output-dir /results/m4-15k

# Gerar relatório consolidado + top 50 séries com maior divergência
uv run bankai-arima-report results/m4-15k --output reports/m4-15k
```

## Execução na AWS (ECS sobre EC2 `c7a.*`)

Consulte [deployment/README.md](deployment/README.md) para o fluxo completo de build/push para ECR, planejamento offline (`bankai-arima-aws plan`) e execução automatizada com auto-shutdown armado (`scripts/run_aws.py`).
