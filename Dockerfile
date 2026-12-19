# Multi-arch image (linux/amd64 and linux/arm64). The target platform is chosen
# at build time with `docker build --platform <platform>`; no stage pins it.
FROM python:3.11-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.13.1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.11-slim-bookworm
ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision=$VCS_REF \
      bankai.benchmark.protocol="arima-foresight-v2"
# R reference engine: forecast::auto.arima from the distribution archive, which
# ships identical package versions for amd64 and arm64. The exact R and
# `forecast` versions are recorded in every trial JSON (provenance.r_engine).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 ca-certificates r-base-core r-cran-forecast \
    && rm -rf /var/lib/apt/lists/* \
    && Rscript -e 'library(forecast); cat(R.version.string, as.character(packageVersion("forecast")), "\n")' \
    && useradd --create-home benchmark
WORKDIR /app
COPY --from=build --chown=benchmark:benchmark /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
USER benchmark
ENTRYPOINT ["bankai-arima-bench"]
CMD ["--datasets", "m3_monthly", "--max-series", "10", "--threads", "2", "--repeats", "1", "--no-strict-topology"]
