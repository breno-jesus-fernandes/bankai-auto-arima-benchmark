# Multi-arch image (linux/amd64 and linux/arm64). The target platform is chosen
# at build time with `docker build --platform <platform>`; no stage pins it.
#
# The R reference engine is pinned to the versions of the differential oracle:
# R 4.6.1 (rocker/r-ver, CRAN snapshot fixed by the base image) and forecast 9.1.0.
ARG R_VERSION=4.6.1

FROM python:3.11-slim-bookworm AS uv
RUN pip install --no-cache-dir uv==0.13.1

FROM rocker/r-ver:${R_VERSION}
ARG R_VERSION
ARG FORECAST_VERSION=9.1.0
ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision=$VCS_REF \
      bankai.benchmark.protocol="arima-foresight-v2" \
      bankai.benchmark.r-version=$R_VERSION \
      bankai.benchmark.forecast-version=$FORECAST_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# forecast and its dependencies come from the dated CRAN snapshot of the base
# image. If that snapshot carries another forecast release, the exact version
# is installed from the CRAN archive. The build fails unless both versions match.
ENV FORECAST_VERSION=$FORECAST_VERSION EXPECTED_R_VERSION=$R_VERSION
RUN Rscript -e 'want <- Sys.getenv("FORECAST_VERSION"); \
      install.packages("forecast"); \
      if (as.character(packageVersion("forecast")) != want) { \
        install.packages("remotes"); \
        remotes::install_version("forecast", version = want, upgrade = "never", repos = "https://cloud.r-project.org") \
      }; \
      library(forecast); \
      got_r <- paste(R.version$major, R.version$minor, sep = "."); \
      cat("R", got_r, "forecast", as.character(packageVersion("forecast")), "\n"); \
      stopifnot(as.character(packageVersion("forecast")) == want, got_r == Sys.getenv("EXPECTED_R_VERSION"))'

COPY --from=uv /usr/local/bin/uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv python install 3.11 \
    && uv sync --locked --no-dev --no-editable --python 3.11 \
    && useradd --create-home benchmark \
    && chown -R benchmark:benchmark /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
USER benchmark
ENTRYPOINT ["bankai-arima-bench"]
CMD ["--datasets", "m3_monthly", "--max-series", "10", "--threads", "2", "--repeats", "1", "--no-strict-topology"]
