FROM --platform=linux/amd64 python:3.11-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.13.1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM --platform=linux/amd64 python:3.11-slim-bookworm
ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision=$VCS_REF \
      bankai.benchmark.protocol="arima-foresight-v1"
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home benchmark
WORKDIR /app
COPY --from=build --chown=benchmark:benchmark /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER benchmark
ENTRYPOINT ["bankai-arima-bench"]
CMD ["--datasets", "m3_monthly", "--max-series", "10", "--threads", "2", "--repeats", "1", "--no-strict-topology"]
