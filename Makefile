CONTAINER_ENGINE ?= docker
# linux/amd64 or linux/arm64 (the image carries Python engines + R forecast on both).
PLATFORM ?= linux/amd64

.PHONY: install test smoke report docker-build docker-smoke

install:
	uv sync --locked

test:
	uv run pytest -q

smoke:
	uv run bankai-arima-bench --datasets m3_monthly --max-series 10 --threads 2 --repeats 1 --no-strict-topology --save-series-metrics --output-dir results/smoke

report:
	uv run bankai-arima-report results/smoke --output reports/smoke

docker-build:
	$(CONTAINER_ENGINE) build --platform $(PLATFORM) --build-arg VCS_REF=$$(git rev-parse HEAD) -t bankai-arima-benchmark:dev .

docker-smoke: docker-build
	$(CONTAINER_ENGINE) run --rm --platform $(PLATFORM) bankai-arima-benchmark:dev --datasets m3_monthly --max-series 10 --threads 2 --repeats 1 --no-strict-topology --output-dir /tmp/smoke
