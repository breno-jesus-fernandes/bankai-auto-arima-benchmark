CONTAINER_ENGINE ?= docker
# linux/amd64 or linux/arm64 (the image carries Python engines + R forecast on both).
PLATFORM ?= linux/amd64

.PHONY: install test smoke report replicate-paper edge-cases docker-build docker-smoke

install:
	uv sync --locked

test:
	uv run pytest -q

# Full seasonal base (TourismSmall, 89 monthly series) on the three engines under
# every paired approximation mode, with 80/95% intervals and physical memory (PSS).
SMOKE_DATASET ?= tourism_small
SMOKE_METHODS ?= bankai_exact sf_exact r_exact bankai_approx sf_approx r_approx bankai_auto sf_auto r_auto
SMOKE_ARGS = --datasets $(SMOKE_DATASET) --methods $(SMOKE_METHODS) --threads 2 --repeats 1 --levels 80 95 --no-strict-topology --save-series-metrics

smoke:
	uv run bankai-arima-bench $(SMOKE_ARGS) --output-dir results/smoke

report:
	uv run bankai-arima-report results/smoke --output reports/smoke

edge-cases:
	uv run bankai-arima-edge-cases --methods bankai_exact sf_exact r_exact --output-dir verification/campaign-v100/edge_cases

replicate-paper:
	uv run bankai-arima-paper-export --verification-dir verification --output-dir paper_artifacts --expected-version 1.0.0

docker-build:
	$(CONTAINER_ENGINE) build --platform $(PLATFORM) --build-arg VCS_REF=$$(git rev-parse HEAD) -t bankai-arima-benchmark:dev .

docker-smoke: docker-build
	$(CONTAINER_ENGINE) run --rm --platform $(PLATFORM) bankai-arima-benchmark:dev $(SMOKE_ARGS) --output-dir /tmp/smoke
