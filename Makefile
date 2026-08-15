# Common entry points. Run `make help` for the list.
# Everything uses PYTHONPATH=. so the top-level `src` package imports cleanly.
.PHONY: help install test lint figures validate pipeline docker clean

export PYTHONPATH := .

help:                ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-12s\033[0m %s\n", $$1, $$2}'

install:             ## Install pinned dependencies
	pip install -r requirements.txt

test:                ## Run the test suite (metrics, economics, leakage)
	pytest

lint:                ## Static checks (unused imports, style)
	python -m pyflakes src tests

figures:             ## Regenerate the figures in docs/img
	python -m src.plots

validate:            ## Run the input data contracts (pipeline gate)
	python -m src.run_validate --mode validation

pipeline:            ## Print the batch-pipeline plan (add ARGS="--run" to execute)
	python -m src.pipeline --mode validation $(ARGS)

docker:              ## Build the one-image-per-stage container
	docker build -t walmart-forecasting:local .

dashboard:           ## Launch the local results dashboard
	streamlit run src/dashboard.py

clean:               ## Remove caches and generated artifacts (keeps committed results)
	rm -rf outputs/cache/* outputs/*.log **/__pycache__ .pytest_cache
