# 13 - Batch Pipeline and Deployment

> A model that runs from a laptop notebook is a result. A model a business
> depends on is a scheduled job that validates its own inputs, fails loudly on
> the right line, and leaves a record of every run. This is the layer that turns
> the forecasting and inventory code into something you can put on a cron.

## The pipeline

The system is a linear batch job. One run takes raw data to costed stocking
decisions in a fixed sequence:

```
validate  ->  baseline (point forecast)  ->  inventory (newsvendor decisions)
```

The uncertainty (quantile) and retail-depth stages plug into the same runner;
the three above are the default path from input to decision.

The runner is [`src/pipeline.py`](../src/pipeline.py). It executes each stage as
its own subprocess (`python -m src.<stage>`), logs a structured status line per
stage, stops on the first failure, and writes a run manifest.

```bash
python -m src.pipeline --mode validation                  # print the plan
python -m src.pipeline --mode validation --run            # execute
python -m src.pipeline --run --stages validate,inventory  # a subset
python -m src.pipeline --run --from baseline              # resume onward
```

### Why subprocess-per-stage, not one process

Two properties fall out of running each stage as a separate process, and both
matter in production:

- **Memory isolation.** The training stage needs tens of GB. A single long-lived
  process would hold that for the whole run; a subprocess releases it at stage
  exit, so the light stages before and after run in a small footprint.
- **Faithful to the cloud.** On a managed batch service each stage is a separate
  container invocation. The local runner models the real execution graph rather
  than a convenient in-process shortcut, so what runs on a laptop and what runs
  in the cloud are the same shape.

### The input-validation gate

The first stage is [`src/run_validate.py`](../src/run_validate.py), which runs the
data contracts in [`src/validate.py`](../src/validate.py): schema, contiguous day
coverage, the expected store set, no nulls, positive prices, and (before any
model touches it) the training slice is non-empty. A bad input stops the run here
with a message that names the problem, instead of failing deep inside pandas or
LightGBM with something an on-call engineer cannot act on. That empty-training-
slice check exists because it was a real failure during end-to-end testing:
LightGBM reported it only as "Input data must be 2 dimensional and non empty".

### The run manifest

Every run writes `outputs/runs/<run_id>/manifest.json` recording the run id (a
UTC timestamp), start and finish times, the mode, and each stage's status, exit
code, and duration. It is the audit trail: what ran, when, and whether it
succeeded.

## Deploying it on a cloud service

The runner is deliberately orchestrator-agnostic. A scheduler only needs to
invoke stages; it does not need to know what they do. That keeps the deployment
decision separate from the code.

### Why not Airflow

Managed Airflow (GCP Cloud Composer) earns its keep with many interdependent
DAGs, a team sharing them, and complex backfills, enough to justify a scheduler,
webserver, and metadata database running around the clock. Composer idles at
roughly a few hundred dollars a month before a single task runs. This pipeline is
one linear job on a daily or weekly cron. Paying for an always-on orchestrator to
run it is the over-engineering trap.

### The recommended shape (GCP)

- **Cloud Scheduler** (managed cron) triggers the run.
- **Cloud Run Jobs** run the light, containerized stages: validate, inventory,
  and the retail-depth benchmarks. Serverless, billed per minute of execution,
  scaled to zero between runs.
- **GCP Batch** runs the one heavy stage. The full train needs about 30 GB of
  RAM; Cloud Run Jobs cap at 32 GB, so training sits right at the edge. Batch
  provisions a right-sized VM, runs the stage, and tears it down, which is both
  safer and cheaper for a job that runs briefly and rarely.
- **GCP Workflows** (optional) sequences the two execution homes if you want the
  wiring managed rather than driven by the Python runner inside one container.

The same design maps cleanly onto AWS (EventBridge, Step Functions, SageMaker or
AWS Batch, ECS/Fargate), which is what the earlier `legacy/` SageMaker path
targeted. Nothing in `src/` is tied to either cloud.

### What is still open before a real deployment

The runner, the input contracts, and CI (see below) are in place. Full production
hardening beyond that is deliberately not done yet, and is honest to name:

- **Config-driven runs.** Paths and some artifact filenames are still constants
  in [`src/config.py`](../src/config.py); a deployment wants an as-of date and
  paths supplied by config or environment, not code edits.
- **Versioned artifacts.** Predictions and models write to fixed filenames. A
  scheduled system wants run-id or date-prefixed artifacts in object storage plus
  a model registry, so any day's decisions are reproducible.
- **Observability.** Stages log to stdout and the manifest captures per-run
  status. Metric emission (accuracy, fill rate, run duration), drift checks, and
  alerting are the next layer.

## Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs pyflakes and the
test suite on every push and pull request. The tests that need the M5 data (the
WRMSSE, WSPL, and leakage checks) skip cleanly when the files are absent, so the
metric math, economics, reconciliation, intermittent, cold-start, safety-stock,
data-contract, and pipeline-runner tests all gate the merge without shipping the
dataset.

## Correctness

`tests/test_validate.py` pins the data contracts (each specific violation raises
a typed `DataContractError`, and the empty-fold guard names the fold).
`tests/test_pipeline.py` pins the runner machinery with injected fake stages:
stages run in order, a failure stops the pipeline and marks later stages skipped,
the manifest is written and well-formed, and stage selection (`--stages`,
`--from`) preserves the canonical order. Neither test file needs the M5 data, so
both run in CI.
