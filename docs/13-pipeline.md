# 13 - Batch Pipeline, MLOps Stack, and Deployment

> A model that runs from a laptop notebook is a result. A model a business
> depends on is a scheduled job that validates its own inputs, versions every
> model it trains, fails loudly on the right line, and leaves a record of every
> run. This is the layer that turns the forecasting and inventory code into a
> production batch pipeline.

The stack here follows what 2026 ML and data-science job descriptions actually
ask for: containerized stages, an orchestrator, an experiment-tracking and
model-registry service, infrastructure as code, CI, and drift monitoring. Each
piece below names the tool and shows where it lives in the repo.

## The pipeline

The system is a linear batch job that takes raw data to costed stocking
decisions:

```
validate -> features -> train_point -> train_quantile -> inventory -> drift
```

Two layers run this same graph:

- **Portable runner** ([`src/pipeline.py`](../src/pipeline.py)) for local and
  container runs. It executes each stage as its own subprocess, logs a structured
  status line, stops on the first failure, and writes a run manifest.
- **Airflow DAG** ([`airflow/dags/forecasting_pipeline.py`](../airflow/dags/forecasting_pipeline.py))
  for scheduled cloud runs. Same stages, same order, wrapped with a schedule,
  retries, and per-task logging.

Both exist on purpose: the runner keeps the pipeline runnable and testable with
no orchestrator installed, and the DAG is the production entry point. Because the
DAG only calls the stages, the two never disagree about what the pipeline does.

```bash
python -m src.pipeline --mode validation                  # print the plan
python -m src.pipeline --mode validation --run            # execute locally
python -m src.pipeline --run --stages validate,inventory  # a subset
python -m src.pipeline --run --from baseline              # resume onward
```

## The MLOps stack (what maps to what)

| Concern | Tool | In this repo |
|---|---|---|
| Packaging | **Docker** (one image, stage chosen by command) | [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore) |
| Cloud training | **AWS SageMaker** (bring-your-own-container) | [`src/sagemaker_train.py`](../src/sagemaker_train.py), [`src/sagemaker_launch.py`](../src/sagemaker_launch.py) |
| Orchestration | **Apache Airflow** (managed: **MWAA**) | [`airflow/dags/`](../airflow/dags/), [`airflow/docker-compose.yaml`](../airflow/docker-compose.yaml) |
| Experiment tracking + model registry | **MLflow** | [`src/tracking.py`](../src/tracking.py), wired into [`src/cv.py`](../src/cv.py) |
| Input validation | data contracts | [`src/validate.py`](../src/validate.py), [`src/run_validate.py`](../src/run_validate.py) |
| Drift monitoring | **PSI** (Evidently / SageMaker Model Monitor compatible) | [`src/drift.py`](../src/drift.py), [`src/run_drift.py`](../src/run_drift.py) |
| Result storage + BI | **S3 → Athena → Streamlit** | [`src/run_report.py`](../src/run_report.py), [`src/storage.py`](../src/storage.py), [`infra/athena/`](../infra/athena/), [`src/dashboard.py`](../src/dashboard.py) |
| Infrastructure as code | **Terraform** (AWS) | [`infra/terraform/`](../infra/terraform/) |
| CI | **GitHub Actions** | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) |

### Serving and BI (pipeline → S3 → Athena → dashboard)

The reporting stage ([`src/run_report.py`](../src/run_report.py)) publishes the
result tables (WAPE by level, inventory policy comparison, cost/service curve,
drift) to the versioned S3 artifacts bucket. Athena external tables
([`infra/athena/`](../infra/athena/)) sit over that S3 layer so the results are
queryable with SQL, and the Streamlit dashboard
([`src/dashboard.py`](../src/dashboard.py)) reads either the Athena tables (cloud)
or the local files (offline). The point model itself trains on **SageMaker** as a
bring-your-own-container job that reuses the project image; the launcher overrides
the container entry point to `python -m src.sagemaker_train` and writes the model
to the artifacts bucket.

### Containerization

One image runs every stage; the stage is chosen by the command
(`python -m src.<stage>`), which is how a batch scheduler launches work. A
code-only change does not reinstall the scientific stack (dependencies are a
separate, earlier layer), and data and outputs are mounted or read from S3 at run
time rather than baked in. The image targets Python 3.12, the floor the pinned
dependencies require, and runs as root because SageMaker pre-creates
`/opt/ml/model` and `/opt/ml/output` as root and a non-root training container
cannot write the model artifact there.

### Orchestration: Airflow, and the honest trade-off

Airflow is the orchestrator named most often in 2026 job descriptions, which is
why the production entry point is a DAG deployable to **MWAA** (Managed Workflows
for Apache Airflow). Each task runs the project image as its own container
(`DockerOperator` locally; `EcsRunTaskOperator`, `AwsBatchOperator`, or
`SageMakerProcessingOperator` on AWS), so the command stays identical and only
where the container runs changes.

The trade-off worth stating: MWAA runs a scheduler and webserver around the
clock, which is real cost for a job that fires weekly. If minimizing spend
mattered more than matching the common enterprise stack, a serverless path
(**Step Functions** sequencing **AWS Batch** / **SageMaker Processing** jobs,
triggered by **EventBridge**) does the same work and scales to zero between runs.
The portable runner in `src/pipeline.py` is exactly the seam that lets you swap
one for the other without touching stage code.

### Experiment tracking and model registry: MLflow

[`src/tracking.py`](../src/tracking.py) wraps MLflow for two jobs: logging every
run's parameters and metrics, and registering trained models so a deployment
knows which version is live. It is safe to depend on:

- **Lazy import.** MLflow is imported only when a tracking call runs, so training
  and scoring never hard-depend on it. Tracking off behaves exactly as before.
- **Local by default, cloud by env var.** With nothing configured, runs log to a
  local SQLite backend (MLflow 3 retired the old `./mlruns` file store, so SQLite
  is the modern local default). Set `MLFLOW_TRACKING_URI` to a hosted server
  (self-managed on RDS, Databricks, or SageMaker-managed MLflow) and the same
  code logs there. That is the only change to go local to cloud.

Promotion uses MLflow 3 **aliases** (`@production`), which replaced the old
Staging/Production stages: a deployment serves whatever `@production` resolves to,
and promoting a model just moves that alias.

### Input validation and the empty-fold gate

The first stage runs the data contracts in [`src/validate.py`](../src/validate.py):
schema, contiguous day coverage, the expected store set, no nulls, positive
prices, and a non-empty training slice before any model sees it. A bad input
stops the run here with a message that names the problem, instead of failing deep
inside pandas or LightGBM. The empty-slice check exists because it was a real
failure: LightGBM reported it only as "Input data must be 2 dimensional and non
empty".

### Drift monitoring

The last stage ([`src/run_drift.py`](../src/run_drift.py)) compares recent
realised demand against an earlier window with the **Population Stability Index**,
the standard drift metric that Evidently and SageMaker Model Monitor compute. PSI
is implemented directly (numpy only) to keep the image lean; the same number
renders as an Evidently report or feeds SageMaker Model Monitor unchanged. By
default the stage only reports; `--fail-on-drift` makes significant drift a
non-zero exit an orchestrator can alert on.

### Infrastructure as code

[`infra/terraform/`](../infra/terraform/) provisions the AWS core: versioned,
encrypted S3 buckets for data and artifacts; an ECR repository with scan-on-push
and immutable tags; a least-privilege IAM execution role for the stage
containers; a CloudWatch log group; and an SNS failure-alert topic. Managed
Airflow (MWAA) is an optional, variable-gated module so the core stack applies on
its own. The configuration passes `terraform validate` and `terraform fmt`.

## The architecture

```mermaid
flowchart LR
    subgraph Trigger
      EB[EventBridge / Airflow schedule]
    end
    subgraph Orchestration [MWAA - Airflow DAG]
      V[validate] --> F[features] --> P[train_point] --> Q[train_quantile] --> I[inventory] --> D[drift]
    end
    S3in[(S3: raw data)] --> V
    ECR[(ECR: stage image)] -.pulls.-> Orchestration
    P --> ML[(MLflow: tracking + registry)]
    Q --> ML
    I --> S3out[(S3: predictions + decisions)]
    D --> CW[CloudWatch / SNS alerts]
    EB --> Orchestration
```

## Deploying it (AWS)

1. **Build and push the image** to ECR (the `terraform output ecr_repository_url`).
   Tag with the git sha; tags are immutable.
2. **Apply the core infra**: `terraform apply` in `infra/terraform/` creates the
   buckets, registry, role, logs, and alert topic.
3. **Stand up Airflow**: set `create_mwaa = true` with your VPC subnets and
   security group, or run the serverless Step Functions / Batch path instead.
4. **Point MLflow** at a hosted tracking server via `MLFLOW_TRACKING_URI`.
5. **Schedule**: the DAG runs Monday 06:00; EventBridge is the serverless
   equivalent.

Nothing above requires editing code. Data and output locations, the training
window, and the newsvendor cost structure are all environment variables read in
[`src/config.py`](../src/config.py), so the same image runs against a local
`data/` folder or an S3-mounted path and an operator retunes costs without a
redeploy:

| variable | controls |
|---|---|
| `WALMART_DATA_DIR` | where the raw M5 CSVs are read from |
| `WALMART_OUTPUT_DIR` | where models / predictions / submissions are written |
| `WALMART_TRAIN_START_DAY` | first training day (history vs. RAM) |
| `WALMART_UNDERAGE_FRAC` / `WALMART_OVERAGE_FRAC` | newsvendor cost structure |
| `MLFLOW_TRACKING_URI` | local SQLite (default) vs. a hosted tracking server |

Locally, the whole thing runs with no cloud: `docker build` the image, then either
`python -m src.pipeline --run` or the local Airflow in
[`airflow/docker-compose.yaml`](../airflow/docker-compose.yaml).

## What is still open

Honest about the seams a real deployment would still close:

- **Feature store.** Features are built by [`src/dataset.py`](../src/dataset.py)
  and cached; a shared Feast or SageMaker Feature Store would guarantee
  train/serve parity across consumers.
- **Live infra.** The Terraform is validated but not applied here; standing it up
  and running one scheduled execution is the next step.

## Correctness

The tests that gate this layer, all runnable in CI without the M5 data or a cloud
account:

- `tests/test_validate.py` (14) pins the data contracts and the empty-fold guard.
- `tests/test_pipeline.py` (8) pins the runner: order, fail-fast, skip-after-
  failure, manifest, and stage selection.
- `tests/test_tracking.py` (3) pins MLflow logging and the registry alias against
  a local SQLite backend.
- `tests/test_drift.py` (7) pins PSI: identical distributions score ~0, a clear
  shift is significant, non-negative, and zero-inflated demand does not blow up.
- `tests/test_dag.py` imports the Airflow DAG and asserts it parses, has no cycle,
  and wires the stages in order (skips when Airflow is not installed).
- `tests/test_config.py` (2) pins the environment overrides and, importantly, that
  defaults are restored so the reload does not leak into the rest of the suite.
