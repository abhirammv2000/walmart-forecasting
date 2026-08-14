"""Airflow DAG for the weekly demand-forecast batch pipeline.

This is the orchestration layer named most often in 2026 ML job descriptions.
The DAG does not contain business logic; it wires the same stages the portable
runner (``src/pipeline.py``) already defines into a scheduled, observable graph
with retries and per-task logging. Each task runs the project image as its own
container (``DockerOperator``), which mirrors how the stages execute in the
cloud: one container invocation per stage, memory released at stage exit.

Local vs. cloud
---------------
Locally this runs against the ``walmart-forecasting:local`` image via
``airflow/docker-compose.yaml``. On AWS the same graph deploys to **MWAA**
(Managed Workflows for Apache Airflow); you swap ``DockerOperator`` for the
managed-compute operator your platform standardises on, with the task command
unchanged:

* ``EcsRunTaskOperator`` / ``AwsBatchOperator`` for ECS-Fargate or AWS Batch, or
* ``SageMakerProcessingOperator`` for the heavy training stage,

pointing at the image in ECR. The dependency graph and the commands stay the
same; only the operator (where the container runs) changes.

The graph::

    validate -> features -> train_point -> train_quantile -> inventory -> drift
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator

# One image for every stage; the stage is selected by the command. In production
# this is the ECR URI, e.g. <acct>.dkr.ecr.<region>.amazonaws.com/walmart-forecasting:<sha>.
IMAGE = "walmart-forecasting:local"

# Data in, artifacts out. Locally these are bind mounts; on AWS the stages read
# and write S3 instead (the image and commands are identical).
MOUNTS = ["/opt/airflow/project/data:/app/data",
          "/opt/airflow/project/outputs:/app/outputs"]

DEFAULT_ARGS = {
    "owner": "forecasting",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "depends_on_past": False,
}


def _stage(dag: DAG, task_id: str, command: str) -> DockerOperator:
    """One pipeline stage as a container run of the project image."""
    return DockerOperator(
        task_id=task_id,
        image=IMAGE,
        command=command,
        mounts=MOUNTS,
        auto_remove="success",
        mount_tmp_dir=False,
        dag=dag,
    )


with DAG(
    dag_id="walmart_forecasting_batch",
    description="Weekly M5 demand forecast to newsvendor inventory decisions",
    default_args=DEFAULT_ARGS,
    schedule="0 6 * * 1",              # 06:00 every Monday
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["forecasting", "batch", "inventory"],
) as dag:
    # Fail fast on bad input before any expensive compute.
    validate = _stage(dag, "validate", "-m src.run_validate --mode validation")

    # Build the feature cache once (all lags >= 28, so it is fold-safe).
    features = _stage(dag, "features",
                      "-m src.cv --name nightly --train-start-day 300 "
                      "--day-floor 300 --n-estimators 1")

    # Point forecast (LightGBM Tweedie) and nine-quantile forecast (XGBoost).
    train_point = _stage(dag, "train_point",
                         "-m src.baseline --mode validation --train-start-day 1300")
    train_quantile = _stage(dag, "train_quantile",
                            "-m src.run_uncertainty --name nightly --fold final "
                            "--train-start-day 1750 --day-floor 300 "
                            "--backend xgboost --device cpu --save-preds")

    # Turn the distribution into stocking decisions.
    inventory = _stage(dag, "inventory",
                       "-m src.run_inventory "
                       "--quantiles outputs/predictions/quantiles_*.parquet")

    # Post-run monitoring: has the input or the forecast drifted?
    drift = _stage(dag, "drift", "-m src.run_drift --mode validation")

    validate >> features >> train_point >> train_quantile >> inventory >> drift
