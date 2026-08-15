# One image, many stages. Each pipeline stage runs as its own container
# invocation (python -m src.<stage> ...), which is how a batch scheduler such as
# Airflow, AWS Batch, or SageMaker Processing launches work. Keeping a single
# image means one artifact to build, scan, and push to a registry (ECR), and the
# stage is chosen at run time by the command, not baked into the image.
#
# Build:  docker build -t walmart-forecasting:local .
# Run:    docker run --rm walmart-forecasting:local -m src.run_validate --mode validation
#         docker run --rm -v "$PWD/data:/app/data" -v "$PWD/outputs:/app/outputs" \
#                 walmart-forecasting:local -m src.pipeline --mode validation --run

# Python 3.12: the floor the pinned stack actually requires (scipy 1.18 needs
# >=3.12), and a version every target managed service supports (MWAA, Batch,
# SageMaker, Lambda).
FROM python:3.12-slim AS base

# libgomp1 is the OpenMP runtime that LightGBM and XGBoost link against; without
# it "import lightgbm" fails at load time inside a slim image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Reproducibility: unbuffered stdout so container logs stream in real time, no
# .pyc writes, and pip left quiet and cache-free to keep the image small.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install dependencies first, in their own layer, so a code-only change does not
# reinstall the (slow) scientific stack on every build.
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Then the source. Data and outputs are mounted at run time (or read from S3),
# never baked into the image.
COPY src/ ./src/

# Run as root. SageMaker pre-creates /opt/ml/model and /opt/ml/output as root and
# a non-root container user cannot write the model artifact there, which is the
# one hard requirement of a SageMaker training container.
RUN mkdir -p /app/outputs

# The entrypoint is the interpreter, so the command is just the module to run.
# This makes every stage a one-line container invocation.
ENTRYPOINT ["python"]
CMD ["-m", "src.run_validate", "--mode", "validation"]
