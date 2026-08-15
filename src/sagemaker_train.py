"""SageMaker training entry point (the /opt/ml contract).

A SageMaker training job runs a container that reads its inputs from a fixed
directory layout and writes the model to another. This module is that entry
point for a bring-your-own-container job: it reads hyperparameters and the M5
data channel SageMaker mounts, trains the global LightGBM point model with the
same code the local pipeline uses (:mod:`src.baseline`), and writes the model
artifact to ``/opt/ml/model`` for SageMaker to tar up to S3.

The launcher (:mod:`src.sagemaker_launch`) sets the container entry point to
``python -m src.sagemaker_train``, so the project image is reused unchanged.

SageMaker directory contract:
    /opt/ml/input/config/hyperparameters.json  hyperparameters (string values)
    /opt/ml/input/data/training/               the M5 CSVs (mounted from S3)
    /opt/ml/model/                              write the trained model here
    /opt/ml/output/failure                      write the error message here on failure
"""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

PREFIX = Path("/opt/ml")
HYPERPARAMS_FILE = PREFIX / "input" / "config" / "hyperparameters.json"
TRAIN_CHANNEL = PREFIX / "input" / "data" / "training"
MODEL_DIR = PREFIX / "model"
FAILURE_FILE = PREFIX / "output" / "failure"

# Point the project's data directory at the SageMaker training channel before
# importing config, which resolves WALMART_DATA_DIR at import time.
if TRAIN_CHANNEL.exists():
    os.environ["WALMART_DATA_DIR"] = str(TRAIN_CHANNEL)

from . import baseline, config, features, tracking  # noqa: E402


def _read_hyperparameters() -> dict:
    """SageMaker writes hyperparameters as a flat {str: str} JSON object."""
    if HYPERPARAMS_FILE.exists():
        return json.loads(HYPERPARAMS_FILE.read_text())
    return {}


def train() -> None:
    hp = _read_hyperparameters()
    mode = hp.get("mode", "validation")
    train_start_day = int(hp.get("train_start_day", config.TRAIN_START_DAY))
    n_estimators = int(hp.get("n_estimators", 1500))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"== SageMaker training | mode={mode} | train_start_day={train_start_day} "
          f"| n_estimators={n_estimators} ==")
    print(f"   data dir: {config.DATA_DIR}")

    train_df, horizon_df, last_train_day, calendar, prices = baseline.build_dataset(
        mode, train_start_day)
    feat_cols = features.feature_columns(train_df)
    cat_cols = [c for c in features.CATEGORICAL_FEATURES if c in feat_cols]
    print(f"   {len(feat_cols)} features, {len(train_df):,} training rows")

    with tracking.start_run(f"sagemaker-{mode}",
                            params={"train_start_day": train_start_day,
                                    "n_estimators": n_estimators, "mode": mode,
                                    "platform": "sagemaker"}):
        model = baseline.train_model(train_df, feat_cols, cat_cols,
                                     last_train_day, n_estimators)
        model_path = MODEL_DIR / "model.txt"
        model.save_model(str(model_path), num_iteration=model.best_iteration)
        print(f"   best_iteration={model.best_iteration}, saved -> {model_path}")

        pred_wide = baseline.predict_horizon(model, horizon_df, feat_cols, last_train_day)
        pred_wide.to_csv(MODEL_DIR / "predictions.csv", index=False)

        if mode == "validation":
            wrmsse, levels = baseline.score_validation(
                pred_wide, last_train_day, calendar, prices)
            print(f"   >>> WRMSSE = {wrmsse:.4f}")
            tracking.log_metrics({"wrmsse": wrmsse})
            (MODEL_DIR / "metrics.json").write_text(
                json.dumps({"wrmsse": round(float(wrmsse), 4)}, indent=2))


def main() -> None:
    try:
        train()
    except Exception as exc:  # noqa: BLE001 - SageMaker needs the message on disk
        FAILURE_FILE.parent.mkdir(parents=True, exist_ok=True)
        FAILURE_FILE.write_text(f"{exc}\n\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
