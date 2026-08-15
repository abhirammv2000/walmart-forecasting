"""Portable batch-pipeline runner.

One entrypoint that sequences the forecasting stages in order, logs a structured
per-stage status line, stops cleanly on the first failure, and writes a run
manifest. It is deliberately orchestrator-agnostic: each stage runs as its own
subprocess (``python -m src.<stage>``), which is exactly how a cloud scheduler
would invoke it (Cloud Run Jobs, GCP Batch, an Airflow BashOperator, ...). Two
properties fall out of subprocess-per-stage that an in-process runner could not
offer:

* **Memory isolation.** The training stage needs tens of GB; running each stage
  in its own process releases that at stage exit instead of accumulating it.
* **Faithful to production.** In the cloud each stage is a separate container
  invocation, so this local runner models the real execution graph rather than a
  convenient shortcut.

The heavy stages (feature cache, training) are minutes-to-tens-of-minutes and
need the M5 data plus a large machine, so the default here is ``--dry-run`` which
prints the plan without executing. Point it at real stages with ``--run``.

Run::

    python -m src.pipeline --mode validation                 # print the plan
    python -m src.pipeline --mode validation --run           # execute
    python -m src.pipeline --run --stages validate,inventory # a subset
    python -m src.pipeline --run --from baseline             # resume onward
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config

log = logging.getLogger("pipeline")


# --------------------------------------------------------------------------- #
# Stage model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Stage:
    """One pipeline step, executed as ``python -m <module> <args...>``.

    ``argv`` is the module-relative command line (everything after ``-m``). Kept
    as an explicit list, never a shell string, so there is no shell-quoting or
    injection surface.
    """
    name: str
    argv: list[str]
    description: str = ""


def default_stages(mode: str, train_start_day: int, quantiles_glob: str,
                   n_estimators: int | None = None) -> list[Stage]:
    """The canonical forecast-to-decision pipeline, in execution order.

    Parametrised by the run's ``mode`` (validation vs evaluation) and the levers
    a scheduled run actually varies, so a deployment overrides these without
    editing stage code. ``n_estimators`` (when given) caps the point model's
    boosting rounds, which a smoke or backfill run uses to trade accuracy for
    speed; left unset, the baseline stage uses its own default.
    """
    baseline_argv = ["src.baseline", "--mode", mode,
                     "--train-start-day", str(train_start_day)]
    if n_estimators is not None:
        baseline_argv += ["--n-estimators", str(n_estimators)]
    return [
        Stage("validate", ["src.run_validate", "--mode", mode],
              "Run the input data contracts (fail fast on bad input)."),
        Stage("baseline", baseline_argv,
              "Train the global LightGBM point forecast and write predictions."),
        Stage("inventory", ["src.run_inventory", "--quantiles", quantiles_glob],
              "Turn the quantile forecast into newsvendor stocking decisions."),
        Stage("drift", ["src.run_drift", "--mode", mode],
              "Monitor demand drift (PSI) after the run."),
        Stage("report", ["src.run_report"],
              "Publish result tables to S3 (the BI/QuickSight data layer)."),
    ]


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
@dataclass
class StageResult:
    name: str
    status: str                       # "ok" | "failed" | "skipped"
    returncode: int | None = None
    seconds: float = 0.0


@dataclass
class RunManifest:
    run_id: str
    started_at: str
    mode: str
    dry_run: bool
    stages: list[StageResult] = field(default_factory=list)
    status: str = "running"           # "running" | "succeeded" | "failed"
    finished_at: str | None = None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "mode": self.mode,
            "dry_run": self.dry_run,
            "status": self.status,
            "stages": [vars(s) for s in self.stages],
        }


def _new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def select_stages(stages: list[Stage], only: list[str] | None,
                  start_from: str | None) -> list[Stage]:
    """Apply ``--stages`` (whitelist) and ``--from`` (resume point) selection."""
    names = [s.name for s in stages]
    if only is not None:
        unknown = [n for n in only if n not in names]
        if unknown:
            raise ValueError(f"unknown stage(s): {unknown}; known: {names}")
        return [s for s in stages if s.name in only]
    if start_from is not None:
        if start_from not in names:
            raise ValueError(f"unknown --from stage '{start_from}'; known: {names}")
        i = names.index(start_from)
        return stages[i:]
    return stages


def _run_subprocess(stage: Stage) -> int:
    """Execute one stage as ``python -m <module> ...``; stream its output."""
    cmd = [sys.executable, "-m", *stage.argv]
    proc = subprocess.run(cmd, cwd=config.ROOT)
    return proc.returncode


def run_pipeline(stages: list[Stage], mode: str, dry_run: bool,
                 runner=_run_subprocess, runs_dir: Path | None = None) -> RunManifest:
    """Execute stages in order, stopping on the first failure.

    ``runner`` is injectable so tests can drive the machinery (ordering, fail
    fast, manifest) without spawning real subprocesses. Returns the manifest,
    which is also written to ``<runs_dir>/<run_id>/manifest.json``.
    """
    runs_dir = runs_dir or (config.OUTPUT_DIR / "runs")
    run_id = _new_run_id()
    manifest = RunManifest(run_id=run_id,
                           started_at=datetime.now(timezone.utc).isoformat(),
                           mode=mode, dry_run=dry_run)

    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"

    log.info("run %s | mode=%s | dry_run=%s | %d stage(s): %s",
             run_id, mode, dry_run, len(stages), ", ".join(s.name for s in stages))

    failed = False
    for stage in stages:
        if failed:
            manifest.stages.append(StageResult(stage.name, "skipped"))
            log.info("SKIP  %-10s (a prior stage failed)", stage.name)
            continue

        cmd_str = "python -m " + " ".join(stage.argv)
        if dry_run:
            log.info("PLAN  %-10s %s", stage.name, cmd_str)
            manifest.stages.append(StageResult(stage.name, "skipped"))
            continue

        log.info("START %-10s %s", stage.name, cmd_str)
        t0 = time.time()
        rc = runner(stage)
        dt = time.time() - t0
        if rc == 0:
            log.info("OK    %-10s (%.0fs)", stage.name, dt)
            manifest.stages.append(StageResult(stage.name, "ok", rc, round(dt, 1)))
        else:
            log.error("FAIL  %-10s exit=%s (%.0fs)", stage.name, rc, dt)
            manifest.stages.append(StageResult(stage.name, "failed", rc, round(dt, 1)))
            failed = True

    manifest.status = ("failed" if failed
                       else "succeeded" if not dry_run else "planned")
    manifest.finished_at = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    log.info("run %s %s | manifest: %s", run_id, manifest.status, manifest_path)
    return manifest


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Run the forecasting batch pipeline.")
    ap.add_argument("--mode", choices=["validation", "evaluation"],
                    default="validation")
    ap.add_argument("--train-start-day", type=int, default=config.TRAIN_START_DAY)
    ap.add_argument("--n-estimators", type=int, default=None,
                    help="Cap the point model's boosting rounds (speed vs accuracy). "
                         "Omit to use the baseline's own default.")
    ap.add_argument("--quantiles", default="outputs/predictions/quantiles_*.parquet",
                    help="Glob the inventory stage reads for quantile forecasts.")
    ap.add_argument("--run", action="store_true",
                    help="Execute the stages. Without it, only the plan prints.")
    ap.add_argument("--stages", default=None,
                    help="Comma-separated subset to run (in canonical order).")
    ap.add_argument("--from", dest="start_from", default=None,
                    help="Resume from this stage onward.")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s",
        datefmt="%H:%M:%S")

    stages = default_stages(args.mode, args.train_start_day, args.quantiles,
                            n_estimators=args.n_estimators)
    only = ([s.strip() for s in args.stages.split(",") if s.strip()]
            if args.stages else None)
    try:
        stages = select_stages(stages, only, args.start_from)
    except ValueError as e:
        ap.error(str(e))

    manifest = run_pipeline(stages, mode=args.mode, dry_run=not args.run)
    if manifest.status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
