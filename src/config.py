"""Central configuration for the M5 forecasting project.

Paths default to the repository layout, and the settings a scheduled run varies
(data and output locations, the training window, the newsvendor cost structure)
are overridable by environment variable so a deployment does not edit code. This
is what lets the same image run against a local `data/` folder or an S3-mounted
path, and lets an operator retune costs without a redeploy. Defaults reproduce
the numbers documented in the repo, so behaviour is unchanged unless an env var
is set.

Environment overrides:
    WALMART_DATA_DIR         directory holding the raw M5 CSVs
    WALMART_OUTPUT_DIR       directory for models / predictions / submissions
    WALMART_TRAIN_START_DAY  first day used for training (lower = more data/RAM)
    WALMART_UNDERAGE_FRAC    newsvendor shortage cost as a fraction of price
    WALMART_OVERAGE_FRAC     newsvendor overage cost as a fraction of price
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    val = os.environ.get(name)
    return Path(val).expanduser() if val else default


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val else default


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return float(val) if val else default


# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = _env_path("WALMART_DATA_DIR", ROOT / "data")
OUTPUT_DIR = _env_path("WALMART_OUTPUT_DIR", ROOT / "outputs")
MODEL_DIR = OUTPUT_DIR / "models"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

for _d in (MODEL_DIR, SUBMISSION_DIR, PREDICTION_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Run parameters (env-overridable) --------------------------------------
# First training day. Lower keeps more history (better score, more RAM). The
# documented baseline uses 1300.
TRAIN_START_DAY = _env_int("WALMART_TRAIN_START_DAY", 1300)

# Newsvendor cost structure, as fractions of unit sell price (so price cancels in
# the critical ratio). Shortage costs ~10x overage in the documented default.
UNDERAGE_FRAC = _env_float("WALMART_UNDERAGE_FRAC", 0.30)
OVERAGE_FRAC = _env_float("WALMART_OVERAGE_FRAC", 0.03)

# Raw competition files
SALES_VALIDATION_CSV = DATA_DIR / "sales_train_validation.csv"   # d_1 .. d_1913
SALES_EVALUATION_CSV = DATA_DIR / "sales_train_evaluation.csv"   # d_1 .. d_1941
CALENDAR_CSV = DATA_DIR / "calendar.csv"
PRICES_CSV = DATA_DIR / "sell_prices.csv"
SAMPLE_SUBMISSION_CSV = DATA_DIR / "sample_submission.csv"

# --- Competition constants -------------------------------------------------
# Identifier columns present in the wide sales files.
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

# Forecast horizon: 28 days (F1 .. F28).
HORIZON = 28

# Day boundaries (a "day" is the integer N in the column name "d_N").
#  - The public-LB "validation" window is d_1914 .. d_1941 (ground truth lives
#    in sales_train_evaluation.csv, so we can score it locally).
#  - The private-LB "evaluation" window is d_1942 .. d_1969 (never released;
#    we can only submit predictions for it, not score them locally).
LAST_TRAIN_DAY_VALIDATION = 1913   # last day used to predict the validation window
LAST_TRAIN_DAY_EVALUATION = 1941   # last day used to predict the evaluation window

VALIDATION_DAYS = list(range(1914, 1914 + HORIZON))   # 1914 .. 1941
EVALUATION_DAYS = list(range(1942, 1942 + HORIZON))   # 1942 .. 1969

# The 10 stores let us run feature engineering one store at a time, which keeps
# peak memory bounded (one store = ~3,049 series instead of all 30,490).
STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]

SEED = 42
