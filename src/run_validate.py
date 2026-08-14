"""Input-validation gate: run the data contracts, exit non-zero on any breach.

This is the first stage of the batch pipeline. It loads the raw M5 frames and
runs the contracts in :mod:`src.validate`, so a scheduled run stops here with a
clear, actionable message when the inputs are malformed instead of failing deep
inside feature engineering or LightGBM.

Run::

    python -m src.run_validate --mode validation
"""
from __future__ import annotations

import argparse
import sys

from . import config, data, validate


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate the raw M5 inputs.")
    ap.add_argument("--mode", choices=["validation", "evaluation"],
                    default="validation",
                    help="validation: inputs end at d_1913 targets (eval file "
                         "d_1..d_1941); evaluation: predict d_1942..d_1969.")
    args = ap.parse_args()

    # The evaluation actuals file (d_1..d_1941) is the working frame for both
    # modes: in validation we score d_1914..d_1941; in evaluation we predict the
    # next 28 days and the calendar must reach them.
    last_day = config.LAST_TRAIN_DAY_EVALUATION           # d_1941 in the eval file
    horizon_end = (config.EVALUATION_DAYS[-1] if args.mode == "evaluation"
                   else config.VALIDATION_DAYS[-1])

    try:
        print("Validating inputs...")
        sales = data.load_sales_wide(evaluation=True)
        validate.validate_sales_wide(sales, expect_last_day=last_day)
        print(f"  sales:    {len(sales):,} series, through d_{last_day}  OK")

        calendar = data.load_calendar()
        validate.validate_calendar(calendar, min_last_day=horizon_end)
        print(f"  calendar: covers through the horizon end (d_{horizon_end})  OK")

        prices = data.load_prices()
        validate.validate_prices(prices)
        print(f"  prices:   {len(prices):,} rows, all positive  OK")
    except validate.DataContractError as e:
        print(f"\nINPUT VALIDATION FAILED: {e}", file=sys.stderr)
        raise SystemExit(2)

    print("All input contracts satisfied.")


if __name__ == "__main__":
    main()
