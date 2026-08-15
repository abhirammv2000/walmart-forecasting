"""Create the Athena database and external tables over the S3 result layer.

Reads tables.sql, substitutes the artifacts bucket, and runs each statement via
the Athena API (boto3 handles the multi-line SQL cleanly, unlike a shell split).
These tables are the queryable BI layer QuickSight reads.

Run::

    AWS_PROFILE=parlay python infra/athena/create.py \
        --bucket walmart-forecasting-dev-artifacts-<acct> --region us-east-1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import boto3

SQL_FILE = Path(__file__).with_name("tables.sql")


def _statements(bucket: str) -> list[str]:
    sql = SQL_FILE.read_text().replace("<BUCKET>", bucket)
    # Drop comment lines, then split into statements on ';'.
    body = "\n".join(ln for ln in sql.splitlines() if not ln.strip().startswith("--"))
    return [s.strip() for s in body.split(";") if s.strip()]


def _run(athena, stmt: str, results: str, region: str) -> None:
    qid = athena.start_query_execution(
        QueryString=stmt,
        ResultConfiguration={"OutputLocation": results},
    )["QueryExecutionId"]
    while True:
        state = athena.get_query_execution(
            QueryExecutionId=qid)["QueryExecution"]["Status"]
        s = state["State"]
        if s == "SUCCEEDED":
            return
        if s in ("FAILED", "CANCELLED"):
            raise RuntimeError(state.get("StateChangeReason", "query failed"))
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Create Athena tables over S3 results.")
    ap.add_argument("--bucket", required=True, help="Artifacts bucket name.")
    ap.add_argument("--region", default="us-east-1")
    args = ap.parse_args()

    athena = boto3.client("athena", region_name=args.region)
    results = f"s3://{args.bucket}/athena-results/"
    for stmt in _statements(args.bucket):
        label = " ".join(stmt.split()[:6])
        print(f"running: {label} ...")
        _run(athena, stmt, results, args.region)
        print("  ok")
    print("Athena database and tables ready.")


if __name__ == "__main__":
    main()
