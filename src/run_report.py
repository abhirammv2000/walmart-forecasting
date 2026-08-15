"""Publish the pipeline's result tables to the versioned S3 artifacts bucket.

This is the reporting stage: it takes the local result artifacts (forecast
accuracy, the inventory policy comparison and cost/service curve, the drift
report) and writes them to S3 under a dated prefix plus a stable ``latest/``
prefix. That S3 location is the data layer a BI tool reads: Athena external
tables sit over it, and QuickSight datasets read the Athena tables.

Local and cloud share one code path via :mod:`src.storage`; the destination is
``WALMART_ARTIFACTS_URI`` (an ``s3://`` URI in the cloud, a local dir otherwise)
or ``--dest``.

Run::

    python -m src.run_report --dest s3://walmart-forecasting-dev-artifacts-<acct>/reports
"""
from __future__ import annotations

import argparse
import json
from datetime import date

from . import config, storage

# Result artifacts the pipeline produces, and the report subfolder each lands in
# (one folder per table so an Athena external table can point at it cleanly).
REPORT_FILES = {
    "wape_by_level.csv": "wape",
    "inventory_policy_comparison.csv": "inventory_policy",
    "inventory_service_curve.csv": "service_curve",
    "drift_report.json": "drift",
}


def publish(dest_root: str) -> list[str]:
    """Copy each present result artifact to dest/<date>/<table>/ and dest/latest/."""
    stamp = date.today().isoformat()
    written = []
    for fname, table in REPORT_FILES.items():
        local = config.OUTPUT_DIR / fname
        if not local.exists():
            print(f"  skip {fname} (not found; run its stage first)")
            continue
        for prefix in (stamp, "latest"):
            uri = storage.join(dest_root, prefix, table, fname)
            storage.upload_file(str(local), uri)
            written.append(uri)
            print(f"  published {fname} -> {uri}")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Publish result tables to S3 for BI.")
    ap.add_argument("--dest", default=None,
                    help="Destination root (s3:// or local). Defaults to "
                         "WALMART_ARTIFACTS_URI, then a local reports/ dir.")
    args = ap.parse_args()

    dest = args.dest or (storage.artifacts_root() if
                         storage.artifacts_root().startswith("s3://")
                         else str(config.OUTPUT_DIR / "reports"))
    print(f"Publishing result tables to {dest}")
    written = publish(dest)

    manifest = {"published_at": date.today().isoformat(), "objects": written}
    manifest_uri = storage.join(dest, "latest", "report_manifest.json")
    if not dest.startswith("s3://"):
        (config.OUTPUT_DIR / "reports").mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(manifest, tmp, indent=2)
        tmp_path = tmp.name
    storage.upload_file(tmp_path, manifest_uri)
    print(f"  manifest -> {manifest_uri}")
    print(f"Published {len(written)} object(s).")


if __name__ == "__main__":
    main()
