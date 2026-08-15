"""Submit the point-model training as a SageMaker training job.

This launches a bring-your-own-container training job using the project image in
ECR. Rather than change the image's default entry point (which serves the local
``python -m src.<stage>`` pattern), the job overrides the container entry point to
``python -m src.sagemaker_train`` via the AlgorithmSpecification, so the same
image runs locally and on SageMaker.

The job reads the M5 CSVs from the data bucket (the ``training`` channel) and
writes the model tarball to the artifacts bucket. Defaults target the
Terraform-provisioned resources on the parlay account; override with flags.

Run::

    python -m src.sagemaker_launch --wait \
        --train-start-day 700 --n-estimators 400

Values come from `terraform output` in infra/terraform (ecr_repository_url,
sagemaker_role_arn, data_bucket, artifacts_bucket).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import boto3

DEFAULTS = {
    "region": "us-east-1",
    "image": "254587345967.dkr.ecr.us-east-1.amazonaws.com/walmart-forecasting:latest",
    "role": "arn:aws:iam::254587345967:role/walmart-forecasting-dev-sagemaker",
    "data_bucket": "walmart-forecasting-dev-data-254587345967",
    "artifacts_bucket": "walmart-forecasting-dev-artifacts-254587345967",
}


def build_request(args) -> dict:
    job_name = f"walmart-point-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    return {
        "TrainingJobName": job_name,
        "AlgorithmSpecification": {
            "TrainingImage": args.image,
            "TrainingInputMode": "File",
            # Reuse the project image; run the SageMaker entry point instead of
            # the image's default CMD.
            "ContainerEntrypoint": ["python", "-m", "src.sagemaker_train"],
        },
        "RoleArn": args.role,
        "HyperParameters": {
            "mode": args.mode,
            "train_start_day": str(args.train_start_day),
            "n_estimators": str(args.n_estimators),
        },
        "InputDataConfig": [{
            "ChannelName": "training",
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": f"s3://{args.data_bucket}/m5/",
                    "S3DataDistributionType": "FullyReplicated",
                }
            },
        }],
        "OutputDataConfig": {
            "S3OutputPath": f"s3://{args.artifacts_bucket}/sagemaker/point-model/"
        },
        "ResourceConfig": {
            "InstanceType": args.instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": 50,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": args.max_runtime},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit a SageMaker training job.")
    ap.add_argument("--region", default=DEFAULTS["region"])
    ap.add_argument("--image", default=DEFAULTS["image"])
    ap.add_argument("--role", default=DEFAULTS["role"])
    ap.add_argument("--data-bucket", default=DEFAULTS["data_bucket"])
    ap.add_argument("--artifacts-bucket", default=DEFAULTS["artifacts_bucket"])
    ap.add_argument("--mode", default="validation", choices=["validation", "evaluation"])
    ap.add_argument("--train-start-day", type=int, default=700)
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--instance-type", default="ml.m5.4xlarge",
                    help="ml.m5.4xlarge = 64 GB RAM, enough for the full-history train.")
    ap.add_argument("--max-runtime", type=int, default=7200)
    ap.add_argument("--wait", action="store_true",
                    help="Poll until the job finishes and print the final status.")
    args = ap.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    req = build_request(args)
    job = req["TrainingJobName"]
    sm.create_training_job(**req)

    console = (f"https://{args.region}.console.aws.amazon.com/sagemaker/home"
               f"?region={args.region}#/jobs/{job}")
    print(f"Submitted training job: {job}")
    print(f"  instance: {args.instance_type}  "
          f"train_start_day={args.train_start_day}  n_estimators={args.n_estimators}")
    print(f"  console: {console}")

    if not args.wait:
        return

    print("Waiting for completion (polling every 30s)...")
    while True:
        desc = sm.describe_training_job(TrainingJobName=job)
        status = desc["TrainingJobStatus"]
        secondary = desc.get("SecondaryStatus", "")
        print(f"  {status} / {secondary}")
        if status in ("Completed", "Failed", "Stopped"):
            if status == "Failed":
                print("  failure reason:", desc.get("FailureReason", "unknown"))
            else:
                print("  model artifact:",
                      desc.get("ModelArtifacts", {}).get("S3ModelArtifacts", ""))
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
