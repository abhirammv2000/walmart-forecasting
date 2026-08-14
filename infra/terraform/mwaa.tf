# Managed Airflow (MWAA). Optional: gated on var.create_mwaa because it requires
# an existing VPC (two private subnets and a security group) and takes ~20-30 min
# to create. The DAGs bucket holds airflow/dags/, and the environment runs the
# walmart_forecasting_batch DAG on its Monday schedule.
#
# The core stack (S3, ECR, IAM, logs, alerts) applies without any of this; enable
# MWAA once the networking is in place.

resource "aws_s3_bucket" "mwaa_dags" {
  count  = var.create_mwaa ? 1 : 0
  bucket = "${local.name_prefix}-mwaa-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_versioning" "mwaa_dags" {
  count  = var.create_mwaa ? 1 : 0
  bucket = aws_s3_bucket.mwaa_dags[0].id
  versioning_configuration {
    status = "Enabled"
  }
}

data "aws_iam_policy_document" "mwaa_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type = "Service"
      identifiers = [
        "airflow.amazonaws.com",
        "airflow-env.amazonaws.com",
      ]
    }
  }
}

resource "aws_iam_role" "mwaa" {
  count              = var.create_mwaa ? 1 : 0
  name               = "${local.name_prefix}-mwaa"
  assume_role_policy = data.aws_iam_policy_document.mwaa_assume.json
}

# The MWAA environment role also needs to launch the stage tasks and read the
# DAGs bucket; attach the task role's permissions plus the DAG bucket read here in
# a real deployment. Kept minimal in this skeleton.
resource "aws_iam_role_policy" "mwaa" {
  count = var.create_mwaa ? 1 : 0
  name  = "${local.name_prefix}-mwaa-permissions"
  role  = aws_iam_role.mwaa[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadDags"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.mwaa_dags[0].arn, "${aws_s3_bucket.mwaa_dags[0].arn}/*"]
      },
      {
        Sid      = "PassTaskRole"
        Effect   = "Allow"
        Action   = ["iam:PassRole"]
        Resource = [aws_iam_role.pipeline_task.arn]
      },
      {
        Sid      = "Logs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:CreateLogGroup", "logs:PutLogEvents", "logs:GetLogEvents"]
        Resource = ["arn:aws:logs:${var.region}:${data.aws_caller_identity.current.account_id}:log-group:airflow-${local.name_prefix}-*"]
      },
    ]
  })
}

resource "aws_mwaa_environment" "this" {
  count              = var.create_mwaa ? 1 : 0
  name               = local.name_prefix
  airflow_version    = "2.10.3"
  environment_class  = "mw1.small"
  max_workers        = var.mwaa_max_workers
  execution_role_arn = aws_iam_role.mwaa[0].arn
  source_bucket_arn  = aws_s3_bucket.mwaa_dags[0].arn
  dag_s3_path        = "dags"

  network_configuration {
    security_group_ids = var.mwaa_security_group_ids
    subnet_ids         = var.mwaa_private_subnet_ids
  }

  logging_configuration {
    dag_processing_logs {
      enabled   = true
      log_level = "INFO"
    }
    scheduler_logs {
      enabled   = true
      log_level = "INFO"
    }
    task_logs {
      enabled   = true
      log_level = "INFO"
    }
  }
}
