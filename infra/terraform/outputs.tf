output "data_bucket" {
  description = "S3 bucket holding the raw M5 input data."
  value       = aws_s3_bucket.data.bucket
}

output "artifacts_bucket" {
  description = "Versioned S3 bucket for models and predictions."
  value       = aws_s3_bucket.artifacts.bucket
}

output "ecr_repository_url" {
  description = "ECR repository URL to tag and push the stage image to."
  value       = aws_ecr_repository.pipeline.repository_url
}

output "task_role_arn" {
  description = "IAM role the stage containers assume."
  value       = aws_iam_role.pipeline_task.arn
}

output "sagemaker_role_arn" {
  description = "IAM role a SageMaker training job assumes."
  value       = aws_iam_role.sagemaker.arn
}

output "log_group" {
  description = "CloudWatch log group for pipeline stage logs."
  value       = aws_cloudwatch_log_group.pipeline.name
}

output "alerts_topic_arn" {
  description = "SNS topic for pipeline-failure alerts."
  value       = aws_sns_topic.alerts.arn
}

output "mwaa_webserver_url" {
  description = "MWAA Airflow UI URL (only when create_mwaa = true)."
  value       = var.create_mwaa ? aws_mwaa_environment.this[0].webserver_url : null
}
