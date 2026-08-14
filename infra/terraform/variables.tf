variable "region" {
  description = "AWS region to deploy into."
  type        = string
  default     = "us-east-1"
}

variable "project" {
  description = "Project name, used as a prefix for resource names."
  type        = string
  default     = "walmart-forecasting"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)."
  type        = string
  default     = "dev"
}

variable "log_retention_days" {
  description = "CloudWatch log retention for pipeline stage logs."
  type        = number
  default     = 30
}

variable "alert_email" {
  description = "Email subscribed to the pipeline-failure SNS topic. Empty disables the subscription."
  type        = string
  default     = ""
}

# --- Optional managed Airflow (MWAA) ---------------------------------------- #
# MWAA needs an existing VPC (two private subnets and a security group). It is
# off by default so the core storage/registry/IAM stack can be applied on its
# own; set create_mwaa = true and supply the networking to stand up Airflow.
variable "create_mwaa" {
  description = "Whether to create a managed Airflow (MWAA) environment."
  type        = bool
  default     = false
}

variable "mwaa_private_subnet_ids" {
  description = "Two private subnet IDs for the MWAA environment."
  type        = list(string)
  default     = []
}

variable "mwaa_security_group_ids" {
  description = "Security group IDs for the MWAA environment."
  type        = list(string)
  default     = []
}

variable "mwaa_max_workers" {
  description = "Maximum MWAA worker count (autoscaling ceiling)."
  type        = number
  default     = 2
}
