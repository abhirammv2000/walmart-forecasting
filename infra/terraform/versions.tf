# Pin Terraform and the AWS provider so an apply is reproducible. The S3 backend
# for remote state is declared but commented: uncomment and supply a state bucket
# when you move off local state (which the .gitignore keeps out of the repo).
terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }

  # backend "s3" {
  #   bucket = "my-terraform-state"
  #   key    = "walmart-forecasting/terraform.tfstate"
  #   region = "us-east-1"
  # }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project     = var.project
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}
