-- Athena external tables over the S3 result layer written by src/run_report.py.
-- These make the pipeline's results queryable with standard SQL and are the data
-- source QuickSight reads. Each table points at one reports/latest/<table>/
-- folder of CSVs (header row skipped).
--
-- Apply with infra/athena/create.sh (or paste into the Athena console). The
-- <BUCKET> and <ACCT> placeholders are substituted by the script from the
-- Terraform outputs.

CREATE DATABASE IF NOT EXISTS walmart_forecasting;

CREATE EXTERNAL TABLE IF NOT EXISTS walmart_forecasting.wape_by_level (
  level                 string,
  model_wape            double,
  seasonal_naive_wape   double,
  mean28_wape           double,
  pct_below_snaive      double,
  pct_below_mean28      double
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES ('separatorChar' = ',', 'quoteChar' = '"')
LOCATION 's3://<BUCKET>/reports/latest/wape/'
TBLPROPERTIES ('skip.header.line.count' = '1');

CREATE EXTERNAL TABLE IF NOT EXISTS walmart_forecasting.inventory_policy (
  policy          string,
  fill_rate       double,
  stockout_rate   double,
  holding_cost    double,
  shortage_cost   double,
  total_cost      double,
  units_ordered   double,
  units_lost      double,
  units_demanded  double
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES ('separatorChar' = ',', 'quoteChar' = '"')
LOCATION 's3://<BUCKET>/reports/latest/inventory_policy/'
TBLPROPERTIES ('skip.header.line.count' = '1');

CREATE EXTERNAL TABLE IF NOT EXISTS walmart_forecasting.service_curve (
  service_level   double,
  fill_rate       double,
  holding_cost    double,
  shortage_cost   double,
  total_cost      double
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES ('separatorChar' = ',', 'quoteChar' = '"')
LOCATION 's3://<BUCKET>/reports/latest/service_curve/'
TBLPROPERTIES ('skip.header.line.count' = '1');
