from google.cloud import bigquery
from google.cloud import storage
import json
from datetime import datetime

# -----------------------------------------------
# CONFIGURATION
# -----------------------------------------------
PROJECT_ID = "project-32ba058b-2121-4c49-b63"
DATASET_ID = "missinformation_raw"
TABLE_ID = "articles_raw"
BUCKET_NAME = "milan-missinformation-raw"

# -----------------------------------------------
# SETUP CLIENTS
# -----------------------------------------------
bq_client = bigquery.Client()
gcs_client = storage.Client()
bucket = gcs_client.bucket(BUCKET_NAME)

print("Connected to BigQuery and GCS")

# -----------------------------------------------
# BUILD TABLE REFERENCE
# -----------------------------------------------
table_ref = f"{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}"

# -----------------------------------------------
# LOAD CONFIG
# -----------------------------------------------
job_config = bigquery.LoadJobConfig(
    source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
    autodetect=True,
    write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    ignore_unknown_values=True
)

# -----------------------------------------------
# GET TODAY'S GCS PATH
# -----------------------------------------------
today = datetime.utcnow()
gcs_path = (
    f"gs://{BUCKET_NAME}/raw/news/"
    f"year={today.strftime('%Y')}/"
    f"month={today.strftime('%m')}/"
    f"day={today.strftime('%d')}/*.json"
)

print(f"Loading from: {gcs_path}")
print(f"Loading into: {table_ref}")

# -----------------------------------------------
# RUN LOAD JOB
# -----------------------------------------------
try:
    load_job = bq_client.load_table_from_uri(
        gcs_path,
        table_ref,
        job_config=job_config
    )

    print("Load job started...")
    load_job.result()  # wait for job to complete

    # Check results
    table = bq_client.get_table(table_ref)
    print(f"Load complete.")
    print(f"Total rows in table: {table.num_rows}")

except Exception as e:
    print(f"Error loading to BigQuery: {e}")
