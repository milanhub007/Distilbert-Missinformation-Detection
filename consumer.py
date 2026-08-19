from kafka import KafkaConsumer
from google.cloud import storage
import json
import uuid
from datetime import datetime

# -----------------------------------------------
# CONFIGURATION
# -----------------------------------------------
KAFKA_TOPIC = "news-articles"
KAFKA_BROKER = "localhost:9092"
BUCKET_NAME = "milan-missinformation-raw"  # replace with your bucket name

# -----------------------------------------------
# SETUP GCS CLIENT
# -----------------------------------------------
gcs_client = storage.Client()
bucket = gcs_client.bucket(BUCKET_NAME)

print("Connected to GCS bucket:", BUCKET_NAME)

# -----------------------------------------------
# SETUP KAFKA CONSUMER
# -----------------------------------------------
consumer = KafkaConsumer(
    KAFKA_TOPIC,
    bootstrap_servers=[KAFKA_BROKER],
    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
    auto_offset_reset='earliest',
    group_id='misinformation-gcs-group',
)

print(f"Connected to Kafka topic: {KAFKA_TOPIC}")
print("Waiting for messages...")
print("-" * 50)


# -----------------------------------------------
# HELPER — build GCS file path
# -----------------------------------------------
def build_gcs_path(article):
    """
    Builds a date-partitioned path for each article.
    Output example:
    raw/news/year=2026/month=05/day=29/abc123.json
    """
    now = datetime.utcnow()
    unique_id = str(uuid.uuid4())[:8]

    path = (
        f"raw/news/"
        f"year={now.strftime('%Y')}/"
        f"month={now.strftime('%m')}/"
        f"day={now.strftime('%d')}/"
        f"{unique_id}.json"
    )
    return path


# -----------------------------------------------
# HELPER — save article to GCS
# -----------------------------------------------
def save_to_gcs(article, path):
    try:
        blob = bucket.blob(path)
        blob.upload_from_string(
            json.dumps(article, ensure_ascii=False),
            content_type="application/json"
        )
        return True
    except Exception as e:
        print(f"GCS upload error: {e}")
        return False


# -----------------------------------------------
# MAIN LOOP — read from Kafka, save to GCS
# -----------------------------------------------
message_count = 0
error_count = 0

for message in consumer:
    article = message.value

    # Build the GCS file path
    gcs_path = build_gcs_path(article)

    # Save to GCS
    success = save_to_gcs(article, gcs_path)

    if success:
        message_count += 1
        print(f"Saved [{message_count}] partition={message.partition} offset={message.offset}")
        print(f"  Title:  {article.get('title', 'N/A')[:70]}")
        print(f"  Source: {article.get('source', 'N/A')}")
        print(f"  Path:   gs://{BUCKET_NAME}/{gcs_path}")
        print()
    else:
        error_count += 1
        print(f"Failed to save: {article.get('title', 'N/A')[:60]}")
