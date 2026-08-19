from google.cloud import storage

client = storage.Client()

bucket = client.bucket("milan-missinformation-raw")
blob = bucket.blob("test/hello.json")
blob.upload_from_string(
    '{"message": "GCS is working"}',
    content_type="application/json"
)

print("Written to GCS successfully")
print(blob.download_as_text())
