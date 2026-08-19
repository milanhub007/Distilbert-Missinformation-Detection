from kafka import KafkaProducer
import requests, json, os, time
from datetime import datetime

NEWS_API_KEY = os.environ["NEWS_API_KEY"]

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)


def fetch_and_produce():
    try:
        response = requests.get(
            'https://newsapi.org/v2/everything',
            params={
                'q': 'climate OR virus',
                'language': 'en',
                'pageSize': 100,
                'apiKey': NEWS_API_KEY
            },
            timeout=10
        )
        response.raise_for_status()
        articles = response.json().get('articles', [])

        for article in articles:
            if not article.get('title'):
                continue

            message = {
                'title': article['title'],
                'source': article['source']['name'],
                'url': article['url'],
                'published_at': article['publishedAt'],
                'content': article['content'],
                'ingested_at': datetime.utcnow().isoformat()
            }
            producer.send('news-articles', value=message)
            print(f"Sent: {message['title'][:60]}")

        producer.flush()
        print(f"Done. {len(articles)} articles sent.")

    except requests.exceptions.RequestException as e:
        print(f"API error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")


# Run every hour
try:
    while True:
        fetch_and_produce()
        print("Sleeping 1 minute...")
        time.sleep(60)
except KeyboardInterrupt:
    print("Shutting down...")
    producer.close()
