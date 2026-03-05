from kafka import KafkaProducer
import json
import time
import random

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    api_version=(0,10,1),
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

topic = "transactions"

print("Producer started...")

while True:

    transaction = {
        "user_id": random.randint(1, 10),
        "amount": random.randint(10, 5000)
    }

    producer.send(topic, transaction)

    print("Sent:", transaction)

    time.sleep(2)