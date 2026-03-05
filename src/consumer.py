from kafka import KafkaConsumer
import json

consumer = KafkaConsumer(
    "transactions",
    bootstrap_servers="localhost:9092",
    api_version=(0,10,1),
    auto_offset_reset="earliest",
    enable_auto_commit=True,
    group_id="fraud-group",
    value_deserializer=lambda x: json.loads(x.decode("utf-8"))
)

print("Consumer started... waiting for transactions")

for message in consumer:

    transaction = message.value

    print("\nTransaction received:", transaction)

    amount = transaction["amount"]

    # simple fraud rule (demo)
    if amount > 3000:
        print("🚨 FRAUD DETECTED")
    else:
        print("Legitimate transaction")