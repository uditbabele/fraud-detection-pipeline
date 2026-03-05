# Real-Time Fraud Detection Pipeline

A production-style machine learning pipeline for detecting fraudulent transactions in real time.

## Tech Stack

- Python
- Kafka
- Redis
- LightGBM
- Docker
- Kubernetes

## Architecture

Producer → Kafka → Consumer → Feature Store → ML Model → Fraud Detection

## Features

- Real-time streaming fraud detection
- Kafka message pipeline
- Redis feature store
- Docker containerization
- Kubernetes deployment

## Run locally

Start Kafka and Redis:

docker-compose up

Run consumer:

python src/consumer.py

Run producer:

python src/producer.py