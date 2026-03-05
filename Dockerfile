FROM python:3.11

WORKDIR /app


RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    libgomp1


COPY requirements.txt .


RUN pip install --upgrade pip

RUN pip install -r requirements.txt

COPY . .

CMD ["python", "src/consumer.py"]