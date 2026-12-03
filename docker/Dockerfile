# Base image for Spark jobs, the streaming job, the API and the UI.
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/lbviral
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY ui ./ui
ENV PYTHONPATH=/opt/lbviral/src \
    LB_DATA_DIR=/opt/lbviral/data \
    PYTHONUNBUFFERED=1
