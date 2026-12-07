# AIOps Platform for Predictive Network & Server Failure Detection

An AI-driven monitoring platform that predicts failures in network devices and servers **before downtime occurs**, using time-series metrics (CPU, latency, packet loss, bandwidth) and system logs.

**Tech:** Python · PyTorch · LSTM Autoencoder · Kafka · Elasticsearch · Grafana · Docker

## Features
- **Log parsing pipeline**: Drain template mining + TF-IDF turns unstructured logs into structured events
- **LSTM Autoencoder**: detects anomalous behaviour in multivariate metrics via reconstruction error
- **Streaming pipeline**: Kafka -> detector -> Elasticsearch in near real time
- **Severity-based alerts** with automated **root-cause hints** from event correlation
- **Grafana dashboards**: uptime, anomaly scores, incident timelines
- **Dockerized** full stack (one command to run)
- **Evaluated** on NAB, HDFS and BGL against Isolation Forest and threshold baselines (precision, recall, F1)

## Architecture
```
Metrics/Logs -> Kafka (metrics, logs) -> Detector (Drain + TF-IDF + LSTM-AE)
                                              |
                                              v
                                   Elasticsearch (anomalies) -> Grafana
```

## Project structure
```
src/aiops/
  config.py
  log_parsing/parser.py        # Drain + TF-IDF
  models/lstm_autoencoder.py   # model + windowing
  models/train.py              # training script
  models/baselines.py          # Isolation Forest, threshold
  streaming/producer.py        # sends metrics/logs to Kafka
  streaming/detector.py        # consumes, scores, alerts, indexes to ES
  alerting/correlation.py      # severity + root-cause hints
  evaluation/evaluate.py       # P/R/F1 vs baselines
grafana/                       # datasource provisioning
docker-compose.yml
```

## Quick start
```bash
git clone https://github.com/YOUR-USERNAME/aiops-platform.git
cd aiops-platform
docker compose up -d zookeeper kafka elasticsearch grafana
pip install -r requirements.txt
```
Train on normal data (CSV with columns `cpu,latency,packet_loss,bandwidth`):
```bash
python -m aiops.models.train --data data/normal_metrics.csv --out models/lstm_ae.pt
```
Run the pipeline (two terminals):
```bash
python -m aiops.streaming.detector
python -m aiops.streaming.producer --data data/normal_metrics.csv
```
Open Grafana at http://localhost:3000 (admin / admin).

## Evaluation
```bash
python -m aiops.evaluation.evaluate --data data/labeled_metrics.csv
```
Datasets: [NAB](https://github.com/numenta/NAB), [HDFS & BGL (Loghub)](https://github.com/logpai/loghub). Put a labeled CSV (`cpu,latency,packet_loss,bandwidth,label`) in `data/`.

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Threshold | - | - | - |
| Isolation Forest | - | - | - |
| LSTM Autoencoder | - | - | 
MIT

