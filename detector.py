"""Consumes metrics + logs from Kafka, scores them, indexes results into Elasticsearch."""
import json
from collections import deque
from datetime import datetime, timezone

import numpy as np
import torch
from elasticsearch import Elasticsearch
from kafka import KafkaConsumer

from aiops.alerting.correlation import severity, top_features, root_cause_hint
from aiops.config import (KAFKA_BOOTSTRAP, ES_URL, METRICS_TOPIC, LOGS_TOPIC,
                          ES_INDEX, FEATURES, WINDOW, MODEL_PATH)
from aiops.log_parsing.parser import LogParser
from aiops.models.lstm_autoencoder import LSTMAutoencoder, anomaly_scores


def main():
    ckpt = torch.load(MODEL_PATH)
    model = LSTMAutoencoder(ckpt["n_features"])
    model.load_state_dict(ckpt["state"])
    mean, std, thr = np.array(ckpt["mean"]), np.array(ckpt["std"]), ckpt["threshold"]

    es = Elasticsearch(ES_URL)
    parser = LogParser()
    recent_events = deque(maxlen=20)
    buf = deque(maxlen=WINDOW)

    consumer = KafkaConsumer(METRICS_TOPIC, LOGS_TOPIC, bootstrap_servers=KAFKA_BOOTSTRAP,
                             value_deserializer=lambda b: json.loads(b.decode()),
                             auto_offset_reset="latest")
    for msg in consumer:
        if msg.topic == LOGS_TOPIC:
            recent_events.append(parser.parse(msg.value["line"])["event_id"])
            continue

        row = np.array([msg.value[f] for f in FEATURES], dtype="float32")
        buf.append((row - mean) / std)
        if len(buf) < WINDOW:
            continue

        window = np.array(buf, dtype="float32")
        score = float(anomaly_scores(model, window[None])[0])
        doc = {"@timestamp": datetime.now(timezone.utc).isoformat(),
               "anomaly_score": score, "is_anomaly": bool(score > thr),
               **{f: float(v) for f, v in zip(FEATURES, row)}}
        if doc["is_anomaly"]:
            dev = top_features(window[-1], FEATURES)
            doc["severity"] = severity(score, thr)
            doc["root_cause_hint"] = root_cause_hint(dev, list(recent_events))
            print("ALERT", doc["severity"], doc["root_cause_hint"])
        es.index(index=ES_INDEX, document=doc)


if __name__ == "__main__":
    main()
