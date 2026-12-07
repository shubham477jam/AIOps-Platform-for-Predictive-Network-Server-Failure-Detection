"""Replays a metrics CSV into Kafka to simulate live telemetry."""
import argparse
import json
import time

import pandas as pd
from kafka import KafkaProducer

from aiops.config import KAFKA_BOOTSTRAP, METRICS_TOPIC, FEATURES

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--delay", type=float, default=0.2)
    a = p.parse_args()
    prod = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP,
                         value_serializer=lambda v: json.dumps(v).encode())
    for _, row in pd.read_csv(a.data)[FEATURES].iterrows():
        prod.send(METRICS_TOPIC, {**row.to_dict(), "ts": time.time()})
        time.sleep(a.delay)
    prod.flush()
