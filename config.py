import os

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
ES_URL = os.getenv("ES_URL", "http://localhost:9200")
METRICS_TOPIC = "metrics"
LOGS_TOPIC = "logs"
ES_INDEX = "aiops-anomalies"
FEATURES = ["cpu", "latency", "packet_loss", "bandwidth"]
WINDOW = 30
MODEL_PATH = os.getenv("MODEL_PATH", "models/lstm_ae.pt")
