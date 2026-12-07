"""Turn unstructured logs into structured events (Drain) and vectors (TF-IDF)."""
from drain3 import TemplateMiner
from sklearn.feature_extraction.text import TfidfVectorizer


class LogParser:
    def __init__(self):
        self.miner = TemplateMiner()
        self.tfidf = TfidfVectorizer()
        self._fitted = False

    def parse(self, line: str) -> dict:
        r = self.miner.add_log_message(line.strip())
        return {"event_id": f"E{r['cluster_id']}", "template": r["template_mined"], "raw": line}

    def fit_tfidf(self, templates):
        self.tfidf.fit(templates)
        self._fitted = True

    def vectorize(self, templates):
        if not self._fitted:
            self.fit_tfidf(templates)
        return self.tfidf.transform(templates).toarray()
