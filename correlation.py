"""Severity levels and simple root-cause hints from correlated events."""

HINT_RULES = [
    ({"latency", "packet_loss"}, "Latency + packet loss: likely network link or switch/router issue."),
    ({"bandwidth", "latency"}, "Bandwidth saturation causing latency: check traffic spikes."),
    ({"cpu"}, "High CPU load: check runaway processes or recent deployments."),
    ({"packet_loss"}, "Packet loss: check interface errors and cabling."),
]


def severity(score: float, threshold: float) -> str:
    r = score / threshold
    if r >= 3:
        return "critical"
    if r >= 2:
        return "high"
    return "medium"


def top_features(last_row, features, k=2, min_dev=2.0):
    """Features deviating most in the latest (already standardized) row."""
    dev = abs(last_row)
    idx = dev.argsort()[::-1][:k]
    return [features[i] for i in idx if dev[i] > min_dev]


def root_cause_hint(deviating, recent_events):
    dev = set(deviating)
    hint = next((h for req, h in HINT_RULES if req <= dev), "Unknown cause: inspect recent logs.")
    if recent_events:
        hint += f" Correlated log events: {', '.join(sorted(set(recent_events))[:3])}."
    return hint
