import json
import logging
import os
import threading
from collections import deque

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

LATENCY = Histogram("analyze_stage_latency_seconds", "Per-stage latency", ["stage"],
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5))
REQUESTS = Counter("analyze_requests_total", "Requests", ["status", "calibration"])
DRIFT_PSI = Gauge("feature_drift_psi", "PSI vs baseline (>0.1 moderate, >0.25 significant)", ["feature"])

FEATURES = ("L", "a", "b", "cast_strength")
log = logging.getLogger("skin")


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    """Bootstraps a baseline from the first `window` requests (or loads baseline.json),
    then computes PSI of the rolling window every `check_every` requests."""

    def __init__(self, data_dir, window=500, check_every=50):
        os.makedirs(data_dir, exist_ok=True)
        self.path = os.path.join(data_dir, "baseline.json")
        self.window, self.check_every = window, check_every
        self.buf = deque(maxlen=window)
        self.boot, self.n = [], 0
        self.lock = threading.Lock()
        self.baseline = None
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.baseline = {k: np.array(v) for k, v in json.load(f).items()}

    def observe(self, feats):
        vec = [feats[k] for k in FEATURES]
        with self.lock:
            if self.baseline is None:
                self.boot.append(vec)
                if len(self.boot) >= self.window:
                    arr = np.array(self.boot)
                    self.baseline = {k: arr[:, i] for i, k in enumerate(FEATURES)}
                    with open(self.path, "w") as f:
                        json.dump({k: v.tolist() for k, v in self.baseline.items()}, f)
                return
            self.buf.append(vec)
            self.n += 1
            if self.n % self.check_every == 0 and len(self.buf) >= 100:
                arr = np.array(self.buf)
                for i, k in enumerate(FEATURES):
                    v = psi(self.baseline[k], arr[:, i])
                    DRIFT_PSI.labels(k).set(v)
                    if v > 0.25:
                        log.warning(json.dumps({"event": "drift", "feature": k, "psi": round(v, 3)}))
