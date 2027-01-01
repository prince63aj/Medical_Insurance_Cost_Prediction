"""Process-local, aggregate-only monitoring for the prediction API."""
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from threading import Lock

WINDOW = 100
THRESHOLD = 0.15
CUTS = {"age": (30, 40, 50), "bmi": (18.5, 25, 30),
        "estimate_usd": (5000, 10000, 20000, 40000)}


def observe(counts, profile, estimate):
    for field in ("sex", "region", "children", "smoker"):
        counts[field][str(profile[field])] += 1
    for field, edges in CUTS.items():
        value = estimate if field == "estimate_usd" else profile[field]
        index = bisect_right(edges, value)
        label = (f"<{edges[0]}" if index == 0 else
                 f">={edges[-1]}" if index == len(edges) else
                 f"{edges[index-1]} to <{edges[index]}")
        counts[field][label] += 1


def reference(model, features):
    counts = defaultdict(Counter)
    for row, estimate in zip(features.to_dict("records"), model.predict(features), strict=True):
        row["smoker"] = "yes" if row["smoker_flag"] else "no"
        observe(counts, row, estimate)
    return {key: dict(values) for key, values in counts.items()}


def distance(expected, actual):
    n, m = sum(expected.values()), sum(actual.values())
    return sum(abs(expected.get(k, 0)/n - actual.get(k, 0)/m)
               for k in expected.keys() | actual.keys()) / 2


class Monitor:
    def __init__(self, baseline):
        self.baseline = baseline
        self.lock = Lock()
        self.statuses = Counter()
        self.elapsed = 0.0
        self.windows = deque(maxlen=10)
        self.counts = defaultdict(Counter)
        self.started = datetime.now(timezone.utc).isoformat()
        self.pending = 0

    def record(self, status, elapsed_ms, sample=None):
        with self.lock:
            self.statuses[str(status)] += 1
            self.elapsed += elapsed_ms
            if status != 200 or sample is None:
                return
            observe(self.counts, *sample)
            self.pending += 1
            if self.pending == WINDOW:
                scores = {key: distance(values, self.counts[key])
                          for key, values in (self.baseline or {}).items()}
                self.windows.append({
                    "ended_utc": datetime.now(timezone.utc).isoformat(),
                    "counts": dict(self.counts),
                    "total_variation": {k: round(v, 5) for k, v in scores.items()},
                    "alerts": [k for k, v in scores.items() if round(v, 12) >= THRESHOLD],
                })
                self.counts.clear()
                self.pending = 0

    def snapshot(self):
        with self.lock:
            total = sum(self.statuses.values())
            return dict(started_utc=self.started, requests=total, statuses=dict(self.statuses),
                        mean_latency_ms=round(self.elapsed/total, 2) if total else None,
                        reference_counts=self.baseline, window_size=WINDOW,
                        threshold=THRESHOLD, pending_successes=self.pending,
                        drift_status=("missing_reference" if not self.baseline else
                                      "warming_up" if not self.windows else "available"),
                        windows=list(self.windows))
