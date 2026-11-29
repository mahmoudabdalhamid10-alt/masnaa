"""A canary router: send a slice of traffic to a new model, watch it, roll back."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class VersionStats:
    requests: int = 0
    errors: int = 0
    correct: int = 0
    labelled: int = 0
    latencies: deque = field(default_factory=lambda: deque(maxlen=500))

    def record(self, latency_ms: float, failed: bool) -> None:
        self.requests += 1
        if failed:
            self.errors += 1
        self.latencies.append(latency_ms)

    def record_label(self, correct: bool) -> None:
        """Quality feedback, which in production arrives minutes or days later."""
        self.labelled += 1
        if correct:
            self.correct += 1

    @property
    def accuracy(self):
        return self.correct / self.labelled if self.labelled else None

    @property
    def error_rate(self) -> float:
        return self.errors / self.requests if self.requests else 0.0

    @property
    def p95(self) -> float:
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


class CanaryRouter:
    """Route traffic between a stable version and a canary, with automatic rollback."""

    def __init__(self, stable, canary, weight: float = 0.1, min_samples: int = 50,
                 error_budget: float = 0.15, latency_budget_ms: float = 25.0,
                 quality_margin: float = 0.02):
        self.models = {"stable": stable, "canary": canary}
        self.weight = weight
        self.min_samples = min_samples
        self.error_budget = error_budget
        self.latency_budget_ms = latency_budget_ms
        self.quality_margin = quality_margin
        self.stats = {"stable": VersionStats(), "canary": VersionStats()}
        self.events = []
        self._counter = 0

    def choose(self) -> str:
        """Deterministic split, so a replay is reproducible."""
        self._counter += 1
        if self.weight <= 0:
            return "stable"
        return "canary" if (self._counter % 100) < int(self.weight * 100) else "stable"

    def predict(self, text: str, label: int | None = None):
        version = self.choose()
        model = self.models[version]
        started = time.perf_counter()
        failed = False
        try:
            score = float(model.predict_proba([text])[0, 1])
        except Exception:  # a model that throws is a failed request, not a crash
            score, failed = 0.0, True
        latency_ms = (time.perf_counter() - started) * 1000
        self.stats[version].record(latency_ms, failed)
        if label is not None and not failed:
            self.stats[version].record_label((score >= 0.5) == bool(label))
        self.maybe_rollback()
        return score, version

    def maybe_rollback(self) -> None:
        canary = self.stats["canary"]
        stable = self.stats["stable"]
        if self.weight >= 1.0 or self.weight <= 0 or canary.requests < self.min_samples:
            return
        if canary.error_rate > self.error_budget:
            self.rollback("canary error rate %.1f%% over budget" % (canary.error_rate * 100))
            return
        if canary.p95 > self.latency_budget_ms:
            self.rollback("canary p95 %.1f ms over budget" % canary.p95)
            return
        # quality gate: labels arrive later, so this is the check that matters
        if canary.accuracy is not None and stable.accuracy is not None:
            if canary.accuracy < stable.accuracy - self.quality_margin:
                self.rollback("canary accuracy %.3f below stable %.3f" % (canary.accuracy, stable.accuracy))
            elif canary.accuracy > stable.accuracy + self.quality_margin and canary.labelled >= 2 * self.min_samples:
                self.promote()

    def rollback(self, reason: str) -> None:
        if self.weight == 0:
            return
        self.weight = 0.0
        self.events.append({"event": "rollback", "reason": reason,
                            "canary_requests": self.stats["canary"].requests,
                            "canary_error_rate": round(self.stats["canary"].error_rate, 4)})

    def promote(self) -> None:
        self.weight = 1.0
        self.events.append({"event": "promote", "canary_requests": self.stats["canary"].requests,
                            "canary_error_rate": round(self.stats["canary"].error_rate, 4)})

    def snapshot(self) -> dict:
        return {
            "canary_weight": self.weight,
            "versions": {
                name: {"requests": s.requests, "error_rate": round(s.error_rate, 4),
                       "p95_ms": round(s.p95, 2), "labelled": s.labelled,
                       "accuracy": None if s.accuracy is None else round(s.accuracy, 4)}
                for name, s in self.stats.items()
            },
            "events": self.events,
        }
