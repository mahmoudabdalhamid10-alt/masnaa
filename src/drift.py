"""Drift detection on the traffic a deployed model actually sees."""
from __future__ import annotations

import numpy as np


def psi(reference, current, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist = np.clip(np.histogram(ref, bins=edges)[0] / max(len(ref), 1), 1e-4, None)
    cur_hist = np.clip(np.histogram(cur, bins=edges)[0] / max(len(cur), 1), 1e-4, None)
    return float(np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist)))


def ks(reference, current) -> float:
    """Two-sample Kolmogorov-Smirnov statistic, written out rather than imported."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(current, dtype=float))
    grid = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, grid, side="right") / max(len(ref), 1)
    cdf_cur = np.searchsorted(cur, grid, side="right") / max(len(cur), 1)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def oov_rate(reference_vocab, texts) -> float:
    tokens = [t for text in texts for t in text.lower().split()]
    if not tokens:
        return 0.0
    return float(sum(1 for t in tokens if t not in reference_vocab) / len(tokens))


def verdict(psi_value: float, ks_value: float) -> str:
    if psi_value > 0.25 or ks_value > 0.2:
        return "drift"
    if psi_value > 0.1 or ks_value > 0.1:
        return "watch"
    return "stable"
