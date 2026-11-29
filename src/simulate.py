"""Replay traffic through the platform and write the numbers the dashboard shows.

Two scenarios, both honest replays of real messages:
  healthy  - the canary is a better model, it earns promotion
  broken   - the canary was trained on corrupted labels, it must be rolled back
Plus a drift check: the same model scored on a shifted stream.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import canary, data, drift, model

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def corrupted(rows):
    """A model trained on labels that are wrong a third of the time."""
    out = []
    for i, row in enumerate(rows):
        label = row.label if i % 3 else 1 - row.label
        out.append(data.Example(text=row.text, label=label))
    return out


def run_scenario(name, canary_model, test_rows, weight=0.1):
    stable_model = model.load("stable.joblib")
    router = canary.CanaryRouter(stable_model, canary_model, weight=weight, min_samples=40)
    correct = {"stable": 0, "canary": 0}
    totals = {"stable": 0, "canary": 0}
    started = time.perf_counter()
    for row in test_rows:
        score, version = router.predict(row.text, label=row.label)
        totals[version] += 1
        if (score >= 0.5) == bool(row.label):
            correct[version] += 1
    elapsed = time.perf_counter() - started
    snap = router.snapshot()
    for version in ("stable", "canary"):
        snap["versions"][version]["accuracy"] = (
            round(correct[version] / totals[version], 4) if totals[version] else None)
    snap["scenario"] = name
    snap["traffic"] = len(test_rows)
    snap["wall_seconds"] = round(elapsed, 2)
    return snap


def main() -> None:
    rows = data.load()
    train_rows, test_rows = data.split(rows)

    stable, stable_auc = model.train(train_rows, test_rows, c=1.0, min_df=2)
    better, better_auc = model.train(train_rows, test_rows, c=4.0, min_df=1)
    bad, bad_auc = model.train(corrupted(train_rows), test_rows, c=1.0, min_df=2)
    model.save(stable, "stable.joblib")
    model.save(better, "canary.joblib")

    ref_scores = stable.predict_proba([r.text for r in test_rows])[:, 1].tolist()
    shift_rows = data.shifted(test_rows)
    shift_scores = stable.predict_proba([r.text for r in shift_rows])[:, 1].tolist()
    vocab = set(w for r in train_rows for w in r.text.lower().split())
    psi_v = drift.psi(ref_scores, shift_scores)
    ks_v = drift.ks(ref_scores, shift_scores)
    drift_report = {
        "psi": round(psi_v, 4),
        "ks": round(ks_v, 4),
        "oov_rate": round(drift.oov_rate(vocab, [r.text for r in shift_rows]), 4),
        "verdict": drift.verdict(psi_v, ks_v),
        "reference_mean_score": round(float(np.mean(ref_scores)), 4),
        "shifted_mean_score": round(float(np.mean(shift_scores)), 4),
    }

    healthy = run_scenario("healthy canary", better, test_rows)
    broken = run_scenario("broken canary", bad, test_rows)

    report = {
        "data": {"messages": len(rows), "train": len(train_rows), "test": len(test_rows),
                 "spam_rate": round(sum(r.label for r in rows) / len(rows), 4)},
        "models": {
            "stable": {"auc": round(stable_auc, 4), "config": "TF-IDF 1-2 grams, min_df 2, C=1.0"},
            "better_canary": {"auc": round(better_auc, 4), "config": "TF-IDF 1-2 grams, min_df 1, C=4.0"},
            "broken_canary": {"auc": round(bad_auc, 4),
                              "config": "trained on labels corrupted a third of the time"},
        },
        "drift": drift_report,
        "scenarios": {"healthy": healthy, "broken": broken},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.join(HERE, "docs"), exist_ok=True)
    json.dump(report, open(os.path.join(HERE, "docs", "report.json"), "w"), indent=1)
    json.dump(ref_scores, open(os.path.join(HERE, "models", "reference_scores.json"), "w"))
    print(json.dumps(report, indent=1)[:2500])


if __name__ == "__main__":
    main()
