from src import canary, data, model


def _pair():
    rows = data.load()
    train_rows, test_rows = data.split(rows)
    stable, _ = model.train(train_rows, test_rows)
    better, _ = model.train(train_rows, test_rows, c=4.0, min_df=1)
    return stable, better, test_rows


def test_promote_happens_once():
    stable, better, rows = _pair()
    r = canary.CanaryRouter(stable, better, weight=0.5, min_samples=10)
    for _ in range(40):
        for name, correct in (("canary", True), ("stable", False)):
            r.stats[name].record(1.0, failed=False)
            r.stats[name].record_label(correct)
        r.maybe_rollback()
    promotes = [e for e in r.events if e["event"] == "promote"]
    assert len(promotes) == 1
    assert r.weight == 1.0


def test_rollback_on_errors():
    stable, better, rows = _pair()
    r = canary.CanaryRouter(stable, better, weight=0.5, min_samples=5, error_budget=0.1)
    for _ in range(10):
        r.stats["canary"].record(1.0, failed=True)
        r.maybe_rollback()
    assert r.weight == 0.0
    assert r.events[-1]["event"] == "rollback"
    assert "error" in r.events[-1]["reason"]


def test_rollback_on_quality():
    stable, better, rows = _pair()
    r = canary.CanaryRouter(stable, better, weight=0.5, min_samples=10)
    for _ in range(40):
        r.stats["canary"].record(1.0, failed=False)
        r.stats["canary"].record_label(False)
        r.stats["stable"].record(1.0, failed=False)
        r.stats["stable"].record_label(True)
        r.maybe_rollback()
    assert r.weight == 0.0
    assert "accuracy" in r.events[-1]["reason"]


def test_weight_one_serves_canary_only():
    stable, better, rows = _pair()
    r = canary.CanaryRouter(stable, better, weight=1.0)
    versions = {r.predict(row.text)[1] for row in rows[:50]}
    assert versions == {"canary"}
