from src import data, model


def test_deterministic_scores():
    rows = data.load()[:400]
    train_rows, test_rows = data.split(rows)
    a, auc_a = model.train(train_rows, test_rows)
    b, auc_b = model.train(train_rows, test_rows)
    sample = [r.text for r in test_rows[:20]]
    assert a.predict_proba(sample).tolist() == b.predict_proba(sample).tolist()
    assert auc_a == auc_b


def test_auc_above_chance():
    rows = data.load()
    train_rows, test_rows = data.split(rows)
    _, auc = model.train(train_rows, test_rows)
    assert auc > 0.95
