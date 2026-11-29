from src import drift


def test_psi_identical_is_zero():
    xs = [0.1, 0.2, 0.3, 0.4, 0.5] * 20
    assert drift.psi(xs, xs) < 0.01


def test_psi_shift_is_high():
    ref = [i / 1000 for i in range(100)]
    cur = [0.6 + i / 1000 for i in range(100)]
    assert drift.psi(ref, cur) > 0.25
    assert drift.verdict(drift.psi(ref, cur), 0.0) == "drift"


def test_ks_range():
    assert 0 <= drift.ks([0.1, 0.2, 0.3], [0.1, 0.5, 0.9]) <= 1


def test_oov_rate():
    assert drift.oov_rate({"a", "b"}, ["a b c"]) == 1 / 3
