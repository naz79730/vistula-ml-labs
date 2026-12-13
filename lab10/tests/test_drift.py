import numpy as np

from drift import check, should_retrain


def test_same_data_no_alert():
    rng = np.random.default_rng(42)
    assert not check(rng.normal(0, 1, 5000), rng.normal(0, 1, 500))[2]


def test_shifted_data_alert():
    rng = np.random.default_rng(42)
    assert check(rng.normal(0, 1, 5000), rng.normal(1, 1, 500))[2]


def test_retrain_policy():
    assert should_retrain([True, True, True], 0.0)
    assert not should_retrain([True, False, True], 0.0)
    assert should_retrain([False], 0.06)
