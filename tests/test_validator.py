"""Smoke tests covering split correctness and end-to-end validator behavior."""

import numpy as np
import pytest

from walk_forward import Split, WalkForwardValidator, anchored_splits, rolling_splits


def test_split_rejects_overlap() -> None:
    with pytest.raises(ValueError):
        Split(train_start=0, train_end=100, test_start=80, test_end=120)


def test_split_rejects_gap() -> None:
    with pytest.raises(ValueError):
        Split(train_start=0, train_end=100, test_start=110, test_end=130)


def test_anchored_splits_grow_train_window() -> None:
    splits = list(anchored_splits(n_samples=1000, initial_train_size=200, test_size=100))
    assert len(splits) == 8
    assert all(s.train_start == 0 for s in splits)
    assert splits[0].train_end == 200
    assert splits[-1].train_end == 900
    # Every test window strictly follows its train window.
    for s in splits:
        assert s.test_start == s.train_end
        assert s.test_size == 100


def test_rolling_splits_fixed_train_window() -> None:
    splits = list(rolling_splits(n_samples=1000, train_size=300, test_size=100))
    assert all(s.train_size == 300 for s in splits)
    # Successive train windows shift by test_size by default.
    diffs = [b.train_start - a.train_start for a, b in zip(splits, splits[1:])]
    assert all(d == 100 for d in diffs)


def test_no_future_leakage() -> None:
    """Every test sample must come strictly after the training window used to predict it."""
    for s in anchored_splits(500, 100, 50):
        assert s.test_start >= s.train_end
    for s in rolling_splits(500, 100, 50):
        assert s.test_start >= s.train_end


def test_validator_end_to_end() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 3))
    y = X @ np.array([1.0, -0.5, 0.3]) + 0.05 * rng.standard_normal(400)

    def factory() -> dict:
        return {"beta": None}

    def fit(m: dict, Xt: np.ndarray, yt: np.ndarray) -> None:
        m["beta"], *_ = np.linalg.lstsq(Xt, yt, rcond=None)

    def predict(m: dict, Xt: np.ndarray) -> np.ndarray:
        return Xt @ m["beta"]

    def metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(-np.mean((y_true - y_pred) ** 2))  # negative MSE, higher is better

    validator = WalkForwardValidator(factory, fit, predict, metric)
    result = validator.run(X, y, anchored_splits(400, 100, 50))

    assert result.n_folds == 6
    assert result.mean_score > -0.1  # noise is small, should be near zero
    assert all(f.n_test == 50 for f in result.folds)
