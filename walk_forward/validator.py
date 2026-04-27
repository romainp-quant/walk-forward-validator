"""High-level walk-forward validator.

Takes a model factory, a fit function, a predict function, and a metric — runs
the full walk-forward loop and returns out-of-sample metrics per fold plus an
aggregate. Stays deliberately small so it works with any framework: scikit-learn,
PyTorch, XGBoost, plain NumPy. The user owns the model.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from walk_forward.splits import Split


@dataclass
class FoldResult:
    """Out-of-sample result for a single fold."""

    split: Split
    score: float
    n_train: int
    n_test: int
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class WalkForwardResult:
    """Aggregate result across all folds."""

    folds: list[FoldResult]

    @property
    def mean_score(self) -> float:
        if not self.folds:
            return float("nan")
        return float(np.mean([f.score for f in self.folds]))

    @property
    def std_score(self) -> float:
        if not self.folds:
            return float("nan")
        return float(np.std([f.score for f in self.folds], ddof=1)) if len(self.folds) > 1 else 0.0

    @property
    def n_folds(self) -> int:
        return len(self.folds)

    def summary(self) -> str:
        if not self.folds:
            return "No folds completed."
        return (
            f"{self.n_folds} folds | "
            f"mean = {self.mean_score:.6f} | "
            f"std = {self.std_score:.6f} | "
            f"min = {min(f.score for f in self.folds):.6f} | "
            f"max = {max(f.score for f in self.folds):.6f}"
        )


class WalkForwardValidator:
    """Run walk-forward validation given a model factory, fit, predict, and metric.

    The validator is intentionally framework-agnostic. You provide:

    * ``model_factory()``                              -> a fresh model per fold
    * ``fit(model, X_train, y_train)``                 -> fits in place
    * ``predict(model, X_test)`` -> ``y_pred``         -> any array-like
    * ``metric(y_true, y_pred)`` -> ``float``          -> higher or lower is better, your call

    Splits are generated externally (see ``walk_forward.splits``) and passed in as
    an iterable. This makes it trivial to test the validator on toy data and to
    swap split strategies without touching the validator.
    """

    def __init__(
        self,
        model_factory: Callable[[], Any],
        fit: Callable[[Any, np.ndarray, np.ndarray], None],
        predict: Callable[[Any, np.ndarray], np.ndarray],
        metric: Callable[[np.ndarray, np.ndarray], float],
    ) -> None:
        self.model_factory = model_factory
        self.fit = fit
        self.predict = predict
        self.metric = metric

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        splits: Iterable[Split],
    ) -> WalkForwardResult:
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")

        folds: list[FoldResult] = []
        for split in splits:
            X_train = X[split.train_start : split.train_end]
            y_train = y[split.train_start : split.train_end]
            X_test = X[split.test_start : split.test_end]
            y_test = y[split.test_start : split.test_end]

            model = self.model_factory()
            self.fit(model, X_train, y_train)
            y_pred = self.predict(model, X_test)
            score = float(self.metric(y_test, y_pred))

            folds.append(
                FoldResult(
                    split=split,
                    score=score,
                    n_train=split.train_size,
                    n_test=split.test_size,
                )
            )

        return WalkForwardResult(folds=folds)
