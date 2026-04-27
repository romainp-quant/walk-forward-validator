"""Minimal end-to-end example: anchored walk-forward on synthetic data.

Run with:
    python examples/basic_usage.py
"""

import numpy as np

from walk_forward import WalkForwardValidator, anchored_splits


def main() -> None:
    rng = np.random.default_rng(42)
    n_samples = 1000
    n_features = 5

    # Synthetic regression problem with mild non-stationarity.
    X = rng.standard_normal((n_samples, n_features))
    true_beta = rng.standard_normal(n_features)
    drift = np.linspace(0, 1.5, n_samples).reshape(-1, 1)
    y = X @ true_beta + drift.ravel() + 0.3 * rng.standard_normal(n_samples)

    # Plain ridge regression with closed-form solution. No sklearn dependency.
    def model_factory() -> dict:
        return {"beta": None, "lambda_": 1.0}

    def fit(model: dict, X_train: np.ndarray, y_train: np.ndarray) -> None:
        n_features = X_train.shape[1]
        ridge = model["lambda_"] * np.eye(n_features)
        model["beta"] = np.linalg.solve(X_train.T @ X_train + ridge, X_train.T @ y_train)

    def predict(model: dict, X_test: np.ndarray) -> np.ndarray:
        return X_test @ model["beta"]

    def metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # Out-of-sample R squared. Higher is better.
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    validator = WalkForwardValidator(model_factory, fit, predict, metric)
    splits = list(anchored_splits(n_samples, initial_train_size=300, test_size=100))

    result = validator.run(X, y, splits)

    print(f"Walk-forward result on synthetic data ({n_samples} samples)")
    print("-" * 60)
    print(result.summary())
    print()
    for i, fold in enumerate(result.folds, start=1):
        print(
            f"  fold {i:2d} | "
            f"train [{fold.split.train_start:4d}:{fold.split.train_end:4d}] "
            f"({fold.n_train:4d}) | "
            f"test [{fold.split.test_start:4d}:{fold.split.test_end:4d}] "
            f"({fold.n_test:3d}) | "
            f"R^2 = {fold.score:+.4f}"
        )


if __name__ == "__main__":
    main()
