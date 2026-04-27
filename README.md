# walk-forward-validator

Python template for time-series cross-validation. Anchored and rolling walk-forward splits, framework-agnostic, no scikit-learn dependency.

## Why walk-forward

Standard k-fold cross-validation shuffles your data. On time-series — market prices, order book ticks, anything where today depends on yesterday — that shuffling lets future information leak into the training set. The model looks brilliant in backtest and falls apart in production.

Walk-forward validation fixes this by enforcing strict temporal ordering: every test sample comes strictly *after* every training sample used to predict it. No shuffling, no leakage, no future bleeding back.

Two strategies are supported:

- **Anchored** — train window starts at index 0 and grows. Each refit sees more history. Useful when older regimes still matter.
- **Rolling** — train window has a fixed size and slides forward. Each refit forgets the past. Useful when only recent regimes matter.

## Install

```bash
pip install -e .
```

For the example: `pip install -e ".[example]"`. For tests: `pip install -e ".[dev]"`.

## Quick start

```python
import numpy as np
from walk_forward import WalkForwardValidator, anchored_splits

# Your model, fit, predict, metric — anything callable works.
def model_factory():
    return {"beta": None}

def fit(model, X_train, y_train):
    model["beta"], *_ = np.linalg.lstsq(X_train, y_train, rcond=None)

def predict(model, X_test):
    return X_test @ model["beta"]

def metric(y_true, y_pred):
    return float(-np.mean((y_true - y_pred) ** 2))  # negative MSE

validator = WalkForwardValidator(model_factory, fit, predict, metric)
splits = anchored_splits(n_samples=len(X), initial_train_size=300, test_size=100)
result = validator.run(X, y, splits)

print(result.summary())
# -> "7 folds | mean = -0.012345 | std = 0.003421 | min = -0.018 | max = -0.007"
```

Run the included example:

```bash
python examples/basic_usage.py
```

## Design

The validator stays deliberately small (~150 lines) and framework-agnostic. You bring the model, the fit function, the predict function, and the metric. No sklearn coupling, no PyTorch coupling, no opinion about your problem.

This means you can use it with:

- scikit-learn estimators (`fit = lambda m, X, y: m.fit(X, y)`)
- PyTorch training loops
- XGBoost / LightGBM
- Plain NumPy / closed-form solvers
- Anything else with a fit/predict shape

## Splits API

```python
from walk_forward import anchored_splits, rolling_splits

# Anchored: train grows from 0
for split in anchored_splits(n_samples=1000, initial_train_size=200, test_size=100):
    print(split.train_start, split.train_end, split.test_start, split.test_end)
# -> 0 200 200 300
# -> 0 300 300 400
# -> ...

# Rolling: fixed train window slides forward
for split in rolling_splits(n_samples=1000, train_size=300, test_size=100):
    print(split.train_start, split.train_end, split.test_start, split.test_end)
# -> 0 300 300 400
# -> 100 400 400 500
# -> ...
```

Both generators accept an optional `step` argument to control how much the windows advance between folds. Default is `step = test_size` (no overlap, no gap between successive test windows).

## What this is not

- Not a backtesting engine. It validates models on time-series, period.
- Not a hyperparameter search. Wrap it in your own loop.
- Not a substitute for thinking about non-stationarity. Walk-forward catches the obvious leakage; regime shifts still need domain judgment.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT.
