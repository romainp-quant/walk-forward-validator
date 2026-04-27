"""Split generators for walk-forward validation.

Two strategies are supported:

* anchored: train window starts at index 0 and grows; test window slides forward.
* rolling: train window has a fixed size; both train and test slide forward together.

Both strategies guarantee strict temporal ordering: every test sample's index is
strictly greater than every train sample's index used to predict it. There is no
shuffling, no leakage, and no future information bleeding back into training.
"""

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class Split:
    """A single train/test split.

    Attributes
    ----------
    train_start : int
        Inclusive start index of the training window.
    train_end : int
        Exclusive end index of the training window.
    test_start : int
        Inclusive start index of the test window. Always equals train_end.
    test_end : int
        Exclusive end index of the test window.
    """

    train_start: int
    train_end: int
    test_start: int
    test_end: int

    def __post_init__(self) -> None:
        if self.train_start < 0:
            raise ValueError("train_start must be >= 0")
        if self.train_end <= self.train_start:
            raise ValueError("train window must be non-empty")
        if self.test_start != self.train_end:
            raise ValueError("test must start where train ends (no gap, no overlap)")
        if self.test_end <= self.test_start:
            raise ValueError("test window must be non-empty")

    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start

    @property
    def test_size(self) -> int:
        return self.test_end - self.test_start


def anchored_splits(
    n_samples: int,
    initial_train_size: int,
    test_size: int,
    step: int | None = None,
) -> Iterator[Split]:
    """Generate anchored walk-forward splits.

    The training window always starts at index 0 and grows over time. Useful when
    you want the model to see all available history at each refit.

    Parameters
    ----------
    n_samples : int
        Total number of samples in the dataset.
    initial_train_size : int
        Size of the very first training window.
    test_size : int
        Size of every test window. Also defines how far the train window grows
        between splits when ``step`` is None.
    step : int, optional
        Step size between consecutive train_end positions. Defaults to ``test_size``
        (no overlap, no gap between successive test windows).

    Yields
    ------
    Split
    """
    if initial_train_size <= 0 or test_size <= 0:
        raise ValueError("initial_train_size and test_size must be positive")
    if initial_train_size + test_size > n_samples:
        raise ValueError("not enough samples for even a single split")

    step = test_size if step is None else step
    if step <= 0:
        raise ValueError("step must be positive")

    train_end = initial_train_size
    while train_end + test_size <= n_samples:
        yield Split(
            train_start=0,
            train_end=train_end,
            test_start=train_end,
            test_end=train_end + test_size,
        )
        train_end += step


def rolling_splits(
    n_samples: int,
    train_size: int,
    test_size: int,
    step: int | None = None,
) -> Iterator[Split]:
    """Generate rolling walk-forward splits.

    The training window has a fixed size and slides forward. Useful when you want
    the model to forget old regimes and adapt to recent data only.

    Parameters
    ----------
    n_samples : int
        Total number of samples.
    train_size : int
        Fixed size of the training window.
    test_size : int
        Fixed size of every test window.
    step : int, optional
        Step size between consecutive splits. Defaults to ``test_size``.

    Yields
    ------
    Split
    """
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be positive")
    if train_size + test_size > n_samples:
        raise ValueError("not enough samples for even a single split")

    step = test_size if step is None else step
    if step <= 0:
        raise ValueError("step must be positive")

    train_start = 0
    while train_start + train_size + test_size <= n_samples:
        train_end = train_start + train_size
        yield Split(
            train_start=train_start,
            train_end=train_end,
            test_start=train_end,
            test_end=train_end + test_size,
        )
        train_start += step
