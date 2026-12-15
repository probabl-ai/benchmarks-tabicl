"""No-compute checks for the TabICL wrapper and the first-N column cap."""

import os

import numpy as np
from first_n_columns import ENV_VAR, FirstNColumns
from sklearn.base import clone
from tabicl import TabICLClassifier, TabICLRegressor
from tabicl_model import create_model


def check_factory():
    """Build and clone both pipelines without calling fit or predict."""
    for task, estimator_type in (
        ("classification", TabICLClassifier),
        ("regression", TabICLRegressor),
    ):
        model = create_model(task)
        steps = list(model.named_steps.items())
        names = [name for name, _ in steps]
        assert names[:2] == ["first_n", "simpleimputer"], names
        assert len(steps) == 3, names
        assert isinstance(steps[0][1], FirstNColumns), type(steps[0][1])
        assert isinstance(steps[-1][1], estimator_type), type(steps[-1][1])
        clone(model)
        assert callable(model.fit) and callable(model.predict)
        print(f"{task}: {names} -> {type(steps[-1][1]).__name__}")


def check_cap():
    """Check the first-N slice on a synthetic array with the cap set and unset."""
    matrix = np.arange(80, dtype=float).reshape(10, 8)
    os.environ.pop(ENV_VAR, None)
    assert FirstNColumns().transform(matrix).shape == (10, 8)
    os.environ[ENV_VAR] = "5"
    try:
        capped = FirstNColumns().fit_transform(matrix)
    finally:
        os.environ.pop(ENV_VAR, None)
    assert capped.shape == (10, 5)
    assert np.array_equal(capped, matrix[:, :5])
    print("cap: unset leaves the 10x8 matrix untouched")
    print("cap: set to 5 keeps the first 5 columns")


def main():
    """Run the wrapper and cap checks."""
    check_factory()
    check_cap()
    print("contract checks passed")


if __name__ == "__main__":
    main()
