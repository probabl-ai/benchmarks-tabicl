"""Column cap applied at the head of the TabICL pipeline."""

import os

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

ENV_VAR = "TABICL_FIRST_N_COLUMNS"


def configured_limit():
    """Return the column limit from the environment, or ``None`` when uncapped.

    ``TABICL_FIRST_N_COLUMNS`` holds a positive integer number of leading
    columns to keep. An unset or empty variable leaves the feature matrix
    unchanged.
    """
    value = os.environ.get(ENV_VAR, "").strip()
    if not value:
        return None
    limit = int(value)
    if limit < 1:
        raise ValueError(f"{ENV_VAR} must be a positive integer, got {value!r}")
    return limit


class FirstNColumns(BaseEstimator, TransformerMixin):
    """Keep the first N columns of a feature matrix.

    The limit is read from ``TABICL_FIRST_N_COLUMNS`` when the transformer
    runs, so one launcher invocation configures and labels one run. When the
    variable is unset, the input passes through unchanged.
    """

    def fit(self, X, y=None):
        """Validate the environment limit and return the transformer."""
        configured_limit()
        return self

    def transform(self, X):
        """Return the first N columns of ``X``, or all columns when uncapped."""
        limit = configured_limit()
        X = np.asarray(X)
        return X if limit is None else X[:, :limit]
