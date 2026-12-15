"""TabICL estimators for the TabBench-Bio ``create_model`` interface."""

from first_n_columns import FirstNColumns
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from tabicl import TabICLClassifier, TabICLRegressor


def create_model(task):
    """Return a fresh TabICL pipeline for a task.

    Parameters
    ----------
    task : str
        ``"classification"`` or ``"regression"``.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A pipeline of ``FirstNColumns``, a median imputer and the TabICL
        estimator for the task. The estimator is constructed with no
        arguments, so every setting stays at the library default. The column
        cap is the only intervention, and it leaves the features untouched
        unless ``TABICL_FIRST_N_COLUMNS`` is set.
    """
    if task == "classification":
        estimator = TabICLClassifier()
    elif task == "regression":
        estimator = TabICLRegressor()
    else:
        raise ValueError(f"Unsupported task: {task}")
    return make_pipeline(
        FirstNColumns(),
        SimpleImputer(strategy="median", keep_empty_features=True),
        estimator,
    )
