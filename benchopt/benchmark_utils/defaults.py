"""Guards against silent changes of TabICL estimator defaults.

The solver ``parameters`` grid in ``benchmark_utils/base_solver.py`` mirrors
TabICL's library defaults, either as the only grid point or as one point of a
sweep. The helpers here compare each such entry against the estimator's own
signature at import time. If TabICL ships a new default, importing a solver
raises ``RuntimeError`` so the grid gets updated on purpose.
"""

import inspect

# Devices the benchmark sweeps over. ``device`` must always be explicit
# (never ``None``) so the selected accelerator is unambiguous in the results.
DEVICE_GRID = ["cpu", "cuda", "mps", "xpu"]

_GRID_LOCATION = "benchmark_utils/base_solver.py (BaseTabICLSolver.parameters)"


def is_device_available(device):
    """Check at runtime whether ``device`` is usable on this machine.

    Uses ``torch`` defensively (the benchmark runs on CPU-only machines too).
    """
    if device == "cpu":
        return True
    try:
        import torch
    except ImportError:  # pragma: no cover - torch-free env
        return False
    if device == "cuda":
        return bool(torch.cuda.is_available())
    if device == "mps":
        backends = getattr(torch.backends, "mps", None)
        return bool(backends is not None and backends.is_available())
    if device == "xpu":
        xpu = getattr(torch, "xpu", None)
        return bool(xpu is not None and xpu.is_available())
    return False


def check_estimator_default(estimator_cls, param_name, hardcoded):
    """Verify ``hardcoded`` equals the estimator's default for ``param_name``.

    Parameters
    ----------
    estimator_cls : type
        A TabICL estimator class (``TabICLClassifier`` or ``TabICLRegressor``).
    param_name : str
        Name of a constructor parameter of ``estimator_cls``.
    hardcoded : object
        The default value the solver grid pins for ``param_name``.

    Returns
    -------
    object
        The verified ``hardcoded`` value.

    Raises
    ------
    RuntimeError
        If the estimator's default differs from ``hardcoded``.
    """
    sig = inspect.signature(estimator_cls.__init__)
    actual = sig.parameters[param_name].default
    if actual != hardcoded:
        raise RuntimeError(
            f"Default `{param_name}` of {estimator_cls.__name__} changed: "
            f"the solver grid in {_GRID_LOCATION} expects {hardcoded!r}, "
            f"the estimator declares {actual!r}. Update the `{param_name}` "
            f"grid or the value it is verified against."
        )
    return hardcoded


def check_grid_contains_estimator_default(estimator_cls, param_name, grid):
    """Verify the estimator's default for ``param_name`` is a member of ``grid``.

    Parameters
    ----------
    estimator_cls : type
        A TabICL estimator class (``TabICLClassifier`` or ``TabICLRegressor``).
    param_name : str
        Name of a swept constructor parameter of ``estimator_cls``.
    grid : iterable
        The values the solver grid sweeps for ``param_name``.

    Returns
    -------
    object
        The estimator's default value for ``param_name``.

    Raises
    ------
    RuntimeError
        If the estimator's default is absent from ``grid``.
    """
    sig = inspect.signature(estimator_cls.__init__)
    actual = sig.parameters[param_name].default
    if actual not in grid:
        raise RuntimeError(
            f"Default `{param_name}` of {estimator_cls.__name__} changed: "
            f"the solver grid in {_GRID_LOCATION} sweeps {list(grid)!r} and "
            f"must contain the estimator default, which is now {actual!r}. "
            f"Update the `{param_name}` grid."
        )
    return actual
