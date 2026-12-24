"""Static checks for the ``memory_profile`` solver parameter.

Only the solver class attributes and the consolidation column lists are read;
no estimator is constructed and no tabicl model or device runs.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import consolidate_result_csv as consolidation  # noqa: E402
from benchmark_utils.base_solver import BaseTabICLSolver  # noqa: E402


def test_memory_profile_is_in_the_solver_grid_with_the_library_default():
    """The grid carries the single library-default value."""
    assert BaseTabICLSolver.parameters["memory_profile"] == ["normal"]


def test_consolidation_carries_memory_profile_from_the_solver_parameter():
    """The parquet column maps to a consolidated column in the grouping key."""
    assert consolidation.MEMORY_PROFILE == "memory_profile"
    assert consolidation.MEMORY_PROFILE in consolidation.SOLVER_PARAM_COLUMNS
    assert (
        consolidation.PARQUET_TABLE_DISPLAY_MAPPING["p_solver_memory_profile"]
        == consolidation.MEMORY_PROFILE
    )
