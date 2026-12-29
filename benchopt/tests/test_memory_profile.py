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


def test_consolidation_maps_the_row_batch_observations_to_their_columns():
    """Both row-batch observations map to unaveraged display columns."""
    mapping = consolidation.PARQUET_TABLE_DISPLAY_MAPPING
    assert (
        mapping["objective_fit_nb_row_batches_tf_col"]
        == consolidation.FIT_NB_ROW_BATCHES_TF_COL
        == "Nb row batches fit tf_col"
    )
    assert (
        mapping["objective_predict_nb_row_batches_tf_col"]
        == consolidation.PREDICT_NB_ROW_BATCHES_TF_COL
        == "Nb row batches predict tf_col"
    )
    for column in (
        consolidation.FIT_NB_ROW_BATCHES_TF_COL,
        consolidation.PREDICT_NB_ROW_BATCHES_TF_COL,
    ):
        assert column in consolidation.TABLE_DISPLAY_ORDER
        assert column not in consolidation.NUMERIC_METRIC_COLUMNS
        assert column not in consolidation.SOLVER_PARAM_COLUMNS
        assert column not in consolidation.BENCHMARK_DEFINING_COLUMNS
