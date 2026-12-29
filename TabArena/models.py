"""The TabICLv2 entry this folder benchmarks.

The model definition and the checkpoints come from the harness; this folder's entry sets
the low-memory configuration on every fit. The name is this folder's own, so a run lands
as its own leaderboard row beside the published `TabICLv2` entry.
"""

from __future__ import annotations

from copy import deepcopy

from autogluon.common.space import Categorical
from tabarena.models.tabicl import hpo
from tabarena.models.tabicl.model import TabICLv2Model
from tabarena.utils.config_utils import ConfigGenerator

#: The estimator parameters a run of this folder's entry sets on every fit: one ensemble
#: member or table per forward call, the low-memory profile, and its 2 GB memory budget.
LOW_MEMORY_CONFIG = {
    "batch_size": 1,
    "memory_profile": "low",
    "memory_budget_mb": 2048,
}


class TabICLv2Bench(TabICLv2Model):
    """TabICLv2 under this folder's name, with the low-memory configuration."""

    ag_key = "TA-TABICLv2-BENCH"
    ag_name = "TabICLv2Bench"


def config_generator() -> ConfigGenerator:
    """Return the entry the bundle takes: the low-memory configuration only, no HPO."""
    search_space = deepcopy(hpo.base_search_space)
    search_space["checkpoint_version"] = Categorical(
        *TabICLv2Bench.checkpoint_search_space(),
    )
    return ConfigGenerator(
        model_cls=TabICLv2Bench,
        manual_configs=[dict(LOW_MEMORY_CONFIG)],
        search_space=search_space,
    )
