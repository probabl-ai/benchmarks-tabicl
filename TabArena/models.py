"""The TabICLv2 entry this folder benchmarks.

The model definition, the checkpoints and the frozen default configuration come from
the harness. The name is this folder's own, so a run lands as its own leaderboard row
beside the published `TabICLv2` entry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tabarena.models.tabicl.hpo import get_gen_function
from tabarena.models.tabicl.model import TabICLv2Model

if TYPE_CHECKING:
    from tabarena.utils.config_utils import ConfigGenerator


class TabICLv2Bench(TabICLv2Model):
    """TabICLv2 at its frozen default configuration, under this folder's name."""

    ag_key = "TA-TABICLv2-BENCH"
    ag_name = "TabICLv2Bench"


def config_generator() -> ConfigGenerator:
    """Return the entry the bundle takes: the default configuration only, no HPO."""
    return get_gen_function(TabICLv2Bench)
