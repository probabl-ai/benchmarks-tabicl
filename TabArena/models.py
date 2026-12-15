"""The TabICL entries our runs drive, defined against the harness checkout.

The published TabICL entries already run their frozen default configuration, so
reproduction is a run rather than a new experiment. Each class here subclasses the
harness's model and only renames it: a run of ours therefore registers beside the
official leaderboard entry instead of colliding with it, and the leaderboard shows both.
"""

from __future__ import annotations

from tabarena.models.tabicl.hpo import get_gen_function
from tabarena.models.tabicl.model import TabICLModel, TabICLv2Model


class TabICLv2Repro(TabICLv2Model):
    """TabICLv2 at its frozen default config, under a name of our own.

    ``ag_key`` and ``ag_name`` carry the ``Repro`` suffix so a run registers as a new
    method next to ``TabICLv2`` on the leaderboard; the model definition, the checkpoint
    and the default hyperparameters are the harness's own.
    """

    ag_key = "TA-TABICLv2-REPRO"
    ag_name = "TabICLv2Repro"


class TabICLGPURepro(TabICLModel):
    """TabICL v1 (the classification-only entry) at its frozen default config."""

    ag_key = "TA-TABICL-REPRO"
    ag_name = "TabICLGPURepro"


#: Variant names accepted by ``--variant``, mapped to the class each one drives.
VARIANTS = {
    "tabiclv2": TabICLv2Repro,
    "tabicl_gpu": TabICLGPURepro,
}


def variant_model_cls(variant: str) -> type:
    """Resolve a ``--variant`` value to its model class, rejecting unknown names."""
    try:
        return VARIANTS[variant]
    except KeyError:
        raise SystemExit(
            f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}"
        ) from None


def repro_experiments(variant: str) -> list:
    """Bagged experiments for one variant at its frozen default config.

    The harness's own recipe for reproducing a published entry: the model's search space
    generator with ``num_random_configs=0`` so the default config is the only one, and
    in-process fold fitting so a run needs no Ray workers.
    """
    model_cls = variant_model_cls(variant)
    return get_gen_function(model_cls).generate_all_bag_experiments(
        num_random_configs=0,
        fold_fitting_strategy="sequential_local",
    )
