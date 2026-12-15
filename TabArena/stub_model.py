"""Deterministic stand-in model that proves the TabArena wiring without TabICL.

``TabICLStub`` is an AutoGluon model, like every TabArena entry, so it travels the same
route as the real ones: the experiment bundle generates a bagged experiment from it, the
runner fits it per fold, the raw ``results.pkl`` files land on disk, the end-to-end
pipeline turns them into results, and the arena context scores them. Its predictions are
class-conditional feature means with a nearest-mean-probability rule: deterministic,
cheap on a CPU, and meaningless as a benchmark score.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from autogluon.core.models import AbstractModel

if TYPE_CHECKING:
    import pandas as pd
    from tabarena.utils.config_utils import ConfigGenerator

#: Printed with every stub score so no reader mistakes it for a benchmark result.
STUB_LABEL = "stub (wiring proof only)"


class TabICLStub(AbstractModel):
    """Class-conditional feature means, deterministic, CPU-only, no learned weights.

    ``fit`` records the per-class feature mean in the model's own preprocessed frame and
    ``predict_proba`` turns the negative squared distance to each mean into a softmax.
    A regression task predicts the mean of the training target.
    """

    ag_key = "TA-TABICL-STUB"
    ag_name = "TabICLStub"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._feature_generator = None

    def _preprocess(
        self, X: pd.DataFrame, is_train: bool = False, **kwargs
    ) -> np.ndarray:
        """Label-encode categoricals, fill missing values with zeros, return float64."""
        from autogluon.features import LabelEncoderFeatureGenerator

        X = super()._preprocess(X, **kwargs)
        if is_train:
            self._feature_generator = LabelEncoderFeatureGenerator(verbosity=0)
            self._feature_generator.fit(X=X)
        if self._feature_generator is not None and self._feature_generator.features_in:
            X = X.copy()
            X[self._feature_generator.features_in] = self._feature_generator.transform(
                X=X
            )
        return X.fillna(0).to_numpy(dtype=np.float64)

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ) -> None:
        """Store the per-class means, or the target mean for a regression task."""
        X_arr = self.preprocess(X, y=y, is_train=True)
        y_arr = np.asarray(y)
        if self.problem_type == "regression":
            self._target_mean = float(y_arr.mean())
            self._class_means = None
            return
        self._target_mean = None
        self._classes = np.unique(y_arr)
        self._class_means = np.vstack(
            [X_arr[y_arr == cls].mean(axis=0) for cls in self._classes]
        )

    def _probabilities(self, X_arr: np.ndarray) -> np.ndarray:
        """Softmax over the negative squared distance to each class mean."""
        diff = X_arr[:, None, :] - self._class_means[None, :, :]
        sq_distance = np.einsum("ncf,ncf->nc", diff, diff)
        scaled = -sq_distance / max(X_arr.shape[1], 1)
        scaled -= scaled.max(axis=1, keepdims=True)
        weights = np.exp(scaled)
        return weights / weights.sum(axis=1, keepdims=True)

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """Return the probabilities in the shape AutoGluon's contract expects.

        AutoGluon's ``AbstractModel`` contract gives a one-dimensional array of positive
        class probabilities for a binary problem and a two-dimensional one for a
        multiclass problem, and the bagged ensemble's out-of-fold accumulator is sized
        from that shape.
        """
        X_arr = self.preprocess(X, **kwargs)
        probabilities = self._probabilities(X_arr)
        if self.problem_type == "binary":
            return probabilities[:, -1]
        return probabilities

    def _predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """Return the most likely class, or the target mean for a regression task."""
        if self.problem_type == "regression":
            return np.full(len(X), self._target_mean, dtype=np.float64)
        X_arr = self.preprocess(X, **kwargs)
        return self._classes[np.argmax(self._probabilities(X_arr), axis=1)]

    def _set_default_params(self) -> None:
        """No hyperparameters: the stub has no knobs to tune."""

    def _get_default_auxiliary_params(self) -> dict:
        """Accept the dtypes the model-agnostic preprocessor produces."""
        default_auxiliary_params = super()._get_default_auxiliary_params()
        default_auxiliary_params.update(
            {"valid_raw_types": ["int", "float", "category"]}
        )
        return default_auxiliary_params

    @classmethod
    def supported_problem_types(cls) -> list[str]:
        """Declare the problem types the stub answers."""
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls) -> ConfigGenerator:
        """Return the default-config entry, as the registry models do."""
        from tabarena.utils.config_utils import ConfigGenerator

        return ConfigGenerator(model_cls=cls, manual_configs=[{}], search_space={})


def stub_experiments() -> list:
    """Bagged experiments for the stub, built the way the real variants build theirs.

    ``num_random_configs=0`` keeps the frozen default config, and in-process fold
    fitting keeps the wiring proof free of Ray workers.
    """
    from tabarena.utils.config_utils import generate_bag_experiments

    return generate_bag_experiments(
        model_cls=TabICLStub,
        configs=TabICLStub.config_generator().generate_all_configs_lst(
            num_random_configs=0
        ),
        name_suffix_from_ag_args=True,
        fold_fitting_strategy="sequential_local",
    )
