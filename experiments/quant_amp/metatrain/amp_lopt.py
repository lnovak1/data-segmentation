"""``Quant_Amp_ELO_Celo2LOpt``: the ELO authors' learned optimizer with the amplitude update network.

Runs inside this test's meta-training environment (see ``../README.md``), never in the study's.

``ELO_Celo2LOpt`` (``src/learned_optimizers/elo_celo2.py`` of the ELO repository) builds its network in three
places, always as ``Celo2Transformation(**self._celo2_config())``. This subclass replaces it there by
``quantamp.transformation.AmpCelo2Transformation`` and changes nothing else, exactly as the study's
``metatrain/quant_lopt.py`` does for Quant-ELO-Celo2.
"""

from __future__ import annotations

import pickle

from learned_optimizers.elo_celo2 import ELO_Celo2LOpt

from quantamp.checkpoint import check_theta
from quantamp.transformation import AmpCelo2Transformation

NAME = "Quant_Amp_ELO_Celo2LOpt"


class Quant_Amp_ELO_Celo2LOpt(ELO_Celo2LOpt):  # noqa: N801  (the ELO repository's naming: <method>_<network>LOpt)
    """``ELO_Celo2LOpt`` with ``AmpCelo2Transformation`` as its update network."""

    def _network(self) -> AmpCelo2Transformation:
        return AmpCelo2Transformation(**self._celo2_config())

    def init(self, key):
        """Initial weights: 279 values, 4 of them the circuit's angles (``q_theta``)."""
        return self._network().init_meta_params(key)

    def load_meta_params(self, path):
        """Weights from one of ELO's ``.pickle`` checkpoints or a pickle written by ``export_theta.py``."""
        with open(path, "rb") as f:
            theta = pickle.load(f)
        check_theta(theta, str(path))
        return theta

    def opt_fn(self, theta, is_training=False):
        """The parent's optimizer, with the network it applies replaced by the amplitude one."""
        optimizer = super().opt_fn(theta, is_training)
        if not hasattr(optimizer, "_transformation"):
            raise RuntimeError("ELO_Celo2LOpt's optimizer no longer keeps its network in `_transformation`")
        optimizer._transformation = self._network()
        return optimizer
