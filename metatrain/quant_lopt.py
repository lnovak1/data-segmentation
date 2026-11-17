"""``Quant_ELO_Celo2LOpt``: the ELO authors' learned optimizer with the quantum update network.

Runs inside the ELO authors' meta-training environment (see ``README.md``), never in the study's.

``ELO_Celo2LOpt`` (``src/learned_optimizers/elo_celo2.py`` of the ELO repository) is everything the ELO method
needs around Celo2's update network: the accumulators, the AdamW rule for 1-D parameters, the Muon expert that
supervises the first part of meta-training, the learning-rate schedule. It builds the network in three places,
always as ``Celo2Transformation(**self._celo2_config())``:

* ``init``              creates the network's initial weights (what meta-training optimises);
* ``opt_fn``            builds the optimizer that applies the network inside an inner training problem;
* ``load_meta_params``  reads weights back from a file.

This subclass replaces the network in those three places by ``quantlo.transformation.QuantCelo2Transformation``
(the same network with its second hidden layer replaced by the 4-qubit circuit) and changes nothing else.
The ELO checkout is not edited: ``main_quant.py`` makes the class known to it under its name.
"""

from __future__ import annotations

import pickle

from learned_optimizers.elo_celo2 import ELO_Celo2LOpt

from quantlo.checkpoint import load_theta
from quantlo.transformation import QuantCelo2Transformation

NAME = "Quant_ELO_Celo2LOpt"


class Quant_ELO_Celo2LOpt(ELO_Celo2LOpt):  # noqa: N801  (the ELO repository's naming: <method>_<network>LOpt)
    """``ELO_Celo2LOpt`` with ``QuantCelo2Transformation`` as its update network."""

    def _network(self) -> QuantCelo2Transformation:
        return QuantCelo2Transformation(**self._celo2_config())

    def init(self, key):
        """Initial weights: 347 values, 72 of them the circuit's (``q_scale``, ``q_offset``, ``q_theta``)."""
        return self._network().init_meta_params(key)

    def load_meta_params(self, path):
        """Weights from one of ELO's ``.pickle`` checkpoints or from a ``quantlo.checkpoint`` weight file."""
        if str(path).endswith(".pickle"):
            with open(path, "rb") as f:
                return pickle.load(f)
        return load_theta(path)

    def opt_fn(self, theta, is_training=False):
        """The parent's optimizer, with the network it applies replaced by the quantum one.

        The parent's optimizer keeps its network in ``_transformation`` and reads three things from it: the
        accumulators (``accumulators_for_decays``), the ``bias_correction`` flag and the forward pass
        (``ff_mod.apply``). ``QuantCelo2Transformation`` inherits the first two unchanged.
        """
        optimizer = super().opt_fn(theta, is_training)
        if not hasattr(optimizer, "_transformation"):
            raise RuntimeError("ELO_Celo2LOpt's optimizer no longer keeps its network in `_transformation`")
        optimizer._transformation = self._network()
        return optimizer
