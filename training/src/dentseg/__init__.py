"""dentseg — caries segmentation study on CariesXrays panoramic X-rays.

The package compares three ways of training the same UNet-ResNet18 segmenter:

* AdamW (``dentseg.optimizers.adamw``), the classical baseline;
* Celo2 (``dentseg.optimizers.celo2``), a learned optimizer (Moudgil et al., ICLR 2026)
  used with its official pretrained weights;
* Celo2 followed by a small pre-trained gate — a 2/3-qubit variational circuit or a
  parameter-matched classical MLP (``dentseg.gates``).

Data preparation lives in ``dentseg.data``. Design documents:
``docs/superpowers/specs/2026-10-11-celo2-vs-adamw-training-design.md`` and
``docs/superpowers/specs/2026-10-17-quantum-gated-celo2-design.md``.
"""
