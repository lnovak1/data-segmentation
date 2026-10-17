# training — the optimizer study

Python package `dentseg`: CariesXrays data preparation, the UNet-ResNet18 segmenter, the
optimizers under study (AdamW, Celo2, quantum-gated Celo2), training, evaluation and the
article's tables and figures.

```bash
python3 -m venv training/.venv
training/.venv/bin/pip install -e "training[dev]"
training/.venv/bin/pytest training/tests -q
```

Run every command from the repository root. Design: `docs/superpowers/specs/` (local).
