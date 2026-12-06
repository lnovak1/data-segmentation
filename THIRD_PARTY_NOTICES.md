# Third-party notices

The repository is licensed under CC BY 4.0 (`LICENSE`). The parts below come from other projects and keep their
own licences. Everything the study downloads at run time (Python packages, the Celo2 and ELO-Celo2 weights, the
ResNet18 encoder, COCO) is fetched from its source under that source's licence and is not part of this
repository.

## Celo2 (celo2_optax), MIT

From [github.com/amoudgl/celo2](https://github.com/amoudgl/celo2), pinned in `pyproject.toml`.

| File | What it takes |
|---|---|
| `src/quantlo/transformation.py` | the forward pass of `celo2_optax.Celo2Transformation`, with the second hidden layer replaced |
| `src/quantamp/transformation.py` | the same forward pass, with the second hidden layer replaced |
| `teaching/celo2_standalone.py` | a shortened rewrite of `celo2_optax.py`, with the Celo2 weights (its own header repeats this licence) |

```text
MIT License

Copyright (c) 2026 Abhinav Moudgil

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

As `celo2_optax` states, portions of its code are adapted from Google's learned_optimization repository
([github.com/google/learned_optimization](https://github.com/google/learned_optimization)), licensed under the
Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).

## ELO, Apache-2.0

From [github.com/xiaol827/ELO](https://github.com/xiaol827/ELO) at commit `f6744c9`, licensed under the Apache
License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). `metatrain/quant_lopt.py` and
`experiments/quant_amp/metatrain/amp_lopt.py` subclass its `ELO_Celo2LOpt` and replace its update network;
`metatrain/setup.sh` follows the install script of its README. The ELO code itself is not copied here: the
meta-training scripts check it out at that commit.

## segmentation_models.pytorch, MIT

`src/segstudy/model.py` reimplements in Flax the U-Net of
[segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.6.0 (MIT,
Copyright (c) 2019, Pavel Iakubovskii), so that the parity tests can compare the two.
