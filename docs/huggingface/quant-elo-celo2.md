---
license: <<license>>
library_name: optax
tags:
  - optimizer
  - learned-optimizer
  - meta-learning
  - quantum-machine-learning
  - jax
---

# Quant-ELO-Celo2

The meta-trained weights of **Quant-ELO-Celo2**, a learned optimizer built for the study
[Learned optimizers against AdamW: a reproducible segmentation study](https://github.com/lnovak1/data-segmentation).
It is ELO-Celo2 ([Huang *et al.*, 2026](https://arxiv.org/abs/2607.06772), weights at
[DiamondXL/elo-celo2](https://huggingface.co/DiamondXL/elo-celo2)) with the second hidden layer of its update
network replaced by a simulated four-qubit circuit. This repository holds the weights the study ran and the full
record of their meta-training.

## The network

ELO-Celo2's update network maps 30 features of each parameter entry to an update direction: a first layer
(30 → 8, ReLU), a second layer (8 → 8, ReLU, 72 values) and an output layer (8 → 3). In Quant-ELO-Celo2 the
second layer is a circuit on four qubits with **72 trainable values**, so the network keeps its **347** values:

- three re-uploading rounds; each round has two blocks, block A encoding h₀…h₃ and block B h₄…h₇, one input per
  qubit;
- a block applies R_Y(aⱼ) with aⱼ = π tanh(sⱼ hⱼ + cⱼ) (trainable scale sⱼ and offset cⱼ), then R_Y(θⱼ) with a
  trainable angle θⱼ, then a ring of CNOT gates (0→1, 1→2, 2→3, 3→0);
- the layer outputs the eight expectation values ⟨Z_q⟩ and ⟨Z_q Z_q+1⟩, computed exactly (no sampling).

The circuit is simulated by the study's own code (`src/quantlo/`), checked against PennyLane in its tests. The
recipe around the network is ELO-Celo2's, unchanged.

## Meta-training

- **Code:** the ELO authors' code, [github.com/xiaol827/ELO](https://github.com/xiaol827/ELO) at commit
  `f6744c9`, with the command of its README and the network replaced (`metatrain/run_quant.sh` of the study's
  repository).
- **Tasks:** the four meta-training tasks of ELO-Celo2: small MLP classifiers on MNIST, Fashion-MNIST, CIFAR-10
  and SVHN at 8 × 8 pixels.
- **Run:** 100,000 outer steps from a random initialization, seed 0, one run, on an NVIDIA RTX 5070, in 11.6
  hours (2026-11-17), with no non-finite loss. Checkpoints were kept at outer step 2 and every 500 steps.
- **`theta.msgpack`:** the mean of the six checkpoints of outer steps 97,500 to 100,000. These are the weights
  the study ran.

## Results

**On the meta-training tasks** (the ELO package's benchmark mode: each task trained for 2,000 steps, three
seeds), the mean test accuracy over the four tasks was 0.7031 with `theta.msgpack`, 0.7022 with the last
checkpoint, 0.6947 with the published ELO-Celo2 weights and 0.1659 with the random initialization.

**On COCO 2017 person segmentation** (a ResNet18-UNet fine-tuned for 12,500 steps, five folds, test set of
5,000 images scored once), the test micro Dice was 0.8668 ± 0.0025 (mean ± SD of five models). The comparison
fixed before its runs, Quant-ELO-Celo2 − ELO-Celo2 paired by fold, was −0.0044 with a 95% interval of
[−0.0071, −0.0016]: no gain over the published ELO-Celo2. The network was meta-trained once, so this result
does not separate the circuit from the meta-training run.

On the same GPU, one update of the 14.3 million parameters took 245.4 ms, against 91.0 ms for ELO-Celo2. The
circuit is simulated; nothing here was run on quantum hardware.

## Use

With the study's repository installed (`uv sync`):

```python
import optax
from segstudy.optim.quant_elo_celo2 import build_quant_elo_celo2, load_quant_theta

theta = load_quant_theta("theta.msgpack", "5df17eb2397e827cf608c035b5ca3f39aec1e703a7f18d455fada2bd191b28d6")
tx = build_quant_elo_celo2(
    theta, optax.constant_schedule(1e-5), weight_decay=0.1, mult_1d=20.0, clip_norm=1.0, bias_correction=True
)
```

The study used a peak learning rate of 1e-5 with a linear warm-up and a cosine decay.

## Files

<<files>>

- `theta.msgpack`: the weights the study ran (Flax msgpack).
- `quant_elo_celo2_metatraining_2026-11-17.tar.gz`: the 201 kept checkpoints, the final trainer state, the
  averaged and last weights, the run log and the versions of every package. It also holds
  `elo_celo2_published.pickle`, the published ELO-Celo2 weights converted for the evaluation (Apache-2.0,
  [DiamondXL/elo-celo2](https://huggingface.co/DiamondXL/elo-celo2)).
- `quant_elo_celo2_metrics.jsonl.gz`: every logged quantity of every outer step.
- `quant_elo_celo2_eval_2026-11-17.tar.gz`: the 36 evaluation runs on the meta-training tasks, their summary and
  the cross-check of the weights between the meta-training and the study's environments.
- `quant_elo_celo2_eval_floor_2026-11-19.tar.gz`: the 12 evaluation runs of the random initialization.
- `SHA256SUMS`: the hashes of every file.

Check a download with `sha256sum -c SHA256SUMS`.

## Citation

Please credit this work as follows (the article of the study is in preparation; until it is published, cite
this repository):

```bibtex
@misc{novak2026quantelocelo2,
  author       = {Leonardo Novak},
  title        = {{Quant-ELO-Celo2}: meta-trained weights of a learned optimizer with a simulated quantum layer},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/<<account>>/quant-elo-celo2}},
  note         = {Study: \url{https://github.com/lnovak1/data-segmentation}}
}
```

## Licence

<<license_text>> The ELO-Celo2 weights inside the meta-training archive keep their own licence
(Apache-2.0, from [DiamondXL/elo-celo2](https://huggingface.co/DiamondXL/elo-celo2)).
