---
license: <<license>>
library_name: optax
tags:
  - optimizer
  - learned-optimizer
  - meta-learning
  - quantum-machine-learning
  - pennylane
  - jax
---

# Quant-Amp-ELO-Celo2

The meta-trained weights of **Quant-Amp-ELO-Celo2**, a learned optimizer built for the study
[Learned optimizers against AdamW: a reproducible segmentation study](https://github.com/lnovak1/data-segmentation).
It is ELO-Celo2 ([Huang *et al.*, 2026](https://arxiv.org/abs/2607.06772), weights at
[DiamondXL/elo-celo2](https://huggingface.co/DiamondXL/elo-celo2)) with the second hidden layer of its update
network replaced by a four-qubit circuit that loads its inputs as amplitudes, defined and executed by
[PennyLane](https://pennylane.ai). This repository holds the weights the study ran and the full record of their
meta-training.

## The network

ELO-Celo2's update network maps 30 features of each parameter entry to an update direction: a first layer
(30 → 8, ReLU), a second layer (8 → 8, ReLU, 72 values) and an output layer (8 → 3). In Quant-Amp-ELO-Celo2 the
second layer is a circuit with **4 trainable values**, so the network has **279** values:

- the eight inputs h₀…h₇ and a constant 1, padded with zeros to 16 entries, form a vector v that is loaded as the
  state v / ‖v‖ of four qubits (the constant makes h = 0 a valid state);
- a Hadamard gate and a rotation R_Y(θ_q) with a trainable angle act on each qubit, then a ring of CNOT gates
  (0→1, 1→2, 2→3, 3→0);
- the layer outputs the eight expectation values ⟨Z_q⟩ and ⟨Z_q Z_q+1⟩, computed exactly (no sampling).

```
0: ─╭|Ψ⟩──H──RY(θ0)─╭●───────╭X─┤ <Z0> <Z0Z1>
1: ─├|Ψ⟩──H──RY(θ1)─╰X─╭●────│──┤ <Z1> <Z1Z2>
2: ─├|Ψ⟩──H──RY(θ2)────╰X─╭●─│──┤ <Z2> <Z2Z3>
3: ─╰|Ψ⟩──H──RY(θ3)───────╰X─╰●─┤ <Z3> <Z3Z0>
```

The circuit is a PennyLane 0.45.1 QNode on `default.qubit` with the JAX interface (`src/quantamp/` of the
study's repository). The recipe around the network is ELO-Celo2's, unchanged.

## Meta-training

- **Code:** the ELO authors' code, [github.com/xiaol827/ELO](https://github.com/xiaol827/ELO) at commit
  `f6744c9`, with the command used for Quant-ELO-Celo2 and the network replaced
  (`experiments/quant_amp/metatrain/run_amp.sh` of the study's repository). A later commit of that code
  (`5af631c`) changes the gradient estimator when an inner task restarts; it was not used.
- **Tasks:** the four meta-training tasks of ELO-Celo2: small MLP classifiers on MNIST, Fashion-MNIST, CIFAR-10
  and SVHN at 8 × 8 pixels.
- **Run:** 100,000 outer steps from a random initialization, seed 0, one run, on an NVIDIA RTX 5070, in 14.4
  hours (2026-12-01 to 2026-12-02), with no non-finite loss. Checkpoints were kept at outer step 2 and every 500
  steps.
- **`theta.msgpack`:** the mean of the six checkpoints of outer steps 97,500 to 100,000. These are the weights
  the study ran.

## Results

**On the meta-training tasks** (the ELO package's benchmark mode: each task trained for 2,000 steps, three
seeds), the mean test accuracy over the four tasks was 0.6924 with `theta.msgpack`, 0.6945 with the last
checkpoint and 0.4922 with the random initialization. With the same seeds, Quant-ELO-Celo2 had scored 0.7031 and
the published ELO-Celo2 weights 0.6947.

**On COCO 2017 person segmentation** (a ResNet18-UNet fine-tuned for 12,500 steps, five folds, test set of
5,000 images scored once), the test micro Dice was 0.8671 ± 0.0024 (mean ± SD of five models). The comparison
fixed before its runs, Quant-Amp-ELO-Celo2 − ELO-Celo2 paired by fold, was −0.0040 with a 95% interval of
[−0.0064, −0.0017]: no gain over the published ELO-Celo2. The network was meta-trained once, so this result
does not separate the circuit from the meta-training run.

On the same GPU, a training step of the segmentation network took 993 ms (median), against 794 ms with
ELO-Celo2. The circuit is simulated; nothing here was run on quantum hardware.

## Use

With the study's repository installed (`uv sync`):

```python
import optax
from segstudy.optim.quant_amp_elo_celo2 import build_quant_amp_elo_celo2, load_quant_amp_theta

theta = load_quant_amp_theta("theta.msgpack", "bb0d80bb435a161e594701481d814df8dcbfef619690def39d3cf796e36d55f2")
tx = build_quant_amp_elo_celo2(
    theta, optax.constant_schedule(1e-5), weight_decay=0.1, mult_1d=20.0, clip_norm=1.0, bias_correction=True
)
```

The study used a peak learning rate of 1e-5 with a linear warm-up and a cosine decay.

## Files

<<files>>

- `theta.msgpack`: the weights the study ran (Flax msgpack).
- `quant_amp_elo_celo2_metatraining_2026-12-02.tar.gz`: the 201 kept checkpoints, the final trainer state, the
  weights, the run log and the versions of every package.
- `quant_amp_elo_celo2_weights_2026-12-02.tar.gz`: the averaged, last and untrained weights as the package
  writes them (pickle).
- `quant_amp_elo_celo2_metrics.jsonl.gz`: every logged quantity of every outer step.
- `quant_amp_elo_celo2_eval_2026-12-02.tar.gz`: the 36 evaluation runs on the meta-training tasks.
- `quant_amp_elo_celo2_crosscheck_2026-12-02.tar.gz`: the cross-check of the layer between the meta-training and
  the study's environments.
- `SHA256SUMS`: the hashes of every file.

Check a download with `sha256sum -c SHA256SUMS`.

## Citation

Please credit this work as follows (the article of the study is in preparation; until it is published, cite
this repository):

```bibtex
@misc{novak2026quantampelocelo2,
  author       = {Leonardo Novak},
  title        = {{Quant-Amp-ELO-Celo2}: meta-trained weights of a learned optimizer with an amplitude-loading quantum layer},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/<<account>>/quant-amp-elo-celo2}},
  note         = {Study: \url{https://github.com/lnovak1/data-segmentation}}
}
```

## Licence

<<license_text>>
