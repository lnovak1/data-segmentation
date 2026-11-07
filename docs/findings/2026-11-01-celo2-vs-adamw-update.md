# Celo2 vs AdamW: what each update does (2026-11-01)

From reading `optim.py`, `celo2_optax.py` (the installed official code) and optax's `adamw` and
`scale_by_adam`. The numbers come from `analysis/step_size.py`, run on CPU with one toy kernel of shape
(3, 3, 64, 128) for 50 steps. They describe the update rules, not a training run on this model.

## Same chain, different first block

| | AdamW arm | Celo2 arm, ≥ 2-D parameters | Celo2 arm, 1-D parameters |
|---|---|---|---|
| Direction | `scale_by_adam(0.9, 0.999)` | `scale_by_celo2(theta, orthogonalize=True)` | `scale_by_adam(0.9, 0.95)` |
| Weight decay | `add_decayed_weights(0.1)` | same | same |
| Learning rate | `schedule` | same | `mult_1d × schedule` (`mult_1d` = 1.0) |

So on kernels the arms differ only in the first block, and every update is
−lr(t) · (direction + wd · parameter).

## Same nominal lr is not the same step

Celo2 divides its output by its RMS over each kernel tap's (in, out) matrix (`normalize_output`), so its
direction always has RMS 1. Adam's is m / √v, which depends on how consistent the gradients are. RMS of
the last direction:

| Gradients | Celo2 | Adam |
|---|---|---|
| Pure noise, scale 1 | 1.0000 | 0.2308 |
| Pure noise, scale 1e-3 | 1.0000 | 0.2308 |
| Pure noise, scale 1e-6 | 1.0000 | 0.2285 |
| Constant | 1.0000 | 1.0000 |
| Zero | 1.0000 | 0.0000 |

- For the noise case Adam's value is about √((1 − b1) / (1 + b1)) = 0.229, the noise left after
  averaging. Celo2 is about 4.3 times larger there at the same lr.
- Both ignore the overall gradient scale. Only Celo2 also ignores gradient consistency, so the schedule
  alone sets its step size.
- With zero gradients Adam stops, but Celo2 still moves at full lr, because the network also sees the
  parameter and its output is then normalised.
- Consequence: compare the arms at each one's best lr. A shared lr of 1e-4 does not give them equal
  step sizes. `config.cfg` already plans a separate lr list for each arm.

## Other differences in the code

- **Inputs.** Adam uses g only and discards the parameters. Celo2 builds 30 features per element: g,
  clipped g, the parameter, three momenta (0.9, 0.99, 0.999), one RMS (0.95), ratios of those, and
  AdaFactor row and column statistics at three decays.
- **Network.** 30 → 8 → 8 → 3 with ReLU, 347 learned weights, the same weights for every element.
- **Unused outputs.** Only output 0 is used. Output 1 is the magnitude, but `exp_mult = 0.0` makes its
  multiplier exactly 1. Output 2 is never read.
- **Orthogonalisation.** Five Newton–Schulz iterations on each tap's (in, out) matrix, per tap. Adam
  treats elements independently.
- **Bias correction.** Adam corrects its moments. Celo2 has `bias_correction=False`, so its statistics
  start low. The learning-rate warm-up covers those steps.
- **Clipping.** Celo2 clips gradients to ±1000 before anything else. Adam does not clip.

## The factored statistics do not always use (in, out)

Normalisation and orthogonalisation use the last two axes, but `factored_dims` picks the two *largest*
axes. On this model's kernels:

| Kernel | Shape | Factored axes |
|---|---|---|
| Stem | (7, 7, 3, 64) | (1, 3): kernel width × out |
| Convs | (3, 3, 64, 128) | (2, 3): in × out |
| 1×1 shortcuts | (1, 1, 64, 128) | (2, 3): in × out |
| Head | (3, 3, 16, 1) | (1, 2): kernel width × in |

So the statement in `optim.py` and `model.py` that Celo2 acts on each tap's in×out matrix holds for
those two operations, but not for the AdaFactor features on the stem and the head. This is upstream
behaviour. Its effect on results has not been measured.

## Standalone copies for reading

`celo2_garden/adamw_standalone.py` and `celo2_garden/celo2_standalone.py` hold each arm in one file. They
import only JAX, NumPy and the standard library, with no optax, Haiku, Flax, `celo2_optax` or weight file:
the 347 weights of `theta.state` are written into the Celo2 file (a sidecar `.state` or `.npz` would be
git-ignored). The Celo2 file keeps the MIT and Apache notices of the official code. The study still trains
through `optim.py`; these copies are for reading and teaching. Their training run, with dropout and early
stopping, was added on 2026-11-02 and is described in `2026-11-02-standalone-review.md`.

How closely they match the real arms, on one tree of this model's kinds of parameter, for 40 steps with
the same gradients for both, including one step past Celo2's ±1000 clip:

| Comparison | AdamW | Celo2 |
|---|---|---|
| float64, sharing the real schedule (`analysis/standalone_float64.py`) | 3.3e-16 | 4.7e-16 |
| float32, each with its own schedule (largest difference in a parameter) | 4.0e-7 | 2.5e-7 |

- The float64 row shows the algorithms are the same. The float32 gap is the size rounding should give, but
  its exact source was not found: bias-correction rounding (measured equal) and the order of the schedule's
  operations (reordering changed nothing) were both ruled out.
- `tests/test_standalone.py` therefore allows 1e-6 in float32. At that tolerance it caught all 17
  deliberate breaks tried on the copies, such as a wrong decay, no clip, one Newton–Schulz step fewer,
  swapped inputs and factored axes taken from the last two axes. Unchanged copies passed.
- The schedules agree within 1e-8 at `lr` 1e-2 over 2000 steps, including a 100-step warm-up. The 40-step
  run above has only a 2-step warm-up.
- This compares single-precision behaviour on CPU without `jit`. The real U-Net and GPU were not used.
