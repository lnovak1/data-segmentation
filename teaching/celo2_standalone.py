# This file is a shortened rewrite of celo2_optax.py from https://github.com/amoudgl/celo2, and it holds the
# weights of https://huggingface.co/amoudgl/celo2, both released under this licence:
#
# MIT License
#
# Copyright (c) 2026 Abhinav Moudgil
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Portions of that code are adapted from Google's learned_optimization repository
# (https://github.com/google/learned_optimization), which is licensed under the
# Apache License, Version 2.0. You may obtain a copy of the License at:
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Original copyright (c) 2021 Google LLC.
# Modifications copyright (c) 2025 Abhinav Moudgil.

"""Celo2 exactly as the study runs it, and a small training run around it, in one file that needs only JAX.

This file has two parts, and ``adamw_standalone.py`` has the same two:

* **The optimizer** takes the same steps as the ``celo2`` arm of ``optim.py``; ``tests/test_standalone.py`` checks
  that step by step. Start reading at ``update``, the last function of this part, and follow its calls.
* **The training run** is for teaching. Its code is the same in both files, so the optimizer is the only
  difference between them, and a test checks that too. It has dropout and early stopping, which the study does
  not use: the U-Net is trained by ``train.py``. Both live in the training run, and ``update`` knows nothing
  about them.

The 347 learned weights are at the end of this file.

Celo2 (Moudgil, Knyazev & Belilovsky, ICLR 2026) replaces Adam's formula for the direction with a small
neural network, trained beforehand on small image-classification tasks and then frozen. Only parameters with
≥ 2 dimensions use it; 1-D parameters use AdamW. For a parameter p whose last two axes form (a, b) matrices,
one step is:

1. ``update_statistics``: keep running averages of the gradient g. There are three of g (decays 0.9, 0.99,
   0.999), one of g² (0.95), and three AdaFactor pairs that average g² along each of p's two largest axes.
   Unlike Adam's they are not bias-corrected.
2. ``input_features``: build 30 inputs for every element, then scale each kind across its (a, b) matrix to
   RMS 1, so that the network never sees the overall size of g or p.
3. ``network``: run the same 30 → 8 → 8 → 3 network on every element. The first output is the direction.
4. ``orthogonalize``: push each (a, b) matrix of directions towards orthogonal rows, with Newton–Schulz.
5. ``rms_normalize``: scale each matrix to RMS exactly 1.
6. ``p ← p − lr(t) · (direction + wd·p)``, the same last line as AdamW.

Step 5 is the largest practical difference from Adam: however small or noisy g is, a matrix's elements move
by lr(t) in RMS, whereas Adam's move by between 0 and lr(t).

Compared with the official code this leaves out what the study never runs: its option switches, the branch
for parameters under 2 dimensions, and the network's second output, whose multiplier is exp(0 · output) = 1.
It also replaces Haiku with plain matrix products, and Flax with the weights below.

Run it, from playground/:

    python celo2_garden/celo2_standalone.py                 # early stopping on, dropout off
    python celo2_garden/celo2_standalone.py --dropout 0.2   # dropout on as well
    python celo2_garden/celo2_standalone.py --patience 0    # early stopping off
    python celo2_garden/celo2_standalone.py --help          # every setting
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

OPTIMIZER = "celo2"
LR = 0.003  # the default of --lr. Lower than AdamW's: at the same lr, Celo2 takes larger steps (see step 5)

# The study's settings (config.cfg).
WEIGHT_DECAY = 0.1
WARMUP_FRAC = 0.05
MULT_1D = 1.0  # the learning rate of 1-D parameters, relative to the schedule

# Celo2's settings: the weights were trained with these.
MOM_DECAYS = jnp.array([0.9, 0.99, 0.999])
RMS_DECAY = jnp.array(0.95)
FAC_DECAYS = jnp.array([0.9, 0.99, 0.999])
GRAD_CLIP = 1000.0
NS_COEFFS = (3.4445, -4.7750, 2.0315)
NS_ITERS = 5

# AdamW on 1-D parameters.
ADAM_B1 = 0.9
ADAM_B2 = 0.95
ADAM_EPS = 1e-8

# The small numbers in the code below (1e-30, 1e-9, 1e-8) keep divisions and roots away from zero, as in the
# official code.


def schedule(step, lr, total_steps):
    """0 → ``lr`` linearly over the warm-up, then a cosine down to 0 at ``total_steps``."""
    warmup_steps = round(WARMUP_FRAC * total_steps)
    decay_steps = total_steps - warmup_steps
    warmup = lr * step / warmup_steps
    decay_step = jnp.minimum(step - warmup_steps, decay_steps)
    decay = lr * (0.5 * (1 + jnp.cos(jnp.pi * decay_step / decay_steps)))
    return jnp.where(step < warmup_steps, warmup, decay)


def factored_axes(shape):
    """The axes of the two largest dimensions, smaller first. For (3, 3, 64, 128) that is (2, 3), the (in, out)
    axes, but for the stem (7, 7, 3, 64) it is (1, 3) and for the head (3, 3, 16, 1) it is (1, 2)."""
    order = np.argsort(shape)
    return int(order[-2]), int(order[-1])


def rms_normalize(x, axes):
    """``x`` scaled to RMS 1 over ``axes``."""
    return x * jax.lax.rsqrt(1e-9 + jnp.mean(jnp.square(x), axis=axes, keepdims=True))


def update_statistics(g, slot):
    """Step 1. ``m`` and ``v_*`` end in a decay axis of length 3, and ``rms`` in one of length 1."""
    second, largest = factored_axes(g.shape)
    g_sqr = g * g + 1e-30
    return {
        "m": MOM_DECAYS * slot["m"] + (1 - MOM_DECAYS) * g[..., None],
        "rms": RMS_DECAY * slot["rms"] + (1 - RMS_DECAY) * (g * g)[..., None],
        "v_row": FAC_DECAYS * slot["v_row"] + (1 - FAC_DECAYS) * jnp.mean(g_sqr, axis=largest)[..., None],
        "v_col": FAC_DECAYS * slot["v_col"] + (1 - FAC_DECAYS) * jnp.mean(g_sqr, axis=second)[..., None],
    }


def adafactor(x, v_row, v_col):
    """``x`` divided by AdaFactor's estimate of each element's size. Its last axis is the decay axis."""
    second, largest = factored_axes(x.shape[:-1])
    second_in_row = second - 1 if second > largest else second  # its place in v_row, which lacks ``largest``
    row_mean = jnp.mean(v_row, axis=second_in_row, keepdims=True)
    row_factor = jax.lax.rsqrt(jnp.maximum(v_row / (row_mean + 1e-9), 1e-9))
    col_factor = jax.lax.rsqrt(jnp.maximum(v_col, 1e-9))
    return x * jnp.expand_dims(row_factor, largest) * jnp.expand_dims(col_factor, second)


def input_features(p, g, slot):
    """Step 2, before scaling. The order matters: the i-th item goes through weight ``w0__i``."""
    second, largest = factored_axes(p.shape)
    m, rms, v_row, v_col = slot["m"], slot["rms"], slot["v_row"], slot["v_col"]
    g1 = g[..., None]
    inv_sqrt_rms = jax.lax.rsqrt(rms + 1e-8)
    row = jnp.broadcast_to(jnp.expand_dims(v_row, largest), m.shape)
    col = jnp.broadcast_to(jnp.expand_dims(v_col, second), m.shape)
    return [
        g1,  # width 1
        jnp.clip(g1, -0.1, 0.1),  # 1
        p[..., None],  # 1
        m,  # 3
        rms,  # 1
        m * inv_sqrt_rms,  # 3
        inv_sqrt_rms,  # 1
        adafactor(g1, v_row, v_col),  # 3
        g1 * inv_sqrt_rms,  # 1
        row,  # 3
        col,  # 3
        jax.lax.rsqrt(row + 1e-8),  # 3
        jax.lax.rsqrt(col + 1e-8),  # 3
        adafactor(m, v_row, v_col),
    ]  # 3, which makes 30


def network(inputs):
    """Step 3: the learned part. The other two outputs have no effect on the step."""
    x = sum(feature @ THETA[f"w0__{i}"] for i, feature in enumerate(inputs))
    x = jax.nn.relu(x + THETA["b0"])
    x = jax.nn.relu(x @ THETA["w1"] + THETA["b1"])
    x = x @ THETA["w2"] + THETA["b2"]
    return x[..., 0]


def orthogonalize(x):
    """Step 4: Newton–Schulz on each matrix formed by the last two axes, working on the wide form."""
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = jnp.swapaxes(x, -2, -1)
    x = x / (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) + 1e-8)
    for _ in range(NS_ITERS):
        a = x @ jnp.swapaxes(x, -2, -1)
        b = NS_COEFFS[1] * a + NS_COEFFS[2] * a @ a
        x = NS_COEFFS[0] * x + b @ x
    return jnp.swapaxes(x, -2, -1) if tall else x


def celo2_direction(p, g, slot):
    """Steps 2 to 5."""
    matrix_axes = (p.ndim - 2, p.ndim - 1)
    inputs = [rms_normalize(feature, matrix_axes) for feature in input_features(p, g, slot)]
    return rms_normalize(orthogonalize(network(inputs)), matrix_axes)


def adam_direction(g, slot, t):
    """Adam's direction for a 1-D parameter, and its new statistics."""
    m = (1 - ADAM_B1) * g + ADAM_B1 * slot["m"]
    v = (1 - ADAM_B2) * g**2 + ADAM_B2 * slot["v"]
    m_hat = m / (1 - ADAM_B1**t)
    v_hat = v / (1 - ADAM_B2**t)
    return m_hat / (jnp.sqrt(v_hat) + ADAM_EPS), {"m": m, "v": v}


def init_slot(p):
    """One parameter's statistics, all zero."""
    if p.ndim <= 1:
        return {"m": jnp.zeros_like(p), "v": jnp.zeros_like(p)}
    second, largest = factored_axes(p.shape)
    return {
        "m": jnp.zeros((*p.shape, 3)),
        "rms": jnp.zeros((*p.shape, 1)),
        "v_row": jnp.zeros((*np.delete(p.shape, largest).tolist(), 3)),
        "v_col": jnp.zeros((*np.delete(p.shape, second).tolist(), 3)),
    }


def init(params):
    """The state: the step count, and every parameter's statistics."""
    return {"step": jnp.zeros([], jnp.int32), "slots": jax.tree.map(init_slot, params)}


def update(params, grads, state, lr, total_steps):
    """One step. Returns the new parameters and the new state."""
    step_lr = schedule(state["step"], lr, total_steps)  # the first step uses schedule(0), which is 0
    t = state["step"] + 1

    def new_param(p, g, slot):
        if p.ndim <= 1:
            direction, slot = adam_direction(g, slot, t)
            return p - MULT_1D * step_lr * (direction + WEIGHT_DECAY * p), slot
        g = jnp.clip(g, -GRAD_CLIP, GRAD_CLIP)
        slot = update_statistics(g, slot)
        return p - step_lr * (celo2_direction(p, g, slot) + WEIGHT_DECAY * p), slot

    results = jax.tree.map(new_param, params, grads, state["slots"])  # a (new p, new slot) pair per parameter
    new_params = jax.tree.map(lambda _, result: result[0], params, results)
    new_slots = jax.tree.map(lambda _, result: result[1], params, results)
    return new_params, {"step": t, "slots": new_slots}


# ------------------------------------------------------------------------------------------- the training run
#
# Everything from here to the next line of dashes is the same in adamw_standalone.py and celo2_standalone.py.
#
# * Three splits: training data moves the weights, validation data chooses them, test data scores them once.
# * One fixed dataset: DATA_SEED never changes, so two runs differ only in what --seed sets.
# * Dropout, off by default: it runs in training only, with new random masks at every step.
# * Early stopping, on by default: whether it fires or not, the run keeps its best weights, not its last.
# * A record: every run ends with one line of JSON that says what ran and what it scored.

DATA_SEED = 0
N_TRAIN, N_VAL, N_TEST = 64, 128, 256  # so few training samples that the network can memorise them
N_FEATURES, N_HIDDEN, N_OUTPUTS = 8, 64, 4
NOISE = 1.0  # on new data, no model can average a loss below NOISE² = 1
LOG_EVERY = 100


def make_data():
    """Samples of y = x·A + c + noise, split once into training, validation and test data."""
    key_x, key_a, key_noise = jax.random.split(jax.random.PRNGKey(DATA_SEED), 3)
    n = N_TRAIN + N_VAL + N_TEST
    x = jax.random.normal(key_x, (n, N_FEATURES))
    y = x @ jax.random.normal(key_a, (N_FEATURES, N_OUTPUTS)) + 1.0
    y = y + NOISE * jax.random.normal(key_noise, y.shape)
    val_end = N_TRAIN + N_VAL
    return {
        "train": (x[:N_TRAIN], y[:N_TRAIN]),
        "val": (x[N_TRAIN:val_end], y[N_TRAIN:val_end]),
        "test": (x[val_end:], y[val_end:]),
    }


def init_params(key):
    """The weights of a network with one hidden layer. The scales keep the signal's size steady through it."""
    key_hidden, key_output = jax.random.split(key)
    return {
        "hidden": {
            "kernel": jnp.sqrt(2 / N_FEATURES) * jax.random.normal(key_hidden, (N_FEATURES, N_HIDDEN)),
            "bias": jnp.zeros(N_HIDDEN),
        },
        "output": {
            "kernel": jnp.sqrt(1 / N_HIDDEN) * jax.random.normal(key_output, (N_HIDDEN, N_OUTPUTS)),
            "bias": jnp.zeros(N_OUTPUTS),
        },
    }


def dropout(x, rate, key):
    """Zero each element with probability ``rate``, and scale the others up so that the mean stays the same.

    The scaling is what lets evaluation use every unit, with no change, and get outputs of the same size.
    """
    keep = 1 - rate
    return jnp.where(jax.random.bernoulli(key, keep, x.shape), x / keep, 0.0)


def predict(params, x, dropout_rate=0.0, key=None):
    """The network's output. Dropout runs only if a ``key`` is given, and only training gives one."""
    hidden = jax.nn.relu(x @ params["hidden"]["kernel"] + params["hidden"]["bias"])
    if key is not None:
        hidden = dropout(hidden, dropout_rate, key)
    return hidden @ params["output"]["kernel"] + params["output"]["bias"]


def evaluate(params, split):
    """Mean squared error on one split, with every unit on."""
    x, y = split
    return jnp.mean((predict(params, x) - y) ** 2)


def fit(train, val, lr, total_steps, dropout_rate, patience, seed):
    """Train, and return the weights of the step with the lowest validation loss, as ``train.py`` does.

    Early stopping ends the run once ``patience`` steps in a row have not beaten that loss; 0 turns it off. If it
    fires, the learning rate has not finished its decay, because the schedule was planned for ``total_steps``.
    Keep ``patience`` longer than the warm-up, while the weights have barely moved. Dropout slows learning, so
    too short a ``patience`` ends a run with dropout before its best step.

    Each step uses all the training data, so one step here is one epoch. The test data is not an argument, on
    purpose: data that helps to choose the weights can no longer score them fairly.
    """
    key_init, key_dropout = jax.random.split(jax.random.PRNGKey(seed))
    params = init_params(key_init)
    state = init(params)

    def loss_fn(params, key):
        x, y = train
        return jnp.mean((predict(params, x, dropout_rate, key) - y) ** 2)

    @jax.jit
    def train_step(params, state, key):
        loss, grads = jax.value_and_grad(loss_fn)(params, key)
        params, state = update(params, grads, state, lr, total_steps)
        return params, state, loss

    best_val_loss, best_step, best_params, history = math.inf, 0, params, []
    for step in range(1, total_steps + 1):
        key = jax.random.fold_in(key_dropout, step)  # with one key for every step, the same units would always drop
        params, state, train_loss = train_step(params, state, key)
        train_loss, val_loss = float(train_loss), float(evaluate(params, val))
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"the training loss is {train_loss} at step {step}")
        history.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss, best_step, best_params = val_loss, step, params  # JAX arrays never change, so no copy
        if step == 1 or step % LOG_EVERY == 0:
            print(f"step {step:3d}   train {train_loss:.4f}   val {val_loss:.4f}   best val {best_val_loss:.4f}")
        if patience > 0 and step - best_step >= patience:
            print(f"step {step:3d}   stopped early: the best validation loss is still that of step {best_step}")
            break
    return {"params": best_params, "best_step": best_step, "best_val_loss": best_val_loss, "history": history}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit a small network to noisy data with this file's optimizer.")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--total-steps", type=int, default=500)
    parser.add_argument("--dropout", type=float, default=0.0, help="share of hidden units dropped; 0 turns it off")
    parser.add_argument(
        "--patience",
        type=int,
        default=100,
        help="steps without a better validation loss before stopping; 0 turns it off",
    )
    parser.add_argument("--seed", type=int, default=0, help="sets the first weights and dropout masks, not the data")
    args = parser.parse_args(argv)
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be at least 0 and below 1")

    data = make_data()
    run = fit(data["train"], data["val"], args.lr, args.total_steps, args.dropout, args.patience, args.seed)
    test_loss = float(evaluate(run["params"], data["test"]))  # the only use of the test data
    print(
        json.dumps(
            {
                "optimizer": OPTIMIZER,
                "settings": vars(args),
                "jax": jax.__version__,
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "steps_run": len(run["history"]),
                "best_step": run["best_step"],
                "best_val_loss": run["best_val_loss"],
                "test_loss": test_loss,
            }
        )
    )


# -------------------------------------------------------------------------------------------

# The 347 learned weights, copied from theta.state (SHA-256
# 3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159).
# Each w0__i maps one kind of input to the 8 hidden units; w2 has one column per output.
THETA = {
    name: jnp.array(weights, jnp.float32)
    for name, weights in {
        "w0__0": [
            [-0.06643113, -0.03066207, 0.15171275, -0.14957638, -0.09394329, -0.07446094, 0.047862392, 0.025621189]
        ],
        "w0__1": [
            [0.0045014997, 0.24453118, -0.014298866, -0.19747332, 0.085150994, -0.31729764, -0.13850075, 0.019757388]
        ],
        "w0__2": [[-0.13017489, 0.12009608, -0.107489906, -0.16662727, 0.13107078, -0.0482886, 0.07677104, 0.23903993]],
        "w0__3": [
            [0.06724789, -0.12462001, -0.08528765, 0.030485969, -0.12575088, -0.15337093, 0.17060204, -0.14976065],
            [0.09830243, -0.28273898, -0.01247347, -0.13070822, 0.18138018, 0.09555828, 0.058073834, -0.109197564],
            [0.25200784, 0.13982914, 0.29487008, -0.07543803, 0.060229197, 0.1726075, 0.113464065, 0.013049281],
        ],
        "w0__4": [
            [-0.120454155, 0.07352436, -0.023220066, 0.07815461, -0.15463278, -0.047488842, -0.36899748, 0.2717859]
        ],
        "w0__5": [
            [0.106066935, -0.031716116, 0.055000808, -0.15588151, 0.088053346, -0.24213532, -0.028505173, -0.002788138],
            [-0.1144766, -0.052217875, -0.091378585, -0.11981892, 0.0034288224, 0.05352364, -0.3017182, 0.27741972],
            [0.13017122, 0.25677517, -0.13874213, 0.05483365, 0.18630023, 0.026432505, -0.03138184, 0.17175007],
        ],
        "w0__6": [
            [-0.00871489, -0.03721842, -0.10340237, -0.09306172, 0.11439521, 0.1016816, -0.041501313, -0.085255176]
        ],
        "w0__7": [
            [-0.032804895, 0.14874783, -0.23453976, 0.33246613, -0.122896336, -0.2757695, 0.09636428, -0.065053515],
            [0.33830178, -0.2421249, -0.047208615, -0.01942742, -0.1366754, 0.23168099, 0.24958692, 0.22242323],
            [0.00018980156, 0.122409046, -0.10934789, -0.25686514, -0.026894635, 0.020542243, 0.03847883, -0.020779194],
        ],
        "w0__8": [
            [0.14286263, -0.070059896, -0.100809895, -0.10285673, -0.04175746, -0.056358486, -0.22065225, -0.116179645]
        ],
        "w0__9": [
            [0.3375375, 0.08508802, 0.1747954, 0.31658545, -0.21539758, 0.010790262, 0.048182774, -0.06992498],
            [0.26248735, -0.2345021, -0.10813338, -0.10736361, -0.1296858, 0.25883645, -0.04494881, 0.22443525],
            [0.111260384, -0.3028258, -0.019433625, 0.07972633, -0.022279542, -0.12697488, 0.12281077, -0.0039243554],
        ],
        "w0__10": [
            [-0.19733734, -0.07380646, 0.05033935, 0.16800064, -0.021073043, 0.28463897, 0.32769498, -0.1166551],
            [-0.19183375, -0.18845901, 0.21898998, -0.007273495, -0.23110734, 0.2099174, -0.09803302, -0.14551917],
            [0.21270159, -0.0248878, 0.071671255, -0.07366599, -0.13061135, -0.1825248, -0.1726643, 0.28755096],
        ],
        "w0__11": [
            [0.23266684, -0.0035817777, 0.20130022, 0.08128213, 0.12675998, 0.12761651, 0.16048306, 0.23272821],
            [-0.01892446, 0.153343, 0.0678035, -0.2112724, -0.01167405, 0.06937178, -0.02126568, 0.122778654],
            [0.043910585, 0.07857361, 0.3098906, -0.3631449, 0.2258576, 0.17316943, -0.32352605, -0.19451237],
        ],
        "w0__12": [
            [-0.21880868, 0.328555, 0.32538548, 0.050722044, -0.048451446, 0.036910977, -0.2484664, -0.25476336],
            [-0.16702114, -0.1338537, -0.036368795, 0.15916345, 0.21583693, -0.04242282, -0.14103016, -0.012817066],
            [0.23217691, 0.07316451, -0.23051968, 0.057101972, 0.28218597, 0.20571178, -0.023344928, 0.23492612],
        ],
        "w0__13": [
            [0.4512062, -0.2824347, -0.27049553, -0.3407928, -0.19091286, -0.15446433, -0.02721825, 0.21225728],
            [0.120188996, 0.07183182, -0.3561245, 0.316996, -0.097394854, 0.016794955, 0.37290975, 0.14500542],
            [0.12077915, -0.22251551, -0.10032153, 0.080740206, 0.04552056, -0.06518488, -0.110789336, 0.13004994],
        ],
        "w1": [
            [0.35108253, -0.65140873, 0.21507153, 0.16772449, -0.38673007, 0.25310972, -0.04752103, 0.66885954],
            [-0.29355705, 0.20065778, 0.3789395, -0.27182302, 0.035379685, -0.32850626, 0.32190597, -0.06292048],
            [-0.06482471, -0.17104886, -0.19796778, 0.42512932, 0.29624596, 0.5601061, -0.22630574, -0.3522884],
            [0.3836919, -0.12432065, 0.58491105, 0.2677633, 0.61921465, 0.45718223, -0.1554564, -0.045528863],
            [0.54791135, -0.44237402, -0.06797629, 0.34501082, -0.2926586, 0.2814967, -0.53206027, -0.47021037],
            [0.07785192, 0.14618452, 0.2511185, 0.22845143, -0.12676604, 0.30326393, 0.11991234, 0.4373794],
            [-0.07542114, 0.22281621, -0.030756928, 0.061062627, 0.16433652, 0.12437626, 0.23574856, 0.05734847],
            [0.04155968, 0.4225831, -0.15854318, -0.5750775, -0.0449739, 0.33994958, -0.19714677, 0.18446735],
        ],
        "w2": [
            [0.08098154, -0.034971103, 0.40080637],
            [-0.34277937, 0.30376428, -0.48808834],
            [-0.010848551, -0.08901973, 0.1988116],
            [-0.5256024, 0.30060664, -0.25707424],
            [-0.31978157, 0.046377175, -0.45718563],
            [0.003839275, 0.35930282, -0.30555612],
            [-0.38700402, 0.16909525, 0.203675],
            [0.41236937, 0.0746918, -0.3652107],
        ],
        "b0": [
            0.016482797,
            -0.045518033,
            -0.008652236,
            0.019365026,
            -0.04932045,
            0.051327106,
            -0.0012330113,
            -0.050916214,
        ],
        "b1": [0.011231111, -0.046122406, 0.04874296, -0.11218082, -0.041536257, 0.010542141, -0.005738862, 0.10018052],
        "b2": [0.09912589, 0.00138003, 0.031093787],
    }.items()
}


if __name__ == "__main__":
    main()
