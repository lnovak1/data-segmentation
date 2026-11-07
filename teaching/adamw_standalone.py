"""AdamW exactly as the study runs it, and a small training run around it, in one file that needs only JAX.

This file has two parts, and ``celo2_standalone.py`` has the same two:

* **The optimizer** takes the same steps as the ``adamw`` arm of ``optim.py``, ``optax.adamw(schedule, 0.9, 0.999,
  1e-8, weight_decay=0.1)``; ``tests/test_standalone.py`` checks that step by step.
* **The training run** is for teaching. Its code is the same in both files, so the optimizer is the only
  difference between them, and a test checks that too. It has dropout and early stopping, which the study does
  not use: the U-Net is trained by ``train.py``. Both live in the training run, and ``update`` knows nothing
  about them.

AdamW (Loshchilov & Hutter, ICLR 2019) keeps two running averages for every parameter element: one of the
gradient g, and one of its square. At step t, counting from 1:

    m ← b1·m + (1 − b1)·g                     average direction
    v ← b2·v + (1 − b2)·g²                    typical size of g
    m̂ = m / (1 − b1^t)                        m and v start at 0, so they begin too small; this undoes that
    v̂ = v / (1 − b2^t)
    p ← p − lr(t) · (m̂ / (√v̂ + eps) + wd·p)

The fraction m̂ / √v̂ is the direction. Each element is treated on its own, and the parameter's value never
affects it. When g points the same way every step the fraction is about ±1, and when g is pure noise it is
about ±0.23 (m averages the noise away, v does not), so noisy elements move less.

The weight decay is added after that division, which is what the "W" means: Adam with an L2 penalty in the
loss would divide the decay by √v̂ too. As in PyTorch, it is multiplied by the learning rate.

Run it, from playground/:

    python celo2_garden/adamw_standalone.py                 # early stopping on, dropout off
    python celo2_garden/adamw_standalone.py --dropout 0.2   # dropout on as well
    python celo2_garden/adamw_standalone.py --patience 0    # early stopping off
    python celo2_garden/adamw_standalone.py --help          # every setting
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

OPTIMIZER = "adamw"
LR = 0.01  # the default of --lr
B1 = 0.9
B2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.1
WARMUP_FRAC = 0.05


def schedule(step, lr, total_steps):
    """0 → ``lr`` linearly over the warm-up, then a cosine down to 0 at ``total_steps``."""
    warmup_steps = round(WARMUP_FRAC * total_steps)
    decay_steps = total_steps - warmup_steps
    warmup = lr * step / warmup_steps
    decay_step = jnp.minimum(step - warmup_steps, decay_steps)
    decay = lr * (0.5 * (1 + jnp.cos(jnp.pi * decay_step / decay_steps)))
    return jnp.where(step < warmup_steps, warmup, decay)


def init(params):
    """The state: the step count, and two zero-filled copies of ``params``."""
    return {
        "step": jnp.zeros([], jnp.int32),
        "m": jax.tree.map(jnp.zeros_like, params),
        "v": jax.tree.map(jnp.zeros_like, params),
    }


def update(params, grads, state, lr, total_steps):
    """One step. Returns the new parameters and the new state."""
    step_lr = schedule(state["step"], lr, total_steps)  # the first step uses schedule(0), which is 0
    t = state["step"] + 1
    m = jax.tree.map(lambda m, g: (1 - B1) * g + B1 * m, state["m"], grads)
    v = jax.tree.map(lambda v, g: (1 - B2) * g**2 + B2 * v, state["v"], grads)

    def new_param(p, m, v):
        m_hat = m / (1 - B1**t)
        v_hat = v / (1 - B2**t)
        direction = m_hat / (jnp.sqrt(v_hat) + EPS)
        return p - step_lr * (direction + WEIGHT_DECAY * p)

    return jax.tree.map(new_param, params, m, v), {"step": t, "m": m, "v": v}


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

if __name__ == "__main__":
    main()
