"""The standalone files in celo2_garden/: their optimizers take the same steps as the real arms in optim.py, and
their training parts behave the same way in both files."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from celo2_optax import load_checkpoint
from conftest import optimizer_for

from segstudy.optim import make_schedule
from teaching import adamw_standalone, celo2_standalone

GARDEN = Path(__file__).resolve().parents[2] / "teaching"
LR, TOTAL_STEPS = 1e-2, 40
HUGE_GRAD_STEP = 7  # gradients go far past Celo2's ±1000 clip here
TOLERANCE = 1e-6  # float32 rounding; analysis/standalone_float64.py shows the algorithms are the same


def _params():
    """This model's kinds of parameter: kernels whose factored axes differ, and 1-D biases and scales."""
    shapes = {
        "encoder": {"stem": (7, 7, 3, 64), "conv": (3, 3, 64, 128), "shortcut": (1, 1, 64, 128), "bn_scale": (64,)},
        "head": {"kernel": (3, 3, 16, 1), "bias": (1,)},
    }
    leaves, treedef = jax.tree.flatten(shapes, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(jax.random.PRNGKey(0), len(leaves))
    return treedef.unflatten([0.05 * jax.random.normal(k, s) for k, s in zip(keys, leaves, strict=True)])


def _grads(params, step):
    """A pull towards zero plus noise that is new at every step."""
    scale = 1e4 if step == HUGE_GRAD_STEP else 1.0
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.PRNGKey(step), len(leaves))
    return treedef.unflatten(
        [scale * (p + 0.1 * jax.random.normal(k, p.shape)) for k, p in zip(keys, leaves, strict=True)]
    )


@pytest.mark.parametrize("arm, standalone", [("adamw", adamw_standalone), ("celo2", celo2_standalone)])
def test_same_steps_as_the_real_optimizer(cfg, arm, standalone):
    real, _ = optimizer_for(cfg, arm, LR, TOTAL_STEPS)
    real_params = ours_params = _params()
    real_state, ours_state = real.init(real_params), standalone.init(ours_params)
    for step in range(TOTAL_STEPS):
        grads = _grads(real_params, step)  # the same for both: with their own, step 7 would multiply rounding by 1e4
        updates, real_state = real.update(grads, real_state, real_params)
        real_params = optax.apply_updates(real_params, updates)
        ours_params, ours_state = standalone.update(ours_params, grads, ours_state, LR, TOTAL_STEPS)
        jax.tree.map(
            lambda a, b, step=step: np.testing.assert_allclose(a, b, rtol=0, atol=TOLERANCE, err_msg=f"step {step}"),
            ours_params,
            real_params,
        )


@pytest.mark.parametrize("standalone", [adamw_standalone, celo2_standalone])
def test_same_schedule_over_a_long_run(cfg, standalone):
    total_steps = 2000  # a warm-up of 100 steps, where the run above has 2
    steps = jnp.arange(total_steps + 2)
    real = make_schedule(LR, total_steps, cfg["train"]["warmup_frac"])
    np.testing.assert_allclose(standalone.schedule(steps, LR, total_steps), real(steps), rtol=0, atol=1e-8)


def test_embedded_weights_equal_the_pinned_file(theta_file):
    theta = load_checkpoint(str(theta_file))["ff_mod_stack"]["~"]
    assert theta.keys() == celo2_standalone.THETA.keys()
    for name, weights in theta.items():
        np.testing.assert_array_equal(celo2_standalone.THETA[name], weights)


@pytest.mark.parametrize("name", ["adamw_standalone", "celo2_standalone"])
def test_runs_alone_in_an_empty_folder_without_the_optimizer_libraries(name, tmp_path):
    code = (
        f"import runpy, sys; runpy.run_path({str(GARDEN / f'{name}.py')!r}, run_name='__main__'); "
        "assert not {'optax', 'flax', 'haiku', 'celo2_optax'} & set(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------------------------------- the training part

BOTH = [adamw_standalone, celo2_standalone]
NAMES = ["adamw_standalone", "celo2_standalone"]
RUN = {"lr": 0.01, "total_steps": 20, "dropout_rate": 0.0, "patience": 0, "seed": 0}


def _fit(standalone, **changes):
    data = standalone.make_data()
    return standalone.fit(data["train"], data["val"], **{**RUN, **changes})


def _script(name, tmp_path, *args):
    return subprocess.run(
        [sys.executable, str(GARDEN / f"{name}.py"), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )


@pytest.mark.parametrize("standalone", BOTH)
def test_splits_share_no_sample(standalone):
    rows = np.concatenate([np.asarray(x) for x, _ in standalone.make_data().values()])
    assert len(np.unique(rows, axis=0)) == len(rows)


@pytest.mark.parametrize("standalone", BOTH)
def test_dropout_zeroes_the_share_asked_for_and_scales_up_the_rest(standalone):
    out = np.asarray(standalone.dropout(jnp.ones((400, 400)), 0.25, jax.random.PRNGKey(0)))
    zeroed = out == 0
    assert zeroed.mean() == pytest.approx(0.25, abs=0.01)
    np.testing.assert_allclose(out[~zeroed], 4 / 3)  # 1 / (1 - 0.25), so the mean stays 1


@pytest.mark.parametrize("standalone", BOTH)
def test_a_dropout_rate_of_zero_changes_nothing(standalone):
    x = jnp.array([[-2.0, 0.0, 3.0], [1.5, -0.5, 7.0]])
    np.testing.assert_array_equal(standalone.dropout(x, 0.0, jax.random.PRNGKey(0)), x)


@pytest.mark.parametrize("standalone", BOTH)
def test_dropout_changes_training_but_not_validation(standalone):
    """The first step has lr 0, so both runs still hold the same weights at the first validation."""
    without, with_dropout = _fit(standalone)["history"][0], _fit(standalone, dropout_rate=0.5)["history"][0]
    assert with_dropout["val_loss"] == without["val_loss"]
    assert with_dropout["train_loss"] != without["train_loss"]


@pytest.mark.parametrize("standalone", BOTH)
def test_evaluation_uses_every_unit(standalone):
    """Hidden units of 1 and 2 add up to exactly 3. With dropout on, the sum could only be 0, 2, 4 or 6."""
    params = {
        "hidden": {"kernel": jnp.array([[1.0, 2.0]]), "bias": jnp.zeros(2)},
        "output": {"kernel": jnp.array([[1.0], [1.0]]), "bias": jnp.zeros(1)},
    }
    assert standalone.evaluate(params, (jnp.array([[1.0]]), jnp.array([[3.0]]))) == 0.0


@pytest.mark.parametrize("standalone", BOTH)
def test_every_step_draws_new_dropout_masks(standalone):
    """With lr 0 the weights never move, so only new masks can change the training loss."""
    history = _fit(standalone, lr=0.0, total_steps=5, dropout_rate=0.5)["history"]
    assert len({row["train_loss"] for row in history}) == 5


@pytest.mark.parametrize("standalone", BOTH)
def test_the_seed_sets_the_run(standalone):
    first, again = _fit(standalone, dropout_rate=0.2), _fit(standalone, dropout_rate=0.2)
    other = _fit(standalone, dropout_rate=0.2, seed=1)
    assert first["history"] == again["history"]
    assert first["history"] != other["history"]


@pytest.mark.parametrize("standalone", BOTH)
@pytest.mark.parametrize(
    "curve, patience, best_step, steps_run",
    [
        ([3.0, 2.0, 2.5, 2.4, 2.3, 1.0], 3, 2, 5),  # steps 3, 4 and 5 miss, so the 1.0 is never reached
        ([3.0, 2.0, 2.0, 2.0, 1.0, 1.0], 2, 2, 4),  # a tie is not an improvement
        ([3.0, 2.0, 1.0, 0.9, 0.8, 0.7], 1, 6, 6),  # always improving: it runs to the end
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0, 1, 6),  # patience 0 turns early stopping off
    ],
)
def test_early_stopping_follows_the_validation_curve(monkeypatch, standalone, curve, patience, best_step, steps_run):
    losses = iter(curve)
    monkeypatch.setattr(standalone, "evaluate", lambda params, split: next(losses))
    run = _fit(standalone, total_steps=6, patience=patience)
    assert run["best_step"] == best_step
    assert run["best_val_loss"] == curve[best_step - 1]
    assert len(run["history"]) == steps_run


@pytest.mark.parametrize("standalone", BOTH)
def test_the_weights_returned_are_the_best_steps_not_the_last(monkeypatch, standalone):
    losses, seen = iter([3.0, 1.0, 2.0, 2.0]), []

    def evaluate(params, split):
        seen.append(params)
        return next(losses)

    monkeypatch.setattr(standalone, "evaluate", evaluate)
    returned = _fit(standalone, total_steps=4)["params"]

    def same(a, b):
        return all(jax.tree.leaves(jax.tree.map(lambda x, y: bool(jnp.array_equal(x, y)), a, b)))

    assert same(returned, seen[1])
    assert not same(returned, seen[3])


@pytest.mark.parametrize("standalone", BOTH)
def test_a_non_finite_loss_stops_the_run(standalone):
    data = standalone.make_data()
    x, y = data["train"]
    with pytest.raises(FloatingPointError, match="step 1"):
        standalone.fit((x, y.at[0, 0].set(jnp.nan)), data["val"], **RUN)


def test_the_two_files_differ_only_in_the_optimizer(monkeypatch):
    """With both optimizers swapped for one plain SGD, what is left must give the same run."""

    def sgd(params, grads, state, lr, total_steps):
        return jax.tree.map(lambda p, g: p - lr * g, params, grads), state

    runs = []
    for standalone in BOTH:
        monkeypatch.setattr(standalone, "init", lambda params: {})
        monkeypatch.setattr(standalone, "update", sgd)
        runs.append(_fit(standalone, dropout_rate=0.2, patience=5)["history"])
    assert runs[0] == runs[1]


@pytest.mark.parametrize("standalone", BOTH)
def test_the_demo_overfits_and_early_stopping_catches_it(standalone):
    full = _fit(standalone, lr=standalone.LR, total_steps=500)
    stopped = _fit(standalone, lr=standalone.LR, total_steps=500, patience=100)
    assert full["history"][-1]["val_loss"] > 1.1 * full["best_val_loss"]
    assert stopped["best_step"] == full["best_step"]
    assert len(stopped["history"]) == stopped["best_step"] + 100


@pytest.mark.parametrize("standalone", BOTH)
def test_the_command_line_settings_reach_the_run(standalone, capsys):
    def record(*args):
        standalone.main(["--total-steps", "40", "--patience", "0", *args])
        return json.loads(capsys.readouterr().out.splitlines()[-1])

    base = record()
    assert base["steps_run"] == 40
    assert record("--lr", "0", "--patience", "3")["steps_run"] == 4  # lr 0 cannot beat step 1; 2, 3 and 4 miss
    assert record("--lr", "0.001")["best_val_loss"] != base["best_val_loss"]
    assert record("--dropout", "0.5")["best_val_loss"] != base["best_val_loss"]
    assert record("--seed", "1")["best_val_loss"] != base["best_val_loss"]
    assert base["test_loss"] != base["best_val_loss"]


@pytest.mark.parametrize("name", NAMES)
def test_a_run_ends_with_a_record_of_what_it_did(name, tmp_path):
    result = _script(name, tmp_path, "--dropout", "0.2", "--patience", "10", "--total-steps", "60", "--seed", "3")
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout.splitlines()[-1])
    assert record["optimizer"] == name.removesuffix("_standalone")
    assert record["code_sha256"] == hashlib.sha256((GARDEN / f"{name}.py").read_bytes()).hexdigest()
    settings = record["settings"]
    assert (settings["dropout"], settings["patience"], settings["total_steps"], settings["seed"]) == (0.2, 10, 60, 3)
    assert record["best_step"] <= record["steps_run"] <= 60
    assert record["test_loss"] > 0


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("rate", ["1.0", "-0.1"])
def test_an_impossible_dropout_rate_is_refused(name, rate, tmp_path):
    result = _script(name, tmp_path, f"--dropout={rate}")
    assert result.returncode == 2  # argparse's code for a bad command line
    assert "--dropout" in result.stderr
