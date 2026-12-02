"""The weights of the amplitude network: initialisation, checking and averaging of checkpoints."""

import hashlib
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from celo2_optax import Celo2Transformation

from quantamp import checkpoint
from quantamp.checkpoint import (
    SCOPE,
    STACK,
    ThetaFileError,
    average_thetas,
    check_theta,
    expected_shapes,
    init_theta,
    load_theta,
    save_theta,
)

THETA = init_theta(seed=0)
OTHER = init_theta(seed=1)


def leaves(theta):
    return theta["ff_mod_stack"]["~"]


def test_init_theta_is_the_network_and_depends_on_the_seed():
    assert sum(int(np.prod(s)) for s in expected_shapes().values()) == 279
    assert {k: tuple(v.shape) for k, v in leaves(THETA).items()} == expected_shapes()
    assert any(not np.array_equal(leaves(THETA)[k], leaves(OTHER)[k]) for k in expected_shapes())


def test_average_is_the_mean_of_each_tensor():
    mean = average_thetas([THETA, OTHER])
    for name in expected_shapes():
        np.testing.assert_allclose(leaves(mean)[name], (leaves(THETA)[name] + leaves(OTHER)[name]) / 2, atol=1e-7)


def test_average_refuses_an_empty_list_and_non_finite_values():
    """Review Focus 5."""
    with pytest.raises(ValueError, match="no checkpoints"):
        average_thetas([])
    broken = jax.tree.map(lambda x: x, THETA)
    broken["ff_mod_stack"]["~"]["q_theta"] = leaves(THETA)["q_theta"].at[0].set(np.nan)
    with pytest.raises(ValueError, match=r"q_theta.*not finite"):
        average_thetas([THETA, broken])


def test_check_refuses_another_network():
    """Review Focus 5: Celo2's own weights (347 values, w1 and b1) are not this network's."""
    wrong = Celo2Transformation().init_meta_params(jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="q_theta"):
        check_theta(wrong, "wrong.pickle")


def test_check_refuses_a_wrong_shape():
    wrong = jax.tree.map(lambda x: x, THETA)
    wrong["ff_mod_stack"]["~"]["q_theta"] = np.zeros(8, np.float32)  # Quant-ELO-Celo2's angles are [3, 8]
    with pytest.raises(ValueError, match="q_theta has shape"):
        check_theta(wrong, "wrong.pickle")


# ------------------------------------------------------------------ the weight file of the study (D56)


def test_save_then_load_gives_the_same_values_and_the_reported_hash(tmp_path):
    theta = init_theta(seed=3)
    sha = save_theta(tmp_path / "t.msgpack", theta)
    assert sha == hashlib.sha256((tmp_path / "t.msgpack").read_bytes()).hexdigest()
    again = load_theta(tmp_path / "t.msgpack", sha)
    for name in expected_shapes():
        np.testing.assert_array_equal(np.asarray(again[STACK][SCOPE][name]), np.asarray(theta[STACK][SCOPE][name]))


def test_load_refuses_another_hash(tmp_path):
    save_theta(tmp_path / "t.msgpack", init_theta())
    with pytest.raises(ThetaFileError, match="sha256"):
        load_theta(tmp_path / "t.msgpack", "0" * 64)


def test_load_refuses_the_quant_elo_celo2_network(tmp_path):
    import quantlo.checkpoint as other  # the fourth arm's network: 347 values, q_scale and q_offset

    other.save_theta(tmp_path / "q.msgpack", other.init_theta())
    with pytest.raises(ThetaFileError, match="q_scale"):
        load_theta(tmp_path / "q.msgpack")


def test_load_refuses_a_file_that_is_not_a_weight_file(tmp_path):
    (tmp_path / "junk.msgpack").write_bytes(b"not msgpack at all")
    with pytest.raises(ThetaFileError):
        load_theta(tmp_path / "junk.msgpack")
    with pytest.raises(ThetaFileError, match="cannot be read"):
        load_theta(tmp_path / "missing.msgpack")


def test_save_refuses_a_value_that_is_not_finite_and_writes_nothing(tmp_path):
    theta = init_theta()
    theta[STACK][SCOPE]["q_theta"] = theta[STACK][SCOPE]["q_theta"].at[0].set(jnp.nan)
    with pytest.raises(ThetaFileError, match="finite"):
        save_theta(tmp_path / "bad.msgpack", theta)
    assert not (tmp_path / "bad.msgpack").exists()


def test_every_refusal_is_a_theta_file_error():
    with pytest.raises(ThetaFileError):
        average_thetas([])
    assert issubclass(ThetaFileError, ValueError)  # what the callers of check_theta already catch


def test_convert_keeps_every_value_of_the_pickle(tmp_path, capsys):
    theta = init_theta(seed=5)
    tree = {STACK: {SCOPE: {name: np.asarray(value) for name, value in theta[STACK][SCOPE].items()}}}
    (tmp_path / "in.pickle").write_bytes(pickle.dumps(tree))
    checkpoint.main(["convert", str(tmp_path / "in.pickle"), str(tmp_path / "out.msgpack")])
    sha = hashlib.sha256((tmp_path / "out.msgpack").read_bytes()).hexdigest()
    assert sha in capsys.readouterr().out
    out = load_theta(tmp_path / "out.msgpack", sha)
    for name in expected_shapes():
        np.testing.assert_array_equal(np.asarray(out[STACK][SCOPE][name]), tree[STACK][SCOPE][name])


def test_load_reads_a_pickle_of_the_meta_training_too(tmp_path):
    theta = init_theta(seed=6)
    tree = {STACK: {SCOPE: {name: np.asarray(value) for name, value in theta[STACK][SCOPE].items()}}}
    (tmp_path / "in.pickle").write_bytes(pickle.dumps(tree))
    again = load_theta(tmp_path / "in.pickle")
    np.testing.assert_array_equal(np.asarray(again[STACK][SCOPE]["q_theta"]), tree[STACK][SCOPE]["q_theta"])
