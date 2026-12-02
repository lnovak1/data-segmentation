"""Weight files of the quantum network (save, load, average) and the check that two environments compute the
same update from the same weights."""

import copy
import hashlib

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from celo2_optax import Celo2Transformation

from quantlo import checkpoint, crosscheck
from quantlo.checkpoint import ThetaFileError, average_thetas, init_theta, load_theta, save_theta
from quantlo.crosscheck import TREE, compare, reference_update

THETA = init_theta(seed=0)
OTHER = init_theta(seed=1)


def leaves(theta: dict) -> dict:
    return theta["ff_mod_stack"]["~"]


def write(path, tree) -> str:
    """Write any tree the way ``save_theta`` writes a valid one, without its checks."""
    path.write_bytes(flax.serialization.to_bytes(tree))
    return path


def changed(change: str) -> dict:
    theta = copy.deepcopy(jax.tree.map(np.asarray, THETA))
    if change == "classical tree":
        return jax.tree.map(np.asarray, Celo2Transformation().init_meta_params(jax.random.PRNGKey(0)))
    if change == "missing q_theta":
        del leaves(theta)["q_theta"]
    elif change == "extra tensor":
        leaves(theta)["q_bonus"] = np.zeros((3, 8), np.float32)
    elif change == "wrong shape":
        leaves(theta)["q_scale"] = np.zeros((2, 8), np.float32)
    elif change == "not finite":
        leaves(theta)["w2"] = np.full((8, 3), np.nan, np.float32)
    elif change == "not a theta":
        return {"weights": np.zeros(3, np.float32)}
    return theta


def test_init_theta_is_the_quantum_network_and_depends_on_the_seed():
    assert sum(v.size for v in leaves(THETA).values()) == 347
    assert {"q_scale", "q_offset", "q_theta"} <= set(leaves(THETA))
    np.testing.assert_array_equal(leaves(init_theta(seed=0))["q_theta"], leaves(THETA)["q_theta"])
    assert not np.array_equal(leaves(OTHER)["q_theta"], leaves(THETA)["q_theta"])


def test_save_then_load_round_trips_and_returns_the_hash(tmp_path):
    path = tmp_path / "t.msgpack"
    sha = save_theta(path, THETA)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_theta(path, sha)
    assert set(leaves(loaded)) == set(leaves(THETA))
    for name, value in leaves(THETA).items():
        np.testing.assert_array_equal(leaves(loaded)[name], value)
        assert leaves(loaded)[name].dtype == jnp.float32
    assert jax.tree.structure(load_theta(path)) == jax.tree.structure(THETA)  # the hash is optional


def test_load_refuses_a_wrong_hash(tmp_path):
    path = tmp_path / "t.msgpack"
    save_theta(path, THETA)
    with pytest.raises(ThetaFileError, match="sha256"):
        load_theta(path, "0" * 64)


def test_load_refuses_a_missing_file(tmp_path):
    with pytest.raises(ThetaFileError, match=r"nowhere\.msgpack"):
        load_theta(tmp_path / "nowhere.msgpack")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("classical tree", "w1"),
        ("missing q_theta", "q_theta"),
        ("extra tensor", "extra"),
        ("wrong shape", "shape"),
        ("not finite", "finite"),
        ("not a theta", "ff_mod_stack"),
    ],
)
def test_load_refuses_a_file_that_is_not_the_quantum_network(change, message, tmp_path):
    with pytest.raises(ThetaFileError, match=message):
        load_theta(write(tmp_path / "t.msgpack", changed(change)))


def test_load_refuses_bytes_that_are_not_msgpack(tmp_path):
    path = tmp_path / "t.msgpack"
    path.write_bytes(b"\xc1 not a checkpoint")
    with pytest.raises(ThetaFileError, match=r"t\.msgpack"):
        load_theta(path)


def test_save_refuses_a_tree_that_is_not_the_quantum_network(tmp_path):
    with pytest.raises(ThetaFileError, match="q_theta"):
        save_theta(tmp_path / "t.msgpack", changed("missing q_theta"))
    assert not (tmp_path / "t.msgpack").exists()


def test_average_is_the_mean_of_each_tensor():
    mean = average_thetas([THETA, OTHER])
    for name in leaves(THETA):
        want = (np.asarray(leaves(THETA)[name], np.float64) + np.asarray(leaves(OTHER)[name], np.float64)) / 2
        np.testing.assert_allclose(leaves(mean)[name], want, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(leaves(average_thetas([THETA]))["w2"], leaves(THETA)["w2"])


def test_average_refuses_non_finite_checkpoints_and_an_empty_list():
    with pytest.raises(ThetaFileError, match="finite"):
        average_thetas([THETA, changed("not finite")])
    with pytest.raises(ThetaFileError, match="no checkpoints"):
        average_thetas([])


def test_cli_init_and_average_write_loadable_files_and_print_the_hash(tmp_path, capsys):
    a, b, out = tmp_path / "a.msgpack", tmp_path / "b.msgpack", tmp_path / "mean.msgpack"
    checkpoint.main(["init", str(a)])
    sha_a = capsys.readouterr().out.strip().split()[-1]
    assert sha_a == hashlib.sha256(a.read_bytes()).hexdigest()
    checkpoint.main(["init", str(b), "--seed", "1"])
    checkpoint.main(["average", str(out), str(a), str(b)])
    sha_out = capsys.readouterr().out.strip().split()[-1]
    np.testing.assert_allclose(
        leaves(load_theta(out, sha_out))["q_scale"],
        (np.asarray(leaves(THETA)["q_scale"]) + np.asarray(leaves(OTHER)["q_scale"])) / 2,
        rtol=1e-6,
        atol=1e-7,
    )


def test_reference_update_is_float64_deterministic_and_needs_x64():
    with jax.enable_x64(True):
        out = reference_update(THETA)
        again = reference_update(THETA)
    assert set(out) == {f"step{k}/{name}" for k in range(3) for name in TREE}
    assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in out.values())
    assert all(np.array_equal(out[key], again[key]) for key in out)
    assert all(out[f"step0/{name}"].shape == shape for name, shape in TREE.items())
    with pytest.raises(RuntimeError, match="x64"):
        reference_update(THETA)


def test_reference_update_depends_on_the_weights():
    with jax.enable_x64(True):
        a, b = reference_update(THETA), reference_update(OTHER)
    assert max(float(np.abs(a[key] - b[key]).max()) for key in a) > 1e-3


def test_compare_passes_identical_files_and_names_the_key_that_differs(tmp_path):
    with jax.enable_x64(True):
        out = reference_update(THETA)
    a, b, c = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz"
    np.savez(a, **out)
    assert compare(a, a) == 0.0
    perturbed = dict(out)
    perturbed["step1/conv"] = out["step1/conv"] + 1e-6
    np.savez(b, **perturbed)
    with pytest.raises(SystemExit, match="step1/conv"):
        compare(a, b)
    assert compare(a, b, tol=1e-3) == pytest.approx(1e-6, rel=1e-3)
    np.savez(c, **{key: value for key, value in out.items() if key != "step2/head"})
    with pytest.raises(SystemExit, match="step2/head"):
        compare(a, c)


def test_compare_refuses_values_that_are_not_finite(tmp_path):
    """A NaN makes every difference NaN, and NaN is not "above the tolerance": the check must not pass on it."""
    good, bad = tmp_path / "good.npz", tmp_path / "bad.npz"
    np.savez(good, x=np.array([1.0, 2.0]))
    np.savez(bad, x=np.array([1.0, np.nan]))
    for a, b in ((good, bad), (bad, good), (bad, bad)):
        with pytest.raises(SystemExit, match=r"x.*not finite"):
            compare(a, b)
    np.savez(bad, x=np.array([1.0, np.inf]))
    with pytest.raises(SystemExit, match=r"x.*not finite"):
        compare(bad, bad)


def test_compare_refuses_tensors_of_different_shapes(tmp_path):
    """Shapes that broadcast against each other, (3,) and (3, 1), would otherwise compare as equal."""
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, x=np.ones((3,)))
    np.savez(b, x=np.ones((3, 1)))
    with pytest.raises(SystemExit, match=r"x.*shape.*\(3,\).*\(3, 1\)"):
        compare(a, b)


def test_crosscheck_cli_writes_a_file_that_compares_equal_to_itself(tmp_path, capsys):
    theta, out = tmp_path / "t.msgpack", tmp_path / "ref.npz"
    save_theta(theta, THETA)
    try:
        crosscheck.main(["write", str(theta), str(out)])
    finally:
        jax.config.update("jax_enable_x64", False)  # the CLI turns x64 on for its process
    crosscheck.main(["compare", str(out), str(out)])
    assert "0.0" in capsys.readouterr().out
