"""The check that two environments compute the same update from the same weights (``quantamp.crosscheck``)."""

import jax
import numpy as np
import pytest

from quantamp.checkpoint import init_theta
from quantamp.crosscheck import N_STEPS, TREE, compare, reference_update


@pytest.fixture
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def test_reference_update_is_deterministic_finite_and_float64(x64):
    a, b = reference_update(init_theta(seed=1)), reference_update(init_theta(seed=1))
    assert set(a) == {f"step{k}/{name}" for k in range(N_STEPS) for name in TREE}
    assert all(value.dtype == np.float64 and np.all(np.isfinite(value)) for value in a.values())
    assert all(np.array_equal(a[key], b[key]) for key in a)
    assert all(a[f"step0/{name}"].shape == shape for name, shape in TREE.items())


def test_reference_update_needs_64_bit_mode():
    with pytest.raises(RuntimeError, match="x64"):
        reference_update(init_theta())


def test_other_weights_give_another_update(x64):
    a, b = reference_update(init_theta(seed=1)), reference_update(init_theta(seed=2))
    assert max(float(np.abs(a[key] - b[key]).max()) for key in a) > 1e-6  # so the comparison can fail


def test_compare_fails_on_a_difference_a_missing_tensor_and_a_nan(tmp_path, x64):
    ref = reference_update(init_theta(seed=1))
    np.savez(tmp_path / "a.npz", **ref)
    np.savez(tmp_path / "same.npz", **ref)
    assert compare(tmp_path / "a.npz", tmp_path / "same.npz") == 0.0
    key = next(iter(ref))
    np.savez(tmp_path / "moved.npz", **(ref | {key: ref[key] + 1e-6}))
    with pytest.raises(SystemExit, match="above the tolerance"):
        compare(tmp_path / "a.npz", tmp_path / "moved.npz")
    np.savez(tmp_path / "fewer.npz", **{k: v for k, v in ref.items() if k != key})
    with pytest.raises(SystemExit, match="different tensors"):
        compare(tmp_path / "a.npz", tmp_path / "fewer.npz")
    np.savez(tmp_path / "nan.npz", **(ref | {key: np.full_like(ref[key], np.nan)}))
    with pytest.raises(SystemExit, match="not finite"):
        compare(tmp_path / "a.npz", tmp_path / "nan.npz")
