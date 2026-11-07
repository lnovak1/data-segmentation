import jax
import jax.numpy as jnp
import numpy as np
import pytest

from segstudy.model import UNetResNet18, init_variables


@pytest.mark.parametrize("hw", [(512, 512), (768, 1152)])
def test_feature_and_logit_shapes(hw):
    m, v = UNetResNet18(), init_variables(jax.random.key(0), hw)
    x = jnp.zeros((1, *hw, 3))
    feats = m.apply(v, x, False, method=UNetResNet18.encode)
    assert [f.shape[-1] for f in feats] == [3, 64, 64, 128, 256, 512]
    assert [f.shape[1] for f in feats] == [hw[0] // s for s in (1, 2, 4, 8, 16, 32)]
    assert [f.shape[2] for f in feats] == [hw[1] // s for s in (1, 2, 4, 8, 16, 32)]
    assert m.apply(v, x, False).shape == (1, *hw, 1)


def test_rejects_sizes_not_multiple_of_32():
    with pytest.raises(AssertionError):
        UNetResNet18().apply(init_variables(jax.random.key(0)), jnp.zeros((1, 500, 512, 3)), False)


def test_stem_padding_is_symmetric():
    # PyTorch pads the 7x7/2 stem by 3 on every side, so output (0, 0) reads input (0, 0) through the
    # kernel's centre tap (3, 3). Flax 'SAME' on an even input pads (2, 3) and would read input (1, 1).
    v = init_variables(jax.random.key(0), (64, 64))
    params = jax.tree.map(lambda a: a, v["params"])
    kernel = jnp.zeros_like(params["encoder"]["conv1"]["kernel"]).at[3, 3, 0, 0].set(1.0)
    params["encoder"]["conv1"]["kernel"] = kernel
    x = jnp.zeros((1, 64, 64, 3)).at[0, 0, 0, 0].set(1.0)
    feats = UNetResNet18().apply({"params": params, "batch_stats": v["batch_stats"]}, x, False,
                                 method=UNetResNet18.encode)
    assert float(feats[1][0, 0, 0, 0]) == pytest.approx(1.0, rel=1e-4)  # BN at init: x / sqrt(1 + 1e-5)


def test_decoder_init_matches_smp_rules():
    p = init_variables(jax.random.key(0))["params"]
    k = p["decoder"]["blocks_0"]["conv1"]["conv"]["kernel"]
    fan_in = np.prod(k.shape[:3])
    assert float(jnp.abs(k).max()) <= np.sqrt(6 / fan_in) and "bias" not in p["decoder"]["blocks_0"]["conv1"]["conv"]
    assert float(jnp.abs(p["segmentation_head"]["conv"]["bias"]).max()) == 0.0
