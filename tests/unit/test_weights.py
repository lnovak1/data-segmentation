import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.numpy
from smp_names import to_smp_names

from segstudy.model import WeightsError, convert_smp_state, download_encoder, init_variables

REVISION = "3f2325ff978283d47aa6a1d6878ca20565622683"


def test_round_trip_through_smp_names():
    v = init_variables(jax.random.key(0))
    back = convert_smp_state(to_smp_names(v), encoder_only=False)
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), v, back))


def test_unmapped_missing_and_shape_errors():
    s = to_smp_names(init_variables(jax.random.key(0)))
    with pytest.raises(WeightsError, match=r"decoder\.blocks\.9"):
        convert_smp_state({**s, "decoder.blocks.9.x": np.zeros(1)}, encoder_only=False)
    with pytest.raises(WeightsError, match=r"segmentation_head\.0\.weight"):
        convert_smp_state({k: a for k, a in s.items() if k != "segmentation_head.0.weight"}, encoder_only=False)
    with pytest.raises(WeightsError, match=r"encoder\.conv1\.weight"):
        convert_smp_state({**s, "encoder.conv1.weight": np.zeros((64, 1, 7, 7), np.float32)}, encoder_only=False)


def test_encoder_only_drops_fc_and_counters():
    enc = {
        k[len("encoder.") :]: a
        for k, a in to_smp_names(init_variables(jax.random.key(0))).items()
        if k.startswith("encoder.")
    }
    out = convert_smp_state(
        {
            **enc,
            "fc.weight": np.zeros((1000, 512)),
            "fc.bias": np.zeros(1000),
            "bn1.num_batches_tracked": np.zeros((), np.int64),
        },
        encoder_only=True,
    )
    assert set(out["params"]) == {"encoder"} and set(out["batch_stats"]) == {"encoder"}


@pytest.mark.network
def test_pinned_encoder_downloads_and_converts():
    path, sha = download_encoder("smp-hub/resnet18.imagenet", REVISION, None)
    print(f"\nencoder sha256 = {sha}")
    assert len(sha) == 64 and convert_smp_state(safetensors.numpy.load_file(path), encoder_only=True)
    with pytest.raises(WeightsError, match="sha256"):
        download_encoder("smp-hub/resnet18.imagenet", REVISION, "0" * 64)
