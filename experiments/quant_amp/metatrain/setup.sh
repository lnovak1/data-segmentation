#!/usr/bin/env bash
# Build this test's meta-training environment on the training PC (run once; safe to run again).
#
#   bash experiments/quant_amp/metatrain/setup.sh
#
# It needs the first meta-training environment (the study's metatrain/setup.sh, in $BASE_HOME) and does not
# modify it. The new environment, $METATRAIN_HOME/.venv, gets exactly the packages installed in the first one
# (from its `uv pip freeze`) plus PennyLane 0.45.1, constrained so that no package of the first one changes.
# The ELO checkout and the four datasets are not copied: env.sh points to the first environment's.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PENNYLANE="pennylane==0.45.1"

command -v nvidia-smi >/dev/null || export PATH="$PATH:/usr/lib/wsl/lib"   # WSL keeps nvidia-smi there
[ -x "$BASE_HOME/.venv/bin/python" ] || { echo "no first environment in $BASE_HOME (run metatrain/setup.sh)" >&2; exit 1; }
[ -f "$TFDS_DATA_DIR/.datasets-done" ] || { echo "the datasets of $BASE_HOME are not ready" >&2; exit 1; }

mkdir -p "$METATRAIN_HOME" "$SCRATCH" "$WANDB_DIR"
cd "$METATRAIN_HOME"

# --- the packages of the first environment, as installed there
uv pip freeze --python "$BASE_HOME/.venv/bin/python" > base-freeze.txt
grep -E '^[A-Za-z0-9_.-]+==' base-freeze.txt > base-constraints.txt

[ -d .venv ] || uv venv -p 3.11 .venv
source .venv/bin/activate
export UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

uv pip install -r base-freeze.txt
uv pip install -c base-constraints.txt "$PENNYLANE"

# As in the study's setup.sh: route `import keras` to tf-keras (tensorflow_addons needs the Keras 2 internals).
SITE_PACKAGES=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
rm -rf "$SITE_PACKAGES/keras"
ln -snf tf_keras "$SITE_PACKAGES/keras"

# --- checks
uv pip freeze > freeze.txt
missing=$(grep -vxFf freeze.txt base-freeze.txt || true)
[ -z "$missing" ] || { echo "packages of the first environment missing or changed here:" >&2; echo "$missing" >&2; exit 1; }
grep -vxFf base-freeze.txt freeze.txt > added.txt || true
echo "added to the first environment's packages:"; cat added.txt

python - <<'PY'
import jax
import jax.numpy as jnp
import numpy as np

devices = jax.devices()
assert any(d.platform == "gpu" for d in devices), f"JAX does not see a GPU: {devices}"
from quantamp.checkpoint import expected_shapes
from quantamp.layer import amplitude_layer

assert sum(int(np.prod(s)) for s in expected_shapes().values()) == 279
out = jax.jit(amplitude_layer)(jnp.ones((1000, 8)), jnp.zeros(4))
assert bool(jnp.all(jnp.isfinite(out))), "the amplitude layer is not finite on the GPU"
print("JAX", jax.__version__, devices, "| amplitude network: 279 values | layer runs on the GPU")
PY
[ -z "$(git -C "$ELO_DIR" status --porcelain --untracked-files=no)" ] || { echo "the ELO checkout was modified" >&2; exit 1; }
echo "environment ready in $METATRAIN_HOME (versions in freeze.txt; additions in added.txt)"
