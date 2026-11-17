#!/usr/bin/env bash
# Build the meta-training environment of the ELO authors on this machine (run once; safe to run again).
#
#   bash metatrain/setup.sh
#
# It follows the install script of the ELO README (github.com/xiaol827/ELO at the commit below) step by step.
# What differs is listed in metatrain/README.md: the folders, the pinned commits of the packages the README
# takes from the head of a git repository, one package the README forgets, and the pinned celo2-optax.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

ELO_COMMIT=f6744c9acd19974467ae7eeb5e49ff339aebfe42          # the ELO repository (decision D40)
VIT_COMMIT=ac6e056                                            # google-research/vision_transformer (README)
OPTAX_COMMIT=a0355e265ebdd6511b73b8733749e9312c6bd834         # head of optax on 2026-11-16 (README: unpinned)
SOAP_COMMIT=a7c92f174c49b13136294a94ae0d46266b4f671f          # head of SOAP_JAX on 2026-11-16 (README: unpinned)
CELO2_COMMIT=bb7fd561872f427ce47f97bc97992de009d5b313         # celo2-optax, the commit pyproject.toml pins

command -v nvidia-smi >/dev/null || export PATH="$PATH:/usr/lib/wsl/lib"   # WSL keeps nvidia-smi there
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

mkdir -p "$METATRAIN_HOME" "$TFDS_DATA_DIR" "$SCRATCH" "$WANDB_DIR"
cd "$METATRAIN_HOME"

# --- the ELO checkout, exactly at the pinned commit and never edited
[ -d ELO/.git ] || git clone https://github.com/xiaol827/ELO.git ELO
git -C ELO fetch -q origin
git -C ELO checkout -q "$ELO_COMMIT"
[ -z "$(git -C ELO status --porcelain --untracked-files=no)" ] || { echo "the ELO checkout has local changes" >&2; exit 1; }

# --- the Python environment (README: uv, Python 3.11)
[ -d .venv ] || uv venv -p 3.11 .venv
source .venv/bin/activate
export UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Versions that worked on 2026-11-16, used as upper and lower bounds so that a later install is the same.
CONSTRAINTS=()
if [ -f "$METATRAIN_DIR/requirements.lock.txt" ]; then
  grep -E '^[A-Za-z0-9_.-]+==' "$METATRAIN_DIR/requirements.lock.txt" > "$METATRAIN_HOME/constraints.txt"
  CONSTRAINTS=(-c "$METATRAIN_HOME/constraints.txt")
fi

cd ELO
(cd learned_optimization && uv pip install "${CONSTRAINTS[@]}" -e .)
[ -d vision_transformer ] || git clone https://github.com/google-research/vision_transformer
(cd vision_transformer && git checkout -q "$VIT_COMMIT" && uv pip install "${CONSTRAINTS[@]}" -e .)

uv pip install "${CONSTRAINTS[@]}" \
    mmengine seqio wandb aiofiles gin-config optax_shampoo transformers \
    torch torchvision dm-haiku chex flax mpi4py huggingface_hub \
    "jax[cuda12]==0.9.0" orbax-checkpoint==0.3.2 \
    "git+https://github.com/haydn-jones/SOAP_JAX@$SOAP_COMMIT" \
    "git+https://github.com/google-deepmind/optax.git@$OPTAX_COMMIT"

uv pip install "${CONSTRAINTS[@]}" \
    tensorflow==2.20.0 tensorflow-text==2.20.1 tf-keras==2.20.1 tensorflow_addons==0.23.0

# README: route `import keras` to tf-keras (tensorflow_addons needs the Keras 2 internals).
SITE_PACKAGES=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
rm -rf "$SITE_PACKAGES/keras"
ln -snf tf_keras "$SITE_PACKAGES/keras"

# Not in the README: TensorFlow Datasets needs importlib_resources to prepare a dataset; and the pinned
# celo2-optax, which `quantlo` imports (the same file as ELO's own copy of it).
uv pip install "${CONSTRAINTS[@]}" importlib_resources \
    "celo2-optax @ git+https://github.com/amoudgl/celo2@$CELO2_COMMIT"

# --- the four meta-training datasets (README; the command only works from big_vision/)
if [ ! -f "$TFDS_DATA_DIR/.datasets-done" ]; then
  (cd big_vision && python -m big_vision.tools.download_tfds_datasets mnist fashion_mnist cifar10 svhn_cropped)
  touch "$TFDS_DATA_DIR/.datasets-done"
fi

# --- checks: the GPU, the quantum network, and that nothing in the checkout was touched
uv pip freeze > "$METATRAIN_HOME/freeze.txt"
python - <<'PY'
import jax
devices = jax.devices()
assert any(d.platform == "gpu" for d in devices), f"JAX does not see a GPU: {devices}"
from quantlo.checkpoint import expected_shapes
assert sum(int(__import__("math").prod(s)) for s in expected_shapes().values()) == 347
print("JAX", jax.__version__, devices, "| quantum network: 347 values")
PY
[ -z "$(git -C "$ELO_DIR" status --porcelain --untracked-files=no)" ] || { echo "the ELO checkout was modified" >&2; exit 1; }
echo "meta-training environment ready in $METATRAIN_HOME (versions in $METATRAIN_HOME/freeze.txt)"
