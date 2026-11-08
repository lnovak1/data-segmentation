#!/usr/bin/env bash
# One-time setup of the training server inside WSL2 Ubuntu 24.04 (spec §9.2; docs/setup_pc.md).
#
#   bash bootstrap.sh <git clone URL of this repository>
#
# Installs uv and Tailscale (their official installers), joins the tailnet with SSH enabled, clones the
# repository into $SEGSTUDY_HOME/repo, syncs the locked CUDA environment, checks that JAX sees the GPU,
# downloads the pinned weights, and writes $SEGSTUDY_HOME/.bootstrap-done (install_server.ps1 checks it).
set -euo pipefail

REPO_URL="${1:?usage: bash bootstrap.sh <git clone URL of the study repository>}"
SEGSTUDY_HOME="${SEGSTUDY_HOME:-$HOME/segstudy}"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi is not available inside WSL: install or update the NVIDIA driver on Windows" >&2
  echo "(never install an NVIDIA driver inside WSL; WSL uses the Windows driver)" >&2
  exit 1
fi
nvidia-smi

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if ! command -v tailscale >/dev/null; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi
sudo tailscale up --ssh

mkdir -p "$SEGSTUDY_HOME"
if [[ ! -d "$SEGSTUDY_HOME/repo/.git" ]]; then
  git clone "$REPO_URL" "$SEGSTUDY_HOME/repo"
fi
cd "$SEGSTUDY_HOME/repo"
uv sync --locked --extra cuda
uv run --no-sync python -c "import jax; d = jax.devices(); assert any(x.platform == 'gpu' for x in d), d; print(d)"
SEGSTUDY_HOME="$SEGSTUDY_HOME" uv run --no-sync segstudy fetch-weights --config configs/coco_person.cfg
touch "$SEGSTUDY_HOME/.bootstrap-done"
echo "bootstrap done. Next, on Windows: run server/windows/install_server.ps1 (see docs/setup_pc.md)."
