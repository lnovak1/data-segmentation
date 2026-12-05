"""Assemble the Hugging Face upload folders of the two meta-trained quantum-layer networks (D61).

The study runs the averaged weights of each network from the repository (``src/segstudy/optim/data/``); the full
meta-training archives (kept checkpoints, trainer state, metrics log, evaluation runs) are too large for git and
are published on Hugging Face, as the ELO authors publish ELO-Celo2 (``DiamondXL/elo-celo2``). This script
builds one folder per network, ready for ``hf upload``:

* ``theta.msgpack``: the weight file the study ran, refused unless its SHA-256 is the one pinned in
  ``configs/coco_person.cfg``;
* the archives, each refused unless its SHA-256 is the one recorded in the archive folder's ``SHA256SUMS``
  (written when the archive was made);
* ``README.md``: the model card, from ``docs/huggingface/<name>.md``, with the account, the licence (its id and,
  for the licences of :data:`LICENSE_TEXT`, its terms in words) and the table of files and hashes filled in;
* ``SHA256SUMS`` of every file of the folder.

Nothing is uploaded. The archives live outside git, in ``metatrain/runs/<arm>/archive/`` of the author's working
copy (and on the training PC), so this runs where they are.

Usage (repository root)::

    uv run python tools/stage_hf_release.py --account lnovak1 --license cc-by-4.0
    uv run python tools/stage_hf_release.py      # a preview, with the account and the licence left to fill in

Then, after ``hf auth login``, the author uploads a folder::

    uv run hf upload lnovak1/quant-elo-celo2 release/huggingface/quant-elo-celo2 . --repo-type model --private
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "release" / "huggingface"  # git-ignored
CARDS = REPO / "docs" / "huggingface"
WEIGHTS = REPO / "src" / "segstudy" / "optim" / "data"
PREVIEW_ACCOUNT, PREVIEW_LICENSE = "HF-ACCOUNT", "TODO-LICENSE"
# The licence in words, for the card's Licence section; a licence not listed here is named by its id.
LICENSE_TEXT = {
    "cc-by-4.0": (
        "Creative Commons Attribution 4.0 International (CC BY 4.0, "
        "https://creativecommons.org/licenses/by/4.0/): you may use, share and adapt these files for any purpose, "
        "commercial included, provided you give appropriate credit (see Citation), link to the licence and say "
        "whether you made changes."
    ),
    "apache-2.0": "Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).",
    "mit": "MIT (https://opensource.org/licenses/MIT).",
}


class StageError(Exception):
    """A file is missing or differs from its recorded hash, or the card cannot be filled."""


@dataclass(frozen=True)
class Release:
    """One Hugging Face repository: its name, card template, weight file and the archives it publishes."""

    name: str
    card: Path
    theta: Path
    theta_sha256: str
    archive_dir: Path
    archives: tuple[str, ...]


RELEASES = (
    Release(
        name="quant-elo-celo2",
        card=CARDS / "quant-elo-celo2.md",
        theta=WEIGHTS / "quant_elo_celo2_theta.msgpack",
        theta_sha256="5df17eb2397e827cf608c035b5ca3f39aec1e703a7f18d455fada2bd191b28d6",  # D45
        archive_dir=REPO / "metatrain" / "runs" / "quant_elo_celo2" / "archive",
        archives=(
            "quant_elo_celo2_metatraining_2026-11-17.tar.gz",
            "quant_elo_celo2_metrics.jsonl.gz",
            "quant_elo_celo2_eval_2026-11-17.tar.gz",
            "quant_elo_celo2_eval_floor_2026-11-19.tar.gz",
        ),
    ),
    Release(
        name="quant-amp-elo-celo2",
        card=CARDS / "quant-amp-elo-celo2.md",
        theta=WEIGHTS / "quant_amp_elo_celo2_theta.msgpack",
        theta_sha256="bb0d80bb435a161e594701481d814df8dcbfef619690def39d3cf796e36d55f2",  # D56
        archive_dir=REPO / "metatrain" / "runs" / "quant_amp_elo_celo2" / "archive",
        archives=(
            "quant_amp_elo_celo2_metatraining_2026-12-02.tar.gz",
            "quant_amp_elo_celo2_weights_2026-12-02.tar.gz",
            "quant_amp_elo_celo2_metrics.jsonl.gz",
            "quant_amp_elo_celo2_eval_2026-12-02.tar.gz",
            "quant_amp_elo_celo2_crosscheck_2026-12-02.tar.gz",
        ),
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _recorded_hashes(archive_dir: Path) -> dict[str, str]:
    """The archive folder's ``SHA256SUMS`` (``<hash>  <name>`` per line), as {name: hash}."""
    sums = archive_dir / "SHA256SUMS"
    if not sums.is_file():
        raise StageError(f"{sums} is missing")
    return {name: digest for digest, name in (line.split("  ", 1) for line in sums.read_text().splitlines() if line)}


def _size(n_bytes: int) -> str:
    return f"{n_bytes / 2**20:.1f} MB" if n_bytes >= 2**20 else f"{n_bytes / 2**10:.1f} kB"


def stage(release: Release, out_dir: Path, account: str, license: str) -> Path:
    """Build ``out_dir/<name>/`` for one release and return it; any file whose hash is not the recorded one
    stops it before anything is written."""
    if sha256_file(release.theta) != release.theta_sha256:
        raise StageError(f"{release.theta.name}: the theta file's SHA-256 is not the pinned one")
    recorded = _recorded_hashes(release.archive_dir)
    for name in release.archives:
        path = release.archive_dir / name
        if name not in recorded:
            raise StageError(f"{name}: no recorded SHA-256 in {release.archive_dir / 'SHA256SUMS'}")
        if not path.is_file():
            raise StageError(f"{name}: missing from {release.archive_dir}")
        if sha256_file(path) != recorded[name]:
            raise StageError(f"{name}: its SHA-256 differs from the recorded one")

    folder = Path(out_dir) / release.name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(release.theta, folder / "theta.msgpack")
    for name in release.archives:
        shutil.copy2(release.archive_dir / name, folder / name)

    files = sorted(p for p in folder.iterdir())
    hashes = {p.name: sha256_file(p) for p in files}
    table = "\n".join(
        ["| File | Size | SHA-256 |", "|---|---|---|"]
        + [f"| `{p.name}` | {_size(p.stat().st_size)} | `{hashes[p.name]}` |" for p in files]
    )
    card = release.card.read_text(encoding="utf-8")
    words = LICENSE_TEXT.get(license, f"the {license} licence")
    card = card.replace("<<account>>", account).replace("<<license_text>>", words).replace("<<license>>", license)
    card = card.replace("<<files>>", table)
    if "<<" in card:
        raise StageError(f"{release.card.name}: a placeholder is left unfilled")
    (folder / "README.md").write_text(card, encoding="utf-8")
    hashes["README.md"] = sha256_file(folder / "README.md")
    (folder / "SHA256SUMS").write_text("".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)))
    return folder


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="build the Hugging Face upload folders (nothing is uploaded)")
    parser.add_argument("--account", default=PREVIEW_ACCOUNT, help="the Hugging Face user or organization")
    parser.add_argument("--license", default=PREVIEW_LICENSE, help="a Hugging Face licence id, e.g. mit")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    for release in RELEASES:
        print(stage(release, args.out, args.account, args.license))
    if args.account == PREVIEW_ACCOUNT or args.license == PREVIEW_LICENSE:
        print("A preview: choose --account and --license before uploading.")


if __name__ == "__main__":
    main()
