"""The Hugging Face upload folders hold exactly the files whose hashes the study recorded (D61)."""

import configparser
import hashlib
from pathlib import Path

import pytest

from tools.stage_hf_release import RELEASES, Release, StageError, stage

REPO = Path(__file__).resolve().parents[2]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path):
    """A small release: a weight file, an archive folder with its SHA256SUMS, a card template."""
    theta = tmp_path / "theta_src.msgpack"
    theta.write_bytes(b"weights")
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "run.tar.gz").write_bytes(b"checkpoints")
    (archive / "metrics.jsonl.gz").write_bytes(b"metrics")
    (archive / "not_released.tar.gz").write_bytes(b"other")
    sums = "".join(f"{sha(archive / n)}  {n}\n" for n in ("run.tar.gz", "metrics.jsonl.gz", "not_released.tar.gz"))
    (archive / "SHA256SUMS").write_text(sums)
    card = tmp_path / "card.md"
    card.write_text("---\nlicense: <<license>>\n---\n# Net\nhf download <<account>>/net\n\n<<files>>\n")
    return Release("net", card, theta, sha(theta), archive, ("run.tar.gz", "metrics.jsonl.gz"))


def test_the_folder_holds_the_weights_the_archives_the_card_and_their_hashes(release, tmp_path):
    folder = stage(release, tmp_path / "out", account="someone", license="mit")
    assert sorted(p.name for p in folder.iterdir()) == [
        "README.md",
        "SHA256SUMS",
        "metrics.jsonl.gz",
        "run.tar.gz",
        "theta.msgpack",
    ]
    assert (folder / "theta.msgpack").read_bytes() == b"weights"
    card = (folder / "README.md").read_text()
    assert "license: mit" in card and "hf download someone/net" in card and "<<" not in card
    assert "| `run.tar.gz` |" in card and sha(folder / "run.tar.gz") in card
    listed = dict(reversed(line.split("  ")) for line in (folder / "SHA256SUMS").read_text().splitlines())
    assert listed == {p.name: sha(p) for p in folder.iterdir() if p.name != "SHA256SUMS"}


def test_the_card_states_the_licence_in_words(release, tmp_path):
    release.card.write_text(release.card.read_text() + "## Licence\n\n<<license_text>>\n")
    card = (stage(release, tmp_path / "out", account="someone", license="cc-by-4.0") / "README.md").read_text()
    assert "license: cc-by-4.0" in card
    assert "Creative Commons Attribution 4.0" in card and "credit" in card
    other = (stage(release, tmp_path / "other", account="someone", license="mit") / "README.md").read_text()
    assert "## Licence\n\nMIT" in other


def test_an_archive_that_differs_from_its_recorded_hash_is_refused(release, tmp_path):
    (release.archive_dir / "run.tar.gz").write_bytes(b"changed")
    with pytest.raises(StageError, match=r"run\.tar\.gz"):
        stage(release, tmp_path / "out", account="someone", license="mit")


def test_weights_that_differ_from_the_pinned_hash_are_refused(release, tmp_path):
    release.theta.write_bytes(b"other weights")
    with pytest.raises(StageError, match="theta"):
        stage(release, tmp_path / "out", account="someone", license="mit")


def test_an_archive_without_a_recorded_hash_is_refused(release, tmp_path):
    (release.archive_dir / "SHA256SUMS").write_text("")
    with pytest.raises(StageError, match="no recorded SHA-256"):
        stage(release, tmp_path / "out", account="someone", license="mit")


def test_the_two_releases_carry_the_weights_the_study_ran():
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";",))
    cfg.read(REPO / "configs" / "coco_person.cfg", encoding="utf-8")
    arms = {"quant-elo-celo2": "quant_elo_celo2", "quant-amp-elo-celo2": "quant_amp_elo_celo2"}
    assert {r.name for r in RELEASES} == set(arms)
    for r in RELEASES:
        assert r.theta_sha256 == cfg[f"optim.{arms[r.name]}"]["theta_sha256"] == sha(r.theta)
        assert r.card.is_file() and "<<files>>" in r.card.read_text()
