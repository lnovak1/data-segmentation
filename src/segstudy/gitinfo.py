"""Git facts the study relies on: which commit, whether it is clean and pushed, whether it follows the freeze.

Every job runs from a pushed commit (D19), and screen, CV and test jobs must descend from the
``protocol-v1`` tag: the commit that froze the protocol, the decision register and the manifest before any
training (the study's pre-registration).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

PROTOCOL_TAG = "protocol-v1"


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool  # uncommitted changes, including untracked files: a job would run without them
    pushed: bool  # some branch of the remote contains the commit


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=check)


def commit_on_remote(repo: Path, commit: str, remote: str = "origin") -> bool:
    """Whether a branch of ``remote`` (as last fetched) contains ``commit``; ``False`` for an unknown commit."""
    out = _git(Path(repo), "branch", "-r", "--contains", commit, check=False)
    return out.returncode == 0 and any(line.strip().startswith(f"{remote}/") for line in out.stdout.splitlines())


def git_state(repo: Path, remote: str = "origin") -> GitState:
    """HEAD, whether the tree is dirty, and whether HEAD is on ``remote`` (fetched first)."""
    repo = Path(repo)
    _git(repo, "fetch", "-q", remote)
    commit = _git(repo, "rev-parse", "HEAD").stdout.strip()
    dirty = bool(_git(repo, "status", "--porcelain").stdout.strip())
    return GitState(commit, dirty, commit_on_remote(repo, commit, remote))


def is_ancestor(repo: Path, ancestor: str, commit: str) -> bool:
    """Whether ``ancestor`` (a tag or commit) is an ancestor of ``commit``; ``False`` if it does not exist."""
    if _git(Path(repo), "rev-parse", "--verify", "-q", f"{ancestor}^{{commit}}", check=False).returncode:
        return False
    return _git(Path(repo), "merge-base", "--is-ancestor", ancestor, commit, check=False).returncode == 0


def is_dirty(repo: Path) -> bool:
    """Whether ``repo`` has uncommitted changes or untracked files (no fetch); ``True`` if it is not a git repo."""
    out = _git(Path(repo), "status", "--porcelain", check=False)
    return out.returncode != 0 or bool(out.stdout.strip())
