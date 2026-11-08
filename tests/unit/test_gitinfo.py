"""Git facts the queue and the test lock rely on (spec §7.5, §9.3)."""

from segstudy.gitinfo import PROTOCOL_TAG, commit_on_remote, git_state, is_ancestor


def test_clean_pushed_tree(repo_env):
    s = git_state(repo_env.clone)
    assert s.commit == repo_env.tagged_commit and not s.dirty and s.pushed and PROTOCOL_TAG == "protocol-v1"


def test_dirty_includes_untracked_files(repo_env):
    (repo_env.clone / "new.py").write_text("x = 1\n")
    assert git_state(repo_env.clone).dirty


def test_unpushed_commit_is_not_pushed_until_push(repo_env):
    (repo_env.clone / "a.txt").write_text("a")
    repo_env.git("add", "a.txt")
    repo_env.git("commit", "-q", "-m", "a")
    s = git_state(repo_env.clone)
    assert not s.dirty and not s.pushed and not commit_on_remote(repo_env.clone, s.commit)
    repo_env.git("push", "-q", "origin", "main")
    assert git_state(repo_env.clone).pushed and commit_on_remote(repo_env.clone, s.commit)


def test_is_ancestor(repo_env):
    (repo_env.clone / "b.txt").write_text("b")
    repo_env.git("add", "b.txt")
    repo_env.git("commit", "-q", "-m", "b")
    head = repo_env.git("rev-parse", "HEAD")
    assert is_ancestor(repo_env.clone, PROTOCOL_TAG, head)
    assert not is_ancestor(repo_env.clone, head, repo_env.tagged_commit)
    assert not is_ancestor(repo_env.clone, "protocol-v9", head)  # a missing tag is never an ancestor
    assert not commit_on_remote(repo_env.clone, "0" * 40)
