"""Tests for ``annotator/scripts/make_dev_project.py``, which makes the practice projects.

The script is what a person runs once to have something to open in the browser: the project
``dev`` (images, boxes and a priority queue) and ``dev-plain`` (images only). It is run here the
way a person runs it, as a program of its own, against a folder in pytest's temporary space, and
the projects it leaves are loaded with the same code the server uses.

What the tests check: the two projects have the shape their names promise, the images are where
the script says, and running it again changes nothing, whole or partly.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from annotator.project import BrokenProject, ProjectConfig, iter_projects

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_dev_project.py"

# The order of the real CariesXrays queue; `dev` is queued like it.
QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]


def run_script(root: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run the script as a person does, with ``--root`` pointing at a folder of the test."""
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)],
                          cwd=cwd, capture_output=True, text=True, check=False)


def projects_in(root: Path) -> dict[str, ProjectConfig]:
    """The projects of ``root`` as the server loads them, by name (a broken one fails the test)."""
    found = iter_projects(root)
    assert not any(isinstance(project, BrokenProject) for project in found), found
    return {project.name: project for project in found}


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every file under ``root`` with its content and modification time, to see what changed."""
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(root.rglob("*")) if path.is_file()}


def test_makes_dev_with_boxes_and_queue_and_dev_plain_without(tmp_path):
    root = tmp_path / "dev-projects"

    result = run_script(root, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    projects = projects_in(root)
    assert sorted(projects) == ["dev", "dev-plain"]

    dev, plain = projects["dev"], projects["dev-plain"]
    assert dev.boxes_file is not None and dev.boxes_file.is_file()
    assert dev.queue_file is not None and dev.queue_file.is_file()
    assert dev.queue_order == QUEUE_ORDER
    assert plain.boxes_file is None
    assert plain.queue_file is None
    assert plain.queue_order == []


def test_the_images_are_in_the_data_folder_of_the_root(tmp_path):
    root = tmp_path / "dev-projects"

    run_script(root, cwd=tmp_path)

    projects = projects_in(root)
    assert projects["dev"].images_dir == (root / "data" / "dev" / "images").resolve()
    assert projects["dev-plain"].images_dir == (root / "data" / "dev-plain" / "images").resolve()
    for name in ("img_a.png", "img_b.png", "img_c.jpg"):
        assert (root / "data" / "dev" / "images" / name).is_file()
        assert (root / "data" / "dev-plain" / "images" / name).is_file()
    assert not (root / "data" / "dev-plain" / "boxes.json").exists()
    # the data folder is not a project: the server must not list it
    assert "data" not in projects


def test_the_output_says_what_was_made(tmp_path):
    result = run_script(tmp_path / "dev-projects", cwd=tmp_path)

    lines = result.stdout.splitlines()
    assert any(line.startswith("dev: created") for line in lines), result.stdout
    assert any(line.startswith("dev-plain: created") for line in lines), result.stdout
    assert "annotator serve" in result.stdout        # and how to start the server on them


def test_a_second_run_changes_nothing_and_says_so(tmp_path):
    root = tmp_path / "dev-projects"
    run_script(root, cwd=tmp_path)
    before = snapshot(root)

    second = run_script(root, cwd=tmp_path)

    assert second.returncode == 0, second.stderr
    assert snapshot(root) == before            # not a byte, not a modification time
    assert "dev: already exists" in second.stdout
    assert "dev-plain: already exists" in second.stdout
    assert "created" not in second.stdout


def test_only_the_project_that_is_missing_is_made(tmp_path):
    root = tmp_path / "dev-projects"
    run_script(root, cwd=tmp_path)
    shutil.rmtree(root / "dev-plain")
    dev_before = snapshot(root / "dev")

    result = run_script(root, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert "dev: already exists" in result.stdout
    assert "dev-plain: created" in result.stdout
    assert sorted(projects_in(root)) == ["dev", "dev-plain"]
    assert snapshot(root / "dev") == dev_before


def test_without_root_it_fills_dev_projects_next_to_the_scripts_folder():
    # Loading the script runs none of it (the work is under `if __name__ == "__main__"`); this
    # only checks the default root, which .claude/launch.json serves with `--root annotator/dev-projects`.
    spec = importlib.util.spec_from_file_location("make_dev_project", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.DEFAULT_ROOT == SCRIPT.parent.parent / "dev-projects"
    assert module.DEFAULT_ROOT.name == "dev-projects"


@pytest.mark.skipif(os.name == "nt", reason="the folder is made read-only with POSIX permissions")
def test_a_root_that_cannot_be_written_is_an_error_message_not_a_traceback(tmp_path):
    root = tmp_path / "locked"
    root.mkdir()
    root.chmod(0o500)
    try:
        if os.access(root, os.W_OK):
            pytest.skip("this account can write to a read-only folder (root?)")
        result = run_script(root / "dev-projects", cwd=tmp_path)
    finally:
        root.chmod(0o700)

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "error" in result.stderr.lower()
