"""Tests for the command line (``python -m annotator``), as built in annotator/__main__.py.

Most tests call ``main(argv)`` directly: it is fast and ``capsys`` can read what it prints.
Some start a real ``python -m annotator`` subprocess to prove the entry point works the way the
README tells people to run it. The tests of ``export`` and ``backup`` are at the end; they only
check that the commands find the project, run the code of ``annotator.export`` and
``annotator.backup`` (which have tests of their own) and report in the right way.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from annotator.__main__ import main
from annotator.images import sync_images
from annotator.labels import create_label
from annotator.project import create_project, load_project


def test_new_project_creates_the_project_and_says_so(tmp_path, tiny_files, capsys):
    root = tmp_path / "projects"
    code = main(["new-project", "CariesXrays", "--images", str(tiny_files / "images"),
                 "--root", str(root)])

    assert code == 0
    cfg = load_project(root / "CariesXrays")
    assert cfg.images_dir == tiny_files / "images"
    assert (cfg.boxes_file, cfg.queue_file, cfg.queue_order) == (None, None, [])
    out = capsys.readouterr().out
    assert "CariesXrays" in out and str(cfg.dir) in out


def test_new_project_with_every_option(tmp_path, tiny_files, capsys):
    root = tmp_path / "projects"
    code = main([
        "new-project", "full",
        "--images", str(tiny_files / "images"),
        "--boxes", str(tiny_files / "boxes.json"),
        "--queue", str(tiny_files / "splits.json"),
        "--queue-order", "test_expert_priority, test,val ,train",  # stray spaces are ignored
        "--export", str(tmp_path / "expert"),
        "--root", str(root),
    ])

    assert code == 0
    cfg = load_project(root / "full")
    assert cfg.boxes_file == tiny_files / "boxes.json"
    assert cfg.queue_file == tiny_files / "splits.json"
    assert cfg.queue_order == ["test_expert_priority", "test", "val", "train"]
    assert cfg.export_dir == tmp_path / "expert"
    assert "test_expert_priority, test, val, train" in capsys.readouterr().out


def test_summary_warns_when_a_queue_file_comes_without_an_order(tmp_path, tiny_files, capsys):
    # Without --queue-order the queue file is not used (nothing says which group goes first),
    # which is easy to miss, so the summary says so.
    main(["new-project", "p", "--images", str(tiny_files / "images"),
          "--queue", str(tiny_files / "splits.json"), "--root", str(tmp_path / "projects")])
    assert "no --queue-order given" in capsys.readouterr().out


def test_errors_are_one_line_on_stderr_not_a_traceback(tmp_path, tiny_files, capsys):
    root = tmp_path / "projects"
    code = main(["new-project", "bad name!", "--images", str(tiny_files / "images"),
                 "--root", str(root)])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "project name" in captured.err
    assert captured.err.count("\n") == 1
    assert captured.out == ""
    assert not root.exists()


def test_default_root_is_annotator_projects_under_the_current_directory(
        tmp_path, tiny_files, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["new-project", "p", "--images", str(tiny_files / "images")]) == 0
    assert (tmp_path / "annotator" / "projects" / "p" / "project.yaml").is_file()


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2  # argparse's "usage error" status
    assert "new-project" in capsys.readouterr().err


def test_images_option_is_required(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["new-project", "p", "--root", str(tmp_path / "projects")])
    assert exit_info.value.code == 2
    assert "--images" in capsys.readouterr().err
    assert not (tmp_path / "projects").exists()


def run_module(*args, cwd):
    """Run ``python -m annotator ...`` in a fresh process, like a person at a terminal."""
    return subprocess.run([sys.executable, "-m", "annotator", *args],
                          cwd=cwd, capture_output=True, text=True)


def test_python_dash_m_annotator_runs_the_command(tmp_path, tiny_files):
    result = run_module("new-project", "viam", "--images", str(tiny_files / "images"),
                        "--root", str(tmp_path / "projects"), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "projects" / "viam" / "project.yaml").is_file()


def test_the_package_is_found_when_run_from_the_folder_that_contains_it(tmp_path, tiny_files):
    # Every command in the README is run from the repository root, which holds a plain
    # folder called annotator/ (the sub-project). Python must not mistake that folder for the
    # package (it would give an empty "namespace package" and skip annotator/__init__.py);
    # the pyproject.toml setting package-dir keeps that from happening.
    repo_root = Path(__file__).resolve().parents[2]
    shown = subprocess.run([sys.executable, "-c", "import annotator; print(annotator.__file__)"],
                           cwd=repo_root, capture_output=True, text=True)
    assert shown.stdout.strip().endswith("__init__.py"), shown.stdout + shown.stderr

    result = run_module("new-project", "from_root", "--images", str(tiny_files / "images"),
                        "--root", str(tmp_path / "projects"), cwd=repo_root)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "projects" / "from_root" / "project.yaml").is_file()


# --------------------------------------------------------------------------- export and backup


@pytest.fixture
def worked_on_root(tiny_project, conn, draw) -> Path:
    """The folder that holds the tiny project (what ``--root`` is), once an annotation is drawn."""
    sync_images(conn, tiny_project)
    draw(conn, tiny_project, create_label(conn, "L1", "pai"), 50, 50, 90, 90)
    return tiny_project.dir.parent


def test_export_command_writes_the_export_and_says_so(worked_on_root, tiny_project, capsys):
    code = main(["export", "tiny", "--root", str(worked_on_root)])

    assert code == 0
    assert (tiny_project.export_dir / "manifest.csv").is_file()
    assert (tiny_project.export_dir / "semantic" / "img_a.png").is_file()
    out = capsys.readouterr().out
    assert "tiny" in out and str(tiny_project.export_dir) in out
    assert "labels:      1" in out and "annotations: 1" in out
    assert "1 with masks (0 done), 3 in the project" in out


def test_backup_command_writes_the_zip_and_says_so(worked_on_root, tiny_project, capsys):
    code = main(["backup", "tiny", "--root", str(worked_on_root)])

    zips = list((tiny_project.dir / "backups").glob("*.zip"))
    assert code == 0 and len(zips) == 1
    out = capsys.readouterr().out
    assert "tiny" in out and str(zips[0]) in out


@pytest.mark.parametrize("command", ["export", "backup"])
def test_export_and_backup_report_an_unknown_project_in_one_line(tmp_path, capsys, command):
    code = main([command, "nope", "--root", str(tmp_path / "projects")])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert captured.out == ""


def test_new_project_refuses_an_export_folder_that_is_another_project_in_one_line(
        tmp_path, tiny_files, capsys):
    # "--export annotator/projects/CariesXrays" for a second project: its first export would
    # replace the first project, database, masks and backups included.
    root = tmp_path / "projects"
    assert main(["new-project", "first", "--images", str(tiny_files / "images"),
                 "--root", str(root)]) == 0
    capsys.readouterr()

    code = main(["new-project", "second", "--images", str(tiny_files / "images"),
                 "--export", str(root / "first"), "--root", str(root)])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "export_dir" in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""
    assert not (root / "second").exists()
    assert (root / "first" / "project.yaml").is_file()


def test_export_reports_a_dangerous_export_folder_in_one_line(tmp_path, tiny_files, capsys):
    # export_dir = the folder that holds the images: the export would replace all of it.
    # new-project refuses such a folder, so here the project.yaml was edited by hand afterwards
    # (it says it is safe to edit), and the export itself must still refuse it.
    root = tmp_path / "projects"
    cfg = create_project(root, "careless", images=tiny_files / "images")
    settings = cfg.dir / "project.yaml"
    settings.write_text(settings.read_text(encoding="utf-8").replace(
        "export_dir: export", f"export_dir: {tiny_files}"), encoding="utf-8")
    assert load_project(cfg.dir).export_dir == tiny_files

    code = main(["export", "careless", "--root", str(root)])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "export_dir" in captured.err
    assert captured.err.count("\n") == 1
    assert (tiny_files / "images" / "img_a.png").is_file()


def test_export_and_backup_are_required_to_name_a_project(capsys):
    for command in ("export", "backup"):
        with pytest.raises(SystemExit) as exit_info:
            main([command])
        assert exit_info.value.code == 2
    assert "NAME" in capsys.readouterr().err


def test_export_and_backup_run_as_a_module(worked_on_root, tiny_project):
    exported = run_module("export", "tiny", "--root", str(worked_on_root), cwd=worked_on_root)
    backed_up = run_module("backup", "tiny", "--root", str(worked_on_root), cwd=worked_on_root)

    assert exported.returncode == 0, exported.stderr
    assert backed_up.returncode == 0, backed_up.stderr
    assert (tiny_project.export_dir / "labels.json").is_file()
    assert len(list((tiny_project.dir / "backups").glob("*.zip"))) == 1
