"""Tests for annotator.project: creating, loading and listing projects.

``tiny_files`` (see conftest.py) is a folder of made-up input data standing in for
``data/cariesxrays/``. Projects are created under ``tmp_path / "projects"``, and the
``project.yaml`` of each one holds paths relative to its own folder.
"""

import shutil
from pathlib import Path

import pytest
import yaml

from annotator.project import (
    BrokenProject,
    ProjectConfig,
    ProjectError,
    create_project,
    iter_projects,
    list_projects,
    load_project,
)

QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]


def yaml_body(project_dir):
    """The lines of a project.yaml that are settings (not the comment lines at the top)."""
    text = (project_dir / "project.yaml").read_text(encoding="utf-8")
    return [line for line in text.splitlines() if not line.startswith("#")]


# --------------------------------------------------------------------------- create + load


def test_create_then_load_round_trip(tmp_path, tiny_files):
    cfg = create_project(tmp_path / "projects", "CariesXrays", images=tiny_files / "images",
                         boxes=tiny_files / "boxes.json", queue=tiny_files / "splits.json",
                         queue_order=["test_expert_priority", "test", "val", "train"])
    assert load_project(tmp_path / "projects/CariesXrays") == cfg
    assert "../" in (tmp_path / "projects/CariesXrays/project.yaml").read_text()


def test_created_config_holds_absolute_paths_and_the_default_export_dir(tmp_path, tiny_files):
    project_dir = tmp_path / "projects" / "CariesXrays"
    cfg = create_project(tmp_path / "projects", "CariesXrays", images=tiny_files / "images",
                         boxes=tiny_files / "boxes.json", queue=tiny_files / "splits.json",
                         queue_order=QUEUE_ORDER)
    assert cfg == ProjectConfig(
        name="CariesXrays",
        dir=project_dir,
        images_dir=tiny_files / "images",
        boxes_file=tiny_files / "boxes.json",
        queue_file=tiny_files / "splits.json",
        queue_order=QUEUE_ORDER,
        export_dir=project_dir / "export",
    )
    assert cfg.state_dir == project_dir / "state"


def test_yaml_has_relative_paths_laid_out_like_the_design_example(tmp_path, tiny_files):
    # Paths are relative to the project folder: tmp_path/projects/CariesXrays is two levels
    # below tmp_path, where tiny_files lives. And since people open and edit this file, it
    # must read like the example in the design: one setting per line, the queue order as a
    # short [a, b, c] list.
    cfg = create_project(tmp_path / "projects", "CariesXrays", images=tiny_files / "images",
                         boxes=tiny_files / "boxes.json", queue=tiny_files / "splits.json",
                         queue_order=QUEUE_ORDER)
    assert yaml_body(cfg.dir) == [
        "name: CariesXrays",
        "images_dir: ../../tiny_files/images",
        "boxes_file: ../../tiny_files/boxes.json",
        "queue_file: ../../tiny_files/splits.json",
        "queue_order: [test_expert_priority, test, val, train]",
        "export_dir: export",
    ]


def test_boxes_and_queue_are_optional(tmp_path, tiny_files):
    cfg = create_project(tmp_path / "projects", "plain", images=tiny_files / "images")
    assert (cfg.boxes_file, cfg.queue_file, cfg.queue_order) == (None, None, [])
    written = yaml.safe_load((cfg.dir / "project.yaml").read_text())
    assert set(written) == {"name", "images_dir", "export_dir"}
    assert load_project(cfg.dir) == cfg
    # Still one setting per line (a file whose values are all plain text could easily be
    # written as one long "{name: plain, images_dir: ...}" line).
    assert yaml_body(cfg.dir) == [
        "name: plain",
        "images_dir: ../../tiny_files/images",
        "export_dir: export",
    ]


def test_a_minimal_hand_written_yaml_gets_the_defaults(tmp_path):
    # Only images_dir is required; the name defaults to the folder name.
    (tmp_path / "hand" / "pics").mkdir(parents=True)
    (tmp_path / "hand" / "project.yaml").write_text("images_dir: pics\n")
    assert load_project(tmp_path / "hand") == ProjectConfig(
        name="hand",
        dir=tmp_path / "hand",
        images_dir=tmp_path / "hand" / "pics",
        boxes_file=None,
        queue_file=None,
        queue_order=[],
        export_dir=tmp_path / "hand" / "export",
    )


def test_an_absolute_path_in_the_yaml_is_used_as_it_is(tmp_path, tiny_files):
    (tmp_path / "hand").mkdir()
    (tmp_path / "hand" / "project.yaml").write_text(f"images_dir: {tiny_files / 'images'}\n")
    assert load_project(tmp_path / "hand").images_dir == tiny_files / "images"


def test_custom_export_dir_does_not_have_to_exist_yet(tmp_path, tiny_files):
    cfg = create_project(tmp_path / "projects", "p", images=tiny_files / "images",
                         export_dir=tmp_path / "expert")
    assert cfg.export_dir == tmp_path / "expert"
    assert not cfg.export_dir.exists()  # the export command creates it when it runs
    assert yaml.safe_load((cfg.dir / "project.yaml").read_text())["export_dir"] == "../../expert"
    assert load_project(cfg.dir) == cfg


def test_project_keeps_working_when_it_and_its_data_move_together(tmp_path, tiny_files):
    # This is the point of relative paths: copy a whole workspace to another disk or
    # another computer and nothing needs fixing.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.move(tiny_files, workspace / "data")
    create_project(workspace / "projects", "moved", images=workspace / "data" / "images")
    workspace.rename(tmp_path / "elsewhere")

    cfg = load_project(tmp_path / "elsewhere" / "projects" / "moved")
    assert cfg.images_dir == tmp_path / "elsewhere" / "data" / "images"


def test_relative_arguments_are_resolved_against_the_current_directory(
        tmp_path, tiny_files, monkeypatch):
    # The command line passes paths such as "data/cariesxrays/images", relative to where
    # the command is run (not to the project folder).
    monkeypatch.chdir(tmp_path)
    cfg = create_project(Path("projects"), "p", images=Path("tiny_files/images"))
    assert cfg.dir == tmp_path / "projects" / "p"
    assert cfg.images_dir == tiny_files / "images"


def test_paths_with_spaces_and_accents_survive_the_yaml_round_trip(tmp_path, tiny_files):
    folder = (tmp_path / "Imagens clínicas do estudo" / "radiografias panorâmicas"
              / "originais em PNG")
    shutil.copytree(tiny_files / "images", folder)
    cfg = create_project(tmp_path / "projects", "acentos", images=folder)
    assert cfg.images_dir == folder
    assert load_project(cfg.dir) == cfg
    # The path is longer than 80 columns; it must still sit on one line, not be folded in two.
    keys = [line.split(":")[0] for line in yaml_body(cfg.dir)]
    assert keys == ["name", "images_dir", "export_dir"]


# --------------------------------------------------------------------------- names


@pytest.mark.parametrize("bad", ["bad name!", "../x", "", "x" * 65, "Cárie", "ok\n", ".."])
def test_bad_name_rejected(tmp_path, tiny_files, bad):
    with pytest.raises(ProjectError, match="project name"):
        create_project(tmp_path / "projects", bad, images=tiny_files / "images")
    assert not (tmp_path / "projects").exists()  # nothing was created, "../x" included
    assert not list(tmp_path.rglob("project.yaml"))


# "null", "yes" and "123" are valid names that YAML would read back as None, True and a number
# unless they are quoted when written; the round trip proves they come back as text.
@pytest.mark.parametrize("good", ["x", "x" * 64, "Caries_Xrays-2", "123", "null", "yes"])
def test_valid_names_accepted(tmp_path, tiny_files, good):
    cfg = create_project(tmp_path / "projects", good, images=tiny_files / "images")
    assert cfg.name == good
    assert cfg.dir == tmp_path / "projects" / good
    assert load_project(cfg.dir) == cfg


def test_existing_project_rejected(tmp_path, tiny_files):
    root = tmp_path / "projects"
    create_project(root, "CariesXrays", images=tiny_files / "images")
    yaml_path = root / "CariesXrays" / "project.yaml"
    before = yaml_path.read_text()

    with pytest.raises(ProjectError, match="already exists"):
        create_project(root, "CariesXrays", images=tiny_files / "images",
                       boxes=tiny_files / "boxes.json")
    assert yaml_path.read_text() == before  # the first project was left untouched


def test_a_leftover_folder_counts_as_an_existing_project(tmp_path, tiny_files):
    # A folder with old state/ in it must never be silently adopted by a new project:
    # the old annotations would show up in it.
    (tmp_path / "projects" / "old" / "state").mkdir(parents=True)
    with pytest.raises(ProjectError, match="already exists"):
        create_project(tmp_path / "projects", "old", images=tiny_files / "images")


# --------------------------------------------------------------------------- bad input


@pytest.mark.parametrize("missing", ["images", "boxes", "queue"])
def test_create_refuses_inputs_that_do_not_exist(tmp_path, tiny_files, missing):
    inputs = {"images": tiny_files / "images", "boxes": tiny_files / "boxes.json",
              "queue": tiny_files / "splits.json"}
    inputs[missing] = tmp_path / "typo" / "nothing_here"
    with pytest.raises(ProjectError) as err:
        create_project(tmp_path / "projects", "p", **inputs)
    assert str(tmp_path / "typo" / "nothing_here") in str(err.value)
    assert not (tmp_path / "projects").exists()  # a refused project leaves no folder behind


@pytest.mark.parametrize("where", ["another project", "the state of another project",
                                   "the backups of another project", "its own state",
                                   "the projects folder", "a folder with files of its own",
                                   "the export of another project"])
def test_create_refuses_an_export_dir_that_an_export_must_not_replace(
        tmp_path, tiny_files, tiny_project, where):
    # An export replaces its folder as a whole, so a mistyped --export must fail now, with a clear
    # message, and not at the first export, when it would delete what is in the folder.
    root = tiny_project.dir.parent
    own_files = tmp_path / "documents"
    (own_files / "notes.txt").parent.mkdir()
    (own_files / "notes.txt").write_text("mine", encoding="utf-8")
    exported = tmp_path / "tiny_export"
    exported.mkdir()
    (exported / ".annotator-export").write_text('{"project": "tiny"}\n', encoding="utf-8")
    folder = {"another project": tiny_project.dir,
              "the state of another project": tiny_project.state_dir,
              "the backups of another project": tiny_project.dir / "backups",
              "its own state": root / "second" / "state",
              "the projects folder": root,
              "a folder with files of its own": own_files,
              "the export of another project": exported}[where]

    with pytest.raises(ProjectError, match="export_dir"):
        create_project(root, "second", images=tiny_files / "images", export_dir=folder)

    assert not (root / "second").exists()            # nothing was made
    assert (tiny_project.dir / "project.yaml").is_file()
    assert (own_files / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_create_accepts_an_export_dir_that_is_empty(tmp_path, tiny_files):
    (tmp_path / "expert").mkdir()
    cfg = create_project(tmp_path / "projects", "p", images=tiny_files / "images",
                         export_dir=tmp_path / "expert")
    assert cfg.export_dir == tmp_path / "expert"


def test_missing_images_dir_is_reported(tmp_path, tiny_files):
    cfg = create_project(tmp_path / "projects", "p", images=tiny_files / "images")
    shutil.rmtree(tiny_files / "images")  # e.g. the external disk with the data was removed
    with pytest.raises(ProjectError) as err:
        load_project(cfg.dir)
    assert str(tiny_files / "images") in str(err.value)


@pytest.mark.parametrize("text, expected", [
    ("images_dir: [unclosed", "not valid YAML"),
    ("", "key: value"),
    ("- images\n- boxes\n", "key: value"),
    ("name: p\n", "images_dir is required"),
    ("images_dir: 5\n", "images_dir must be a path"),
    ("name: other\nimages_dir: images\n", "must match the folder name"),
    ("images_dir: images\nboxes_file: nope.json\n", "boxes_file does not exist"),
    ("images_dir: images\nqueue_order: test,train\n", "queue_order must be a list"),
    ("images_dir: images\nbox_file: boxes.json\n", "unknown setting.*box_file"),
])
def test_invalid_project_yaml_is_reported(tmp_path, text, expected):
    (tmp_path / "p" / "images").mkdir(parents=True)
    (tmp_path / "p" / "project.yaml").write_text(text)
    with pytest.raises(ProjectError, match=expected) as err:
        load_project(tmp_path / "p")
    assert str(tmp_path / "p" / "project.yaml") in str(err.value)  # says which file is wrong


def test_loading_a_folder_that_is_not_a_project(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ProjectError, match=r"project\.yaml"):
        load_project(tmp_path / "empty")


# --------------------------------------------------------------------------- listing


def test_list_projects_sorted(tmp_path, tiny_files):
    root = tmp_path / "projects"
    created = {name: create_project(root, name, images=tiny_files / "images")
               for name in ["gamma", "alpha", "beta"]}
    (root / "not_a_project").mkdir()  # a folder without project.yaml is skipped
    (root / ".secret").write_text("not a folder either")  # so is a plain file

    assert list_projects(root) == [created["alpha"], created["beta"], created["gamma"]]


def test_list_projects_of_a_missing_root_is_empty(tmp_path):
    assert list_projects(tmp_path / "no_projects_yet") == []


def test_list_projects_does_not_hide_a_broken_project(tmp_path, tiny_files):
    root = tmp_path / "projects"
    create_project(root, "fine", images=tiny_files / "images")
    (root / "broken").mkdir()
    (root / "broken" / "project.yaml").write_text("images_dir: [unclosed")

    with pytest.raises(ProjectError, match="broken"):
        list_projects(root)


# --------------------------------------------------------------------------- the tolerant listing
# The server uses iter_projects, not list_projects: one project with a typo in its project.yaml
# must show up as broken, with its message, and must not take the healthy projects down with it.


def test_iter_projects_lists_healthy_and_broken_projects_side_by_side(tmp_path, tiny_files):
    root = tmp_path / "projects"
    alpha = create_project(root, "alpha", images=tiny_files / "images")
    zeta = create_project(root, "zeta", images=tiny_files / "images")
    (root / "broken").mkdir()
    (root / "broken" / "project.yaml").write_text("images_dir: gone\n")

    found = iter_projects(root)

    assert [entry.name for entry in found] == ["alpha", "broken", "zeta"]   # by name, as a whole
    assert found[0] == alpha and found[2] == zeta
    assert isinstance(found[1], BrokenProject)
    assert "images_dir does not exist" in found[1].error
    assert str(root / "broken" / "project.yaml") in found[1].error       # it names the file


@pytest.mark.parametrize("content, complaint", [
    ("images_dir: [unclosed", "not valid YAML"),
    ("- just\n- a list\n", "key: value"),
    ("images_dir: images\nbox_file: typo.json\n", "unknown setting"),
])
def test_iter_projects_reports_every_kind_of_broken_project_as_data(tmp_path, content, complaint):
    root = tmp_path / "projects"
    (root / "oops").mkdir(parents=True)
    (root / "oops" / "project.yaml").write_text(content)

    [entry] = iter_projects(root)

    assert entry == BrokenProject(name="oops", error=entry.error)
    assert complaint in entry.error


def test_iter_projects_reports_a_folder_whose_name_is_not_allowed(tmp_path, tiny_files):
    root = tmp_path / "projects"
    (root / "my project").mkdir(parents=True)               # a space is not allowed in a name
    (root / "my project" / "project.yaml").write_text(f"images_dir: {tiny_files / 'images'}\n")

    [entry] = iter_projects(root)

    assert entry.name == "my project" and "invalid project name" in entry.error


def test_iter_projects_skips_what_is_not_a_project_and_a_missing_root(tmp_path, tiny_files):
    root = tmp_path / "projects"
    only = create_project(root, "only", images=tiny_files / "images")
    (root / "not_a_project").mkdir()                        # no project.yaml
    (root / ".secret").write_text("the server's secret")    # a plain file

    assert iter_projects(root) == [only]
    assert iter_projects(tmp_path / "no_projects_yet") == []


def test_list_projects_and_iter_projects_agree_when_every_project_is_healthy(tiny_project,
                                                                            plain_project):
    root = tiny_project.dir.parent
    assert iter_projects(root) == list_projects(root) == [plain_project, tiny_project]


# --------------------------------------------------------------------------- unreadable paths
# A file or folder that the operating system will not let the program look at ("permission
# denied") is a problem of that project, like a typo in its project.yaml, and has to be reported
# the same way: as a ProjectError that names the file. Left alone it is an OSError that goes up
# through every caller and stops the program (the server would die at start for one project).


def test_a_project_yaml_that_cannot_be_read_is_a_project_error(tiny_project, unreadable):
    unreadable(tiny_project.dir / "project.yaml")

    with pytest.raises(ProjectError, match="cannot be read") as error:
        load_project(tiny_project.dir)

    assert str(tiny_project.dir / "project.yaml") in str(error.value)
    assert "Permission denied" in str(error.value)               # and what the system said


def test_iter_projects_lists_a_project_yaml_that_cannot_be_read_as_broken(
        tmp_path, tiny_files, unreadable):
    root = tmp_path / "projects"
    fine = create_project(root, "fine", images=tiny_files / "images")
    locked = create_project(root, "locked", images=tiny_files / "images")
    unreadable(locked.dir / "project.yaml")

    found = iter_projects(root)

    assert found[0] == fine                                      # the others are not affected
    assert isinstance(found[1], BrokenProject) and found[1].name == "locked"
    assert "cannot be read" in found[1].error


def test_list_projects_names_the_project_whose_yaml_cannot_be_read(
        tmp_path, tiny_files, unreadable):
    root = tmp_path / "projects"
    create_project(root, "fine", images=tiny_files / "images")
    locked = create_project(root, "locked", images=tiny_files / "images")
    unreadable(locked.dir / "project.yaml")

    with pytest.raises(ProjectError, match="locked"):            # still strict, and still tidy
        list_projects(root)


def test_a_project_folder_that_cannot_be_looked_into_is_broken_not_ignored_or_a_crash(
        tmp_path, tiny_files, unreadable):
    root = tmp_path / "projects"
    fine = create_project(root, "fine", images=tiny_files / "images")
    locked = create_project(root, "locked", images=tiny_files / "images")
    unreadable(locked.dir)         # nobody can even tell whether there is a project.yaml in it

    found = iter_projects(root)

    assert found[0] == fine
    assert isinstance(found[1], BrokenProject) and found[1].name == "locked"
    assert "cannot be read" in found[1].error
    with pytest.raises(ProjectError, match="locked"):
        list_projects(root)


def test_an_images_folder_that_cannot_be_looked_at_is_a_project_error(
        tmp_path, tiny_files, unreadable):
    # Data on a disk or in a folder that belongs to somebody else: the program is not even allowed
    # to ask whether images_dir exists.
    shelf = tmp_path / "shelf"
    shelf.mkdir()
    shutil.copytree(tiny_files / "images", shelf / "images")
    project = create_project(tmp_path / "projects", "p", images=shelf / "images")
    unreadable(shelf)

    with pytest.raises(ProjectError, match="Permission denied") as error:
        load_project(project.dir)

    assert str(project.dir / "project.yaml") in str(error.value)
    [entry] = iter_projects(tmp_path / "projects")
    assert isinstance(entry, BrokenProject) and "Permission denied" in entry.error


def test_the_unreadable_helper_skips_the_test_when_the_path_stays_readable(
        tmp_path, unreadable, monkeypatch):
    # Root reads a file that has no permissions at all. A test of "permission denied" must not pass
    # for nothing there, so the helper checks that the path really is refused, and skips if not.
    target = tmp_path / "notes.txt"
    target.write_text("still readable", encoding="utf-8")
    monkeypatch.setattr(Path, "chmod", lambda self, mode, **options: None)   # takes nothing away

    with pytest.raises(pytest.skip.Exception, match="not refused access"):
        unreadable(target)


# --------------------------------------------------------------------------- shared fixtures


def test_the_two_fixture_projects_sit_side_by_side_under_one_root(tiny_project, plain_project):
    # The contract the later tasks rely on (isolation tests use both in one test): both
    # projects live in the same projects/ folder, and each has the content described in conftest.
    assert (tiny_project.name, plain_project.name) == ("tiny", "plain")
    assert tiny_project.dir.parent == plain_project.dir.parent
    assert list_projects(tiny_project.dir.parent) == [plain_project, tiny_project]

    assert tiny_project.boxes_file.name == "boxes.json"
    assert tiny_project.queue_file.name == "splits.json"
    assert tiny_project.queue_order == QUEUE_ORDER
    assert (plain_project.boxes_file, plain_project.queue_file, plain_project.queue_order) == (
        None, None, [])
    for project in (tiny_project, plain_project):
        assert sorted(p.name for p in project.images_dir.iterdir()) == [
            "img_a.png", "img_b.png", "img_c.jpg"]
