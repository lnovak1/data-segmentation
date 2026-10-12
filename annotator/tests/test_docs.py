"""Tests for the documents: ``README.md``, ``docs/ipad_checklist.md`` and ``docs/guia_especialista.md``.

A document that says to run a command that does not exist, or links to a picture that is not
there, is worse than no document: the person who follows it is stuck, and cannot tell why. So the
tests read the documents the way a person does and check what can be checked by machine:

* every ``python -m annotator ...`` command written in them is a command the program accepts
  (it is given to the real argument parser), and the one that creates the real project has the
  arguments it should;
* the scripts they name are there, and so is every file they link to or show.

(What the guide says in the app's own words is checked by ``tests/js/docs.test.mjs``, which can
read the texts of ``web/js/i18n.js``.)
"""

import re
import shlex
from pathlib import Path

import pytest

from annotator.__main__ import build_parser

ANNOTATOR = Path(__file__).resolve().parent.parent
DOCUMENTS = [
    ANNOTATOR / "README.md",
    ANNOTATOR / "docs" / "ipad_checklist.md",
    ANNOTATOR / "docs" / "guia_especialista.md",
]

PYTHON = "annotator/.venv/bin/python"
COMMAND = f"{PYTHON} -m annotator "


def code_blocks(text: str) -> list[str]:
    """The text of every fenced code block of a Markdown document."""
    return re.findall(r"^```[^\n]*\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def written_commands(text: str) -> list[str]:
    """Every ``python -m annotator ...`` command in a document, each as one line.

    They are in code blocks (a line ending in a backslash goes on in the next one) and in
    `inline code`.
    """
    lines = []
    for block in code_blocks(text):
        lines += re.sub(r"\\\n\s*", "", block).splitlines()
    lines += re.findall(r"`([^`\n]+)`", text)
    return [line.strip() for line in lines if line.strip().startswith(COMMAND)]


def arguments_of(command: str) -> list[str]:
    """What follows ``python -m annotator`` in a command, as the list the parser is given."""
    return shlex.split(command)[3:]


def all_commands() -> list[tuple[str, str]]:
    return [(document.name, command)
            for document in DOCUMENTS
            for command in written_commands(document.read_text(encoding="utf-8"))]


def test_the_documents_do_name_commands():
    # (guards the test below against finding nothing, for instance after a change of the wording)
    names = {name for name, _ in all_commands()}
    assert {"README.md", "ipad_checklist.md"} <= names


@pytest.mark.parametrize("document, command", all_commands())
def test_every_written_command_is_accepted_by_the_program(document, command, capsys):
    # parse_args exits (SystemExit) on a command or an option that does not exist; and it also
    # exits, with status 0, after printing the help of "--help".
    words = arguments_of(command)
    if "--help" in words:
        with pytest.raises(SystemExit) as stop:
            build_parser().parse_args(words)
        assert stop.value.code == 0
        assert "usage:" in capsys.readouterr().out
        return

    arguments = build_parser().parse_args(words)

    assert arguments.command in {"new-project", "serve", "export", "backup"}, document


def test_the_command_that_creates_the_real_project_is_the_agreed_one():
    readme = (ANNOTATOR / "README.md").read_text(encoding="utf-8")
    creating = [c for c in written_commands(readme) if "new-project CariesXrays" in c]

    assert len(creating) == 1
    arguments = build_parser().parse_args(arguments_of(creating[0]))
    assert arguments.name == "CariesXrays"
    assert arguments.images == Path("data/cariesxrays/images")
    assert arguments.boxes == Path("data/cariesxrays/boxes.json")
    assert arguments.queue == Path("data/cariesxrays/splits.json")
    assert arguments.queue_order == ["test_expert_priority", "test", "val", "train"]
    assert arguments.export == Path("data/cariesxrays/expert")


def test_the_scripts_the_documents_name_exist():
    named = {path
             for document in DOCUMENTS
             for path in re.findall(r"annotator/scripts/[\w.-]+\.py", document.read_text(encoding="utf-8"))}

    assert {"annotator/scripts/make_dev_project.py", "annotator/scripts/make_icons.py"} <= named
    for path in named:
        # The documents write the path as it is seen from the repository root ("annotator/scripts/x.py").
        # It is looked for inside the annotator folder itself, with that first part dropped, because
        # where the tests run in the Docker image the annotator folder is /app and has nothing above it.
        assert (ANNOTATOR / path.removeprefix("annotator/")).is_file(), path


def test_every_file_a_document_links_to_or_shows_exists():
    problems = []
    for document in DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        # [text](target) and <img src="target">; not web addresses, and not "#" anchors in the page.
        targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
        for target in targets:
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (document.parent / target.split("#")[0]).is_file():
                problems.append(f"{document.name}: {target}")

    assert problems == []


def test_the_guide_shows_every_figure_of_docs_img_and_nothing_is_left_over():
    guide = (ANNOTATOR / "docs" / "guia_especialista.md").read_text(encoding="utf-8")
    shown = set(re.findall(r'src="img/([^"]+)"', guide))
    # The figures are PNGs; anything else there (the .DS_Store that macOS's Finder leaves) is not one.
    present = {path.name for path in (ANNOTATOR / "docs" / "img").glob("*.png")}

    assert shown == present
