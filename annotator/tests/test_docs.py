"""Tests for the documents: ``README.md``, ``docs/ipad_checklist.md`` and ``docs/guia_especialista.md``.

A document that says to run a command that does not exist, or links to a picture that is not
there, is worse than no document: the person who follows it is stuck, and cannot tell why. So the
tests read the documents the way a person does and check what can be checked by machine:

* every command of the program written in them is one the program accepts (it is given to the
  real argument parser). A command is written in one of two ways, and both are found:

      docker compose exec annotator python -m annotator backup      python -m annotator, whatever comes
      annotator/.venv/bin/python -m annotator --help                 before it
      docker compose run --rm annotator restore backups/<file>       a fresh container of the service,
                                                                     whose entry point is python -m annotator

* the README gives the settings of the real project, which are made on the admin screen;
* the scripts they name are there, and so is every file they link to or show.

(What the guide says in the app's own words is checked by ``tests/js/docs.test.mjs``, which can
read the texts of ``web/js/i18n.js``.)
"""

import re
import shlex
from pathlib import Path

import pytest

from annotator.interfaces.cli import build_parser

ANNOTATOR = Path(__file__).resolve().parent.parent
DOCUMENTS = [
    ANNOTATOR / "README.md",
    ANNOTATOR / "docs" / "ipad_checklist.md",
    ANNOTATOR / "docs" / "guia_especialista.md",
]

# The two ways a command of the program is written. What follows the match is the command and its arguments.
MODULE = re.compile(r"\bpython3? -m annotator(?=\s|$)")             # ... python -m annotator <command> ...
SERVICE = re.compile(r"^docker compose run --rm annotator(?=\s|$)")  # docker compose run --rm annotator <command>

COMMANDS = {"serve", "export", "backup", "restore"}


def code_blocks(text: str) -> list[str]:
    """The text of every fenced code block of a Markdown document."""
    return re.findall(r"^```[^\n]*\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def written_commands(text: str) -> list[str]:
    """Every command of the program in a document, each as one line.

    They are in code blocks (a line ending in a backslash goes on in the next one) and in
    `inline code`.
    """
    lines = []
    for block in code_blocks(text):
        lines += re.sub(r"\\\n\s*", "", block).splitlines()
    lines += re.findall(r"`([^`\n]+)`", text)
    return [line.strip() for line in lines if MODULE.search(line.strip()) or SERVICE.search(line.strip())]


def arguments_of(command: str) -> list[str]:
    """What follows ``python -m annotator`` (or ``docker compose run --rm annotator``), as the list the parser is given."""
    found = MODULE.search(command) or SERVICE.search(command)
    return shlex.split(command[found.end():])


def all_commands() -> list[tuple[str, str]]:
    return [(document.name, command)
            for document in DOCUMENTS
            for command in written_commands(document.read_text(encoding="utf-8"))]


def test_the_documents_do_name_commands_in_both_ways():
    # (guards the test below against finding nothing, for instance after a change of the wording)
    found = all_commands()
    assert {name for name, _ in found} >= {"README.md"}
    assert any(MODULE.search(command) for _, command in found)
    assert any(SERVICE.search(command) for _, command in found)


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

    assert arguments.command in COMMANDS, document


def test_the_readme_gives_the_real_projects_admin_settings():
    # The real project is made on the admin screen, from these settings, and nowhere else is it written down.
    readme = (ANNOTATOR / "README.md").read_text(encoding="utf-8")

    for setting in ("CariesXrays", "cariesxrays/images", "cariesxrays/boxes.json", "cariesxrays/splits.json",
                    "test_expert_priority, test, val, train"):
        assert setting in readme, setting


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
