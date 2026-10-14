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
* the scripts they name are there, and so is every file they link to or show;
* the smoke test (``scripts/smoke_test.sh``) is there, is runnable, and every Docker command in it names its own
  Compose project and its own settings, so that it cannot touch the real stack;
* the one command that deletes the database, ``docker compose down -v``, is written only for that smoke project (in
  the documents, the scripts and the Compose file), or as a warning that says "never";
* the README says when the automatic backups are made (at start and every 24 hours) and what to do at the end of a
  working day, and wherever it or ``.env.example`` describes backups written to another disk, it says that the disk
  must be connected before Docker Desktop starts the stack;
* the expert guide asks the expert for nothing technical: the expert opens the address, and whoever looks after the
  computer starts the stack.

(What the guide says in the app's own words is checked by ``tests/js/docs.test.mjs``, which can
read the texts of ``web/js/i18n.js``.)
"""

import re
import shlex
import subprocess
from pathlib import Path

import pytest

from annotator.interfaces.cli import build_parser

ANNOTATOR = Path(__file__).resolve().parent.parent
# The repository root on the Mac. In the Docker image the annotator folder is /app and the folder above it is /, which
# has none of the root files (compose.yaml, .env.example): the tests that look at those do so only where they exist.
REPOSITORY = ANNOTATOR.parent
SCRIPTS = ANNOTATOR / "scripts"
SMOKE_TEST = SCRIPTS / "smoke_test.sh"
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
             for path in re.findall(r"annotator/scripts/[\w.-]+\.(?:py|sh)", document.read_text(encoding="utf-8"))}

    assert {"annotator/scripts/make_dev_project.py", "annotator/scripts/make_icons.py",
            "annotator/scripts/smoke_test.sh"} <= named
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


# --------------------------------------------------------------------------- the smoke test and the dangerous command

# A command that deletes the volumes of a stack, and with them its database: `docker compose`, then `down`, then -v
# (or --volumes, or -v joined to other short flags, such as -fv). The stretches in between leave out the backtick, so
# that a sentence such as "Never add `-v` to `docker compose down`" is not taken for the command.
REMOVES_VOLUMES = re.compile(r"\bcompose\b[^\n`]*?\bdown\b[^\n`]*?(?:\s-[A-Za-z]*v[A-Za-z]*\b|\s--volumes\b)")
# The one project such a command may name. It must not be followed by more of a name: `annotator-smoke2` is another one.
SMOKE_PROJECT = re.compile(r"-p annotator-smoke(?![\w.-])")
# A warning says the command only to forbid it ("Never run `docker compose down -v`").
WARNING = re.compile(r"\b(?:never|nunca)\b", flags=re.IGNORECASE)


def unsafe_volume_removals(text: str) -> list[str]:
    """The commands in ``text`` that delete the volumes of a stack other than the smoke test's, each as one line.

    A command that goes on in the next line (a backslash at the end of the line) is joined first. A line is let
    through when it names the smoke project, or when it is a warning: the command is written after "never".
    """
    problems = []
    for line in re.sub(r"\\\n\s*", " ", text).splitlines():
        found = REMOVES_VOLUMES.search(line)
        if found and not SMOKE_PROJECT.search(line) and not WARNING.search(line[:found.start()]):
            problems.append(line.strip())
    return problems


def compose_commands(script: str) -> list[str]:
    """The commands of a shell script that run ``docker compose`` through ``$DOCKER``, each as one line.

    Comment lines are left out, and a command that goes on in the next line is joined.
    """
    code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))
    code = re.sub(r"\\\n\s*", " ", code)
    return [line.strip() for line in code.splitlines() if re.search(r'\$DOCKER"? compose\b', line)]


def readme_section(title: str) -> str:
    """The text of the README's section ``## <title>``, up to the next ``## `` heading (its ``###`` parts included)."""
    readme = (ANNOTATOR / "README.md").read_text(encoding="utf-8")
    found = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", readme, flags=re.MULTILINE | re.DOTALL)
    assert found, f"the README has no section '## {title}'"
    return found.group(1)


def test_the_smoke_test_script_exists_and_is_executable():
    assert SMOKE_TEST.is_file(), "annotator/scripts/smoke_test.sh is missing"
    assert SMOKE_TEST.stat().st_mode & 0o100, "not executable: chmod +x annotator/scripts/smoke_test.sh"

    script = SMOKE_TEST.read_text(encoding="utf-8")
    assert script.startswith("#!/bin/sh\n"), "the script is POSIX sh, so that it runs on a Mac and in a Linux shell"
    assert re.search(r"^set -eu$", script, flags=re.MULTILINE), "set -eu: an unset variable or a failed step stops it"
    assert "-p annotator-smoke" in script, "the script must run in a Compose project of its own"
    assert re.search(r"^\s*trap\b.*\bEXIT\b", script, flags=re.MULTILINE), "a trap must tear the stack down, however it ends"


def test_the_smoke_test_script_is_valid_sh():
    # `sh -n` reads the script and runs nothing, so a mistake of syntax is found without starting a stack.
    checked = subprocess.run(["sh", "-n", str(SMOKE_TEST)], capture_output=True, text=True, check=False)

    assert checked.returncode == 0, checked.stderr


def test_every_compose_command_of_the_smoke_test_names_its_project_and_its_own_settings():
    # The project name keeps the smoke stack apart from the real one (its containers, volumes and network). The
    # env file gives Compose the three settings it insists on (POSTGRES_PASSWORD, ANNOTATOR_PASSCODE and
    # ANNOTATOR_ADMIN_PASSCODE) and the folders and port of the throwaway stack, and stops it from reading the real
    # .env. A command that lacked either would act on the real stack, or fail to start, so each one says both, on
    # its own line, where a person reading the script can see them.
    commands = compose_commands(SMOKE_TEST.read_text(encoding="utf-8"))

    assert len(commands) >= 4, commands        # at least: up, a check inside the container, the log, the teardown
    for command in commands:
        assert "-p annotator-smoke" in command, command
        assert '--env-file "$WORK/.env"' in command, command


@pytest.mark.parametrize("text", [
    '"$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" down -v',
    '"$DOCKER" compose -p annotator-smoke \\\n    --env-file "$WORK/.env" down -v',      # one command over two lines
    "docker compose -p annotator-smoke down --volumes",
    "**Never run `docker compose down -v`.** It deletes the database.",                   # a warning is not a command
    "# Never `docker compose down -v` on this stack: -v deletes the volumes.",
    "**Nunca rode `docker compose down -v`.**",
    "Never add `-v` to `docker compose down`: it deletes the database.",
    "docker compose down",                                                                # without -v nothing is deleted
    "docker compose stop annotator",
    "docker compose -p annotator-smoke up -d --build --wait --remove-orphans",
    "### After `down -v`",                                                                # a title, not a command
])
def test_these_lines_do_not_delete_the_volumes_of_a_stack_that_is_not_the_smoke_test(text):
    assert unsafe_volume_removals(text) == []


@pytest.mark.parametrize("text", [
    "docker compose down -v",
    "docker compose down --volumes",
    "docker-compose down -v",
    "docker compose down -fv",                                                            # -v joined to another flag
    "docker compose --profile test down -v",
    '"$DOCKER" compose --env-file "$WORK/.env" down -v',                                 # no -p: the default project
    "docker compose -p annotator down -v",
    "docker compose -p annotator-smoke2 down -v",                                        # another project, similar name
    "docker compose -p annotator-smoke-real down -v",
    "docker compose \\\n    down -v",
    "Run `docker compose down -v` to start again.",
])
def test_these_lines_could_delete_the_real_database(text):
    assert unsafe_volume_removals(text) != []


def test_down_with_volumes_appears_only_for_the_smoke_test_project():
    # Spec 13's first risk: `docker compose down -v` deletes the database volume. The one stack it may be used on
    # is the smoke test's own, named in the same command: `-p annotator-smoke`. Everything that a person or a script
    # could copy a command from is looked at: the documents, the scripts, and (where the checkout has them) the
    # Compose file and the settings example, whose comments warn against it.
    root_files = [REPOSITORY / "compose.yaml", REPOSITORY / ".env.example"]
    files = [*DOCUMENTS, *sorted(SCRIPTS.glob("*.sh")), *sorted(SCRIPTS.glob("*.py")),
             *[path for path in root_files if path.is_file()]]

    problems = {file.name: unsafe_volume_removals(file.read_text(encoding="utf-8")) for file in files}

    assert {name: lines for name, lines in problems.items() if lines} == {}
    assert SMOKE_TEST.name in problems          # (guards the test above against not looking at the smoke test)


def test_the_readme_warns_never_to_run_down_with_volumes():
    # The warning is the first mitigation of the biggest risk (the database lives in a volume), so a rewrite of the
    # README must not lose it.
    readme = (ANNOTATOR / "README.md").read_text(encoding="utf-8")

    assert re.search(r"Never run `docker compose down -v`", readme)


# --------------------------------------------------------------------------- the backups: when, and where


def test_the_readme_says_the_automatic_backup_comes_at_start_and_every_24_hours_and_what_to_do_each_day():
    # Ruling R35. The stack is always on (restart: unless-stopped, Docker Desktop at login), so a backup "at every
    # start" alone could be one in weeks: the server also makes one every 24 hours while it runs. The day ends with a
    # manual backup and a copy of backups/ to another disk.
    keeping, backups = readme_section("Keeping it running"), readme_section("Backups and restore")

    for section in (keeping, backups):
        assert re.search(r"when (it|the server) starts and every 24 hours", section)
    assert "**Back up now**" in keeping and 'rsync -a backups/ "/Volumes/' in keeping
    assert "every time the server starts" not in backups            # the table of the kinds of backup said only that


def test_backups_on_another_disk_come_with_the_warning_that_the_disk_must_be_connected():
    # Ruling R37. The backups folder is mounted into the annotator's container: if it is on a disk that is not
    # connected when Docker Desktop starts the stack, the container cannot be made and the expert cannot work. So the
    # README and .env.example recommend the Mac's own disk (and a copy with rsync), and wherever they still describe
    # the other disk, they say it must be connected first. (.env.example is in English and Portuguese, and is only
    # where the repository root is: not in the Docker image of the tests.)
    warning = "must be connected before Docker Desktop starts the stack"
    readme = (ANNOTATOR / "README.md").read_text(encoding="utf-8")
    assert warning in readme_section("Backups and restore") and "ANNOTATOR_BACKUPS_HOST_DIR" in readme

    example = REPOSITORY / ".env.example"
    if example.is_file():
        text = example.read_text(encoding="utf-8")
        assert warning in text and "precisa estar conectado antes de o Docker Desktop iniciar a pilha" in text


def test_the_readmes_tests_section_names_the_docker_runner_and_the_smoke_test():
    section = readme_section("Run the tests")

    assert "docker compose --profile test run --rm --build tests" in section
    assert "annotator/scripts/smoke_test.sh" in section
    assert "ANNOTATOR_TEST_DATABASE_URL" in section
    assert "node --test annotator/tests/js/" in section


def test_the_expert_guide_asks_nothing_technical_of_the_expert():
    # The expert opens the address; whoever looks after the computer starts the stack. So the guide has no command
    # to type and no word of Docker.
    guide = (ANNOTATOR / "docs" / "guia_especialista.md").read_text(encoding="utf-8")

    assert code_blocks(guide) == []
    for word in ("docker", "compose", "python", ".env"):
        assert word not in guide.lower(), word
