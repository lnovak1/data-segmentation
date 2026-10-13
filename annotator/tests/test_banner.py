"""Tests for the banner that ``python -m annotator serve`` prints (``annotator/interfaces/banner.py``).

The banner is what the person who starts the stack reads, with ``docker compose logs annotator``, so it has to be
enough to carry on: the address that the iPad opens and a QR code of it, the admin screen, the projects with their
progress, and how to stop the server. It is made by pure functions, so these tests need no server and no database.

They are grouped by what they check: the QR code (three tests that come from the first version's
``test_serve.py``, unchanged), the text of the banner, and ``print_banner``, which writes it.
"""

import inspect
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import qrcode
from fastapi import FastAPI

from annotator.application.backups import Backups
from annotator.interfaces.banner import backup_time_text, print_banner, qr_text, render_banner
from annotator.interfaces.cli import Runtime, build_parser, serve
from annotator.settings import load_settings

from fakes import FakeBackupRunner, FixedClock

PUBLIC_URL = "http://192.168.0.10:8765"

# What ImageWork.projects() gives: a project that works, with its progress, and one whose images cannot be read.
PROJECTS = [
    {"name": "tiny", "images_total": 3, "images_done": 1, "boxes_total": 4, "boxes_resolved": 2},
    {"name": "broken", "error": "'broken/images' is not a folder in the data folder"},
]


def banner_for(**options) -> str:
    """The banner for the usual case, with whatever ``options`` change."""
    options = {"public_url": PUBLIC_URL, "port": 8765, "projects": PROJECTS, "last_backup": None, **options}
    return render_banner(**options)


# --------------------------------------------------------------------------- the QR code


def test_the_qr_code_is_text_made_of_blocks_and_encodes_the_address(monkeypatch):
    encoded = []
    add_data = qrcode.QRCode.add_data

    def spy(self, data, *args, **kwargs):
        encoded.append(data)
        return add_data(self, data, *args, **kwargs)

    monkeypatch.setattr(qrcode.QRCode, "add_data", spy)

    text = qr_text("http://192.168.1.20:8765")

    assert encoded == ["http://192.168.1.20:8765"]
    lines = text.splitlines()
    assert 10 < len(lines) < 40                          # small enough for a terminal window
    assert len({len(line) for line in lines}) == 1       # a rectangle
    assert set(text) <= set("█▀▄\xa0\n")             # (blanks are no-break spaces)
    assert set(lines[0]) == {"█"}                        # the light margin is drawn solid


def test_a_different_address_is_a_different_picture():
    assert qr_text("http://192.168.1.20:8765") != qr_text("http://10.0.0.7:8765")


def test_on_a_terminal_every_line_of_the_qr_code_brings_its_own_colours():
    # White on black on every line, so that the picture reads right on a light terminal as well.
    # (Without the colours it is only right on a dark one.)
    plain = qr_text("http://192.168.1.20:8765")
    coloured = qr_text("http://192.168.1.20:8765", colors=True)

    start, end = "\x1b[48;5;232m\x1b[38;5;255m", "\x1b[0m"
    lines = coloured.splitlines()
    assert all(line.startswith(start) and line.endswith(end) for line in lines)
    assert "".join(line[len(start):-len(end)] + "\n" for line in lines) == plain


# --------------------------------------------------------------------------- the text of the banner


def test_the_banner_shows_the_public_url_and_its_qr():
    text = banner_for()

    assert PUBLIC_URL in text
    qr_lines = qr_text(PUBLIC_URL).splitlines()
    for line in qr_lines:                                # every line of the code, as it is drawn
        assert line in text
    assert text.index(PUBLIC_URL) < text.index(qr_lines[0])     # the address first, then its picture
    assert "\x1b[" not in text                           # no colours unless they are asked for


def test_without_a_public_url_it_says_how_to_set_one():
    text = banner_for(public_url=None)

    assert "ANNOTATOR_PUBLIC_URL" in text and ".env" in text
    assert "█" not in text                               # no QR code: there is no address to draw
    assert "http://localhost:8765/admin/" in text        # the admin screen is there all the same


def test_the_banner_names_the_admin_screen_on_the_port_it_is_given():
    assert "http://localhost:8765/admin/" in banner_for()
    assert "http://localhost:9001/admin/" in banner_for(port=9001)


def test_the_banner_lists_the_active_projects():
    text = banner_for()

    assert re.search(r"\n\s+tiny\s+3 images \(1 done\), 4 boxes \(2 resolved\)\n", text)
    assert re.search(r"\n\s+broken\s+NOT AVAILABLE: 'broken/images' is not a folder in the data folder\n", text)
    assert text.index("tiny") < text.index("broken")     # in the order they are given (by name)


def test_a_project_without_boxes_is_listed_without_box_numbers():
    text = banner_for(projects=[{"name": "plain", "images_total": 3, "images_done": 0,
                                 "boxes_total": 0, "boxes_resolved": 0}])

    assert re.search(r"plain\s+3 images \(0 done\)\s*$", text, re.MULTILINE)


def test_with_no_project_yet_the_banner_says_where_to_make_one():
    text = banner_for(projects=[], port=9001)

    assert re.search(r"No projects yet\..*http://localhost:9001/admin/", text)


def test_the_banner_shows_the_last_backup_it_is_given():
    assert re.search(r"\n\s+último backup: 2026-10-12 18:15 UTC\n", banner_for(last_backup="2026-10-12 18:15 UTC"))


def test_the_banner_says_nenhum_when_there_is_no_backup_yet():
    # A missing line could be read as "all is well"; v1's banner made a missing or old date the sign that the automatic
    # backup was not working, and the sign has to be there to be read (ruling R31).
    text = banner_for(last_backup=None)

    assert re.search(r"\n\s+último backup: nenhum\n", text)
    assert text.index("Projects:") < text.index("último backup") < text.index("To stop it")      # in its place


def test_a_time_in_the_banner_is_the_utc_minute_with_the_zone_named():
    # `docker compose logs` has no time zone of its own, so the zone is said.
    assert backup_time_text("2026-10-12T18:15:42.999+00:00") == "2026-10-12 18:15 UTC"
    assert backup_time_text("2026-10-12T15:15:00.000-03:00") == "2026-10-12 18:15 UTC"      # the same instant, in UTC
    assert backup_time_text(None) is None                                                   # no backup: nothing to write


def test_the_banner_ends_with_how_to_stop_it():
    assert banner_for().rstrip().endswith("docker compose stop")
    assert banner_for(public_url=None, projects=[]).rstrip().endswith("docker compose stop")


def test_the_banner_never_shows_a_passcode(capsys, tmp_path):
    # serve has every setting at hand, passcodes included; what it prints must not hold any of them.
    secrets = {"ANNOTATOR_PASSCODE": "expert-passcode-4821", "ANNOTATOR_ADMIN_PASSCODE": "admin-passcode-9932",
               "POSTGRES_PASSWORD": "database-password-7710"}
    settings = load_settings({**secrets, "ANNOTATOR_PUBLIC_URL": PUBLIC_URL})
    backups = Backups(FakeBackupRunner(), tmp_path / "backups",
                      FixedClock(datetime(2026, 10, 12, 18, 15, tzinfo=timezone.utc)))
    services = SimpleNamespace(work=SimpleNamespace(projects=lambda: PROJECTS), backups=backups)
    runtime = Runtime(settings=settings, services=services, make_app=FastAPI)

    serve(build_parser().parse_args(["serve"]), runtime, run=lambda app, **options: None)

    printed = capsys.readouterr()
    assert PUBLIC_URL in printed.out                     # (it is the banner that was looked at)
    for value in secrets.values():
        assert value not in printed.out + printed.err
    # Nor can one be handed to the banner: it has no parameter for it.
    for function in (render_banner, print_banner):
        assert not [name for name in inspect.signature(function).parameters if "pass" in name]


# --------------------------------------------------------------------------- print_banner


class Stream:
    """A stand-in for the standard output: it keeps what is written, and says whether it is a terminal."""

    def __init__(self, is_terminal: bool = False):
        self.text, self.flushed, self.is_terminal = "", False, is_terminal

    def write(self, text: str) -> None:
        self.text += text

    def flush(self) -> None:
        self.flushed = True

    def isatty(self) -> bool:
        return self.is_terminal


def test_print_banner_writes_the_banner_where_it_is_told_and_flushes():
    stream = Stream()

    print_banner(public_url=PUBLIC_URL, port=8765, projects=PROJECTS, last_backup=None, stream=stream)

    assert stream.text == banner_for(colors=True)
    assert stream.flushed                    # the banner must reach the log at once, not when the server stops


def test_print_banner_writes_to_the_standard_output_by_default(capsys):
    print_banner(public_url=None, port=8765, projects=[], last_backup=None)

    assert "http://localhost:8765/admin/" in capsys.readouterr().out


def test_print_banner_always_colours_the_qr_code():
    # The banner is read through `docker compose logs`, where the output is not a terminal (isatty() is false) and the
    # colour codes pass through to the terminal that shows the log. Without them the code is drawn with the light
    # parts solid, which is the wrong way round on a light terminal and does not scan (ruling R24).
    on_terminal, in_a_log = Stream(is_terminal=True), Stream(is_terminal=False)

    for stream in (on_terminal, in_a_log):
        print_banner(public_url=PUBLIC_URL, port=8765, projects=[], last_backup=None, stream=stream)

    assert "\x1b[48;5;232m" in on_terminal.text and "\x1b[48;5;232m" in in_a_log.text
    assert on_terminal.text == in_a_log.text


def test_print_banner_does_not_colour_the_text_around_the_qr_code():
    stream = Stream()

    print_banner(public_url=PUBLIC_URL, port=8765, projects=PROJECTS, last_backup="2026-10-12 18:15 UTC", stream=stream)

    text_lines = [line for line in stream.text.splitlines() if "\x1b[" not in line]
    assert any("último backup: 2026-10-12 18:15 UTC" in line for line in text_lines)      # plain, to be read in a log
    assert any(PUBLIC_URL in line for line in text_lines)
