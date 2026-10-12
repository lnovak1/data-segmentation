"""Tests for ``python -m annotator serve`` and the start-up banner it prints (annotator/banner.py).

The banner is what makes the server usable by a person who is not a programmer: the passcode, the
address to open on the iPad, and a QR code for it. It is built from pure functions, so most of it
is tested without any network: the lookups (``lan_addresses``, ``tailscale_address``) are
replaced by fixed answers, and ``uvicorn.run`` is replaced by a recorder so that ``serve`` can be
run inside a test. One test at the end starts a real server in another process.

The tests are grouped by what they check: finding the addresses, the QR code, the text of the
banner, the ``serve`` command itself, and the real server.
"""

import asyncio
import logging
import re
import signal
import socket
import stat
import subprocess
import sys
import time
import zipfile
from contextlib import closing
from datetime import datetime
from subprocess import CompletedProcess

import httpx
import pytest
import qrcode
import uvicorn
from fastapi import FastAPI

from annotator import banner
from annotator.__main__ import main
from annotator.banner import (
    lan_addresses,
    print_banner,
    qr_text,
    render_banner,
    tailscale_address,
)
from annotator.db import open_db
from annotator.images import queue
from annotator.project import create_project

PROJECTS = [
    {"name": "tiny", "images_total": 3, "images_done": 1, "boxes_total": 4, "boxes_resolved": 2},
    {"name": "broken", "error": "images_dir does not exist: /nowhere"},
]


# --------------------------------------------------------------------------- the LAN addresses


def test_lan_addresses_keeps_the_real_ones_with_the_main_one_first(monkeypatch):
    monkeypatch.setattr(banner, "_outgoing_address", lambda: "192.168.1.20")
    monkeypatch.setattr(banner, "_hostname_addresses", lambda: [
        "127.0.0.1",               # this computer only
        "192.168.64.1",            # another interface: kept, after the main one
        "192.168.1.20",            # the main one again: listed once
        "169.254.9.9",             # self-assigned: the network gave no address
        "100.101.102.103",         # Tailscale: it has its own line
        "10.0.0.7",
        "0.0.0.0",
        "not an address",
        "fe80::1",                 # IPv6: the URLs are IPv4
    ])

    assert lan_addresses() == ["192.168.1.20", "192.168.64.1", "10.0.0.7"]


def test_a_campus_network_that_hands_out_public_addresses_still_has_a_lan_address(monkeypatch):
    # Not every network is 192.168.x.x: some give every computer a public IPv4 address.
    monkeypatch.setattr(banner, "_outgoing_address", lambda: "143.107.1.2")
    monkeypatch.setattr(banner, "_hostname_addresses", lambda: [])

    assert lan_addresses() == ["143.107.1.2"]


def test_lan_addresses_works_from_the_hostname_alone(monkeypatch):
    monkeypatch.setattr(banner, "_outgoing_address", lambda: None)
    monkeypatch.setattr(banner, "_hostname_addresses", lambda: ["172.20.5.5"])

    assert lan_addresses() == ["172.20.5.5"]


def test_a_computer_with_no_network_has_no_lan_address_and_nothing_raises(monkeypatch):
    def no_network(*args, **kwargs):
        raise OSError("Network is unreachable")

    monkeypatch.setattr(banner.socket, "socket", no_network)
    monkeypatch.setattr(banner.socket, "gethostbyname_ex", no_network)

    assert lan_addresses() == []


def test_the_real_lookup_gives_plain_ipv4_addresses_whatever_the_network_is():
    for address in lan_addresses():
        assert re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", address)
        assert not address.startswith(("127.", "169.254."))


# --------------------------------------------------------------------------- Tailscale


def test_the_tailscale_address_is_asked_of_the_tailscale_program(monkeypatch):
    calls = []

    def fake_run(command, **options):
        calls.append((command, options))
        return CompletedProcess(command, 0, stdout="100.101.102.103\n", stderr="")

    monkeypatch.setattr(banner.subprocess, "run", fake_run)

    assert tailscale_address() == "100.101.102.103"
    [(command, options)] = calls
    assert command == ["tailscale", "ip", "-4"]
    assert options["timeout"] == 2                   # a stuck program must not hold the start-up


@pytest.mark.parametrize("outcome", [
    FileNotFoundError("tailscale"),                      # not installed
    PermissionError("tailscale"),
    subprocess.TimeoutExpired("tailscale", 2),           # installed, but not answering
    CompletedProcess(["tailscale"], 1, stdout="", stderr="Tailscale is stopped."),
    CompletedProcess(["tailscale"], 0, stdout="", stderr=""),
    CompletedProcess(["tailscale"], 0, stdout="not an address\n", stderr=""),
    CompletedProcess(["tailscale"], 0, stdout="fd7a:115c::1\n", stderr=""),     # not IPv4
])
def test_without_a_working_tailscale_there_is_simply_no_tailscale_address(monkeypatch, outcome):
    def fake_run(command, **options):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(banner.subprocess, "run", fake_run)

    assert tailscale_address() is None


def test_only_the_first_line_of_the_tailscale_answer_counts(monkeypatch):
    monkeypatch.setattr(banner.subprocess, "run", lambda command, **options: CompletedProcess(
        command, 0, stdout="100.64.0.9\n100.64.0.10\n", stderr=""))

    assert tailscale_address() == "100.64.0.9"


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


# --------------------------------------------------------------------------- the banner text


def banner_for(**options):
    options = {"passcode": "483920", "host": "0.0.0.0", "port": 8765, "lan": ["192.168.1.20"],
               "tailscale": None, "projects": PROJECTS, "qr": "<QR>", **options}
    return render_banner(**options)


def test_the_banner_shows_the_passcode_and_every_address_to_open():
    text = banner_for(lan=["192.168.1.20", "10.0.0.7"], tailscale="100.101.102.103", qr="<QR>")

    assert re.search(r"Passcode:\s+483920\b", text)
    for url in ("http://192.168.1.20:8765", "http://10.0.0.7:8765",
                "http://100.101.102.103:8765", "http://localhost:8765"):
        assert url in text
    assert text.index("192.168.1.20") < text.index("10.0.0.7") < text.index("100.101.102.103")
    assert "<QR>" in text


def test_the_banner_uses_the_port_it_is_given():
    assert "http://192.168.1.20:9001" in banner_for(port=9001)


def test_without_a_tailscale_address_the_banner_does_not_mention_tailscale():
    assert "ailscale" not in banner_for(tailscale=None)


def test_without_a_lan_address_the_banner_says_so_and_has_no_qr_code():
    text = banner_for(lan=[], tailscale=None, qr=None)

    assert "No network address was found" in text
    assert "http://localhost:8765" in text               # this computer still works
    assert "<QR>" not in text and "█" not in text


def test_the_banner_lists_the_projects_and_the_ones_that_are_broken():
    text = banner_for()

    assert re.search(r"tiny\s+3 images \(1 done\), 4 boxes \(2 resolved\)", text)
    assert re.search(r"broken\s+NOT AVAILABLE: images_dir does not exist: /nowhere", text)


def test_a_project_without_boxes_is_listed_without_box_numbers():
    text = banner_for(projects=[{"name": "plain", "images_total": 3, "images_done": 0,
                                 "boxes_total": 0, "boxes_resolved": 0}])

    assert re.search(r"plain\s+3 images \(0 done\)\s*$", text, re.MULTILINE)


def test_the_banner_tells_how_to_make_a_project_when_there_are_none():
    assert "new-project" in banner_for(projects=[])


def test_a_server_that_listens_on_one_address_only_shows_that_address():
    text = banner_for(host="127.0.0.1", lan=["192.168.1.20"], tailscale="100.101.102.103",
                      qr=None)

    assert "http://127.0.0.1:8765" in text
    assert "192.168.1.20" not in text and "100.101.102.103" not in text


def test_the_banner_ends_with_how_to_stop_it():
    assert banner_for().rstrip().endswith("Ctrl+C to stop.")


def test_the_banner_says_under_each_project_when_its_last_backup_was():
    text = banner_for(projects=[{**PROJECTS[0], "last_backup": datetime(2026, 10, 12, 18, 15, 7)},
                                {**PROJECTS[1], "last_backup": None}])

    assert re.search(r"\n\s+tiny\s+3 images[^\n]*\n\s+último backup: 2026-10-12 18:15\n", text)
    assert re.search(r"\n\s+broken\s+NOT AVAILABLE[^\n]*\n\s+último backup: nenhum\n", text)


def test_print_banner_looks_up_the_addresses_and_makes_the_qr_of_the_first(monkeypatch, capsys):
    monkeypatch.setattr(banner, "lan_addresses", lambda: ["192.168.1.20", "10.0.0.7"])
    monkeypatch.setattr(banner, "tailscale_address", lambda: "100.101.102.103")
    made = []
    monkeypatch.setattr(banner, "qr_text", lambda url, **options: made.append(url) or "<QR>")

    print_banner(passcode="483920", host="0.0.0.0", port=8765, projects=PROJECTS)

    out = capsys.readouterr().out
    assert made == ["http://192.168.1.20:8765"]
    assert "483920" in out and "http://100.101.102.103:8765" in out and "<QR>" in out


def test_print_banner_does_not_even_look_at_the_network_for_a_single_address(monkeypatch, capsys):
    def must_not_be_called():
        raise AssertionError("the network was looked at")

    monkeypatch.setattr(banner, "lan_addresses", must_not_be_called)
    monkeypatch.setattr(banner, "tailscale_address", must_not_be_called)

    print_banner(passcode="1", host="127.0.0.1", port=8765, projects=[])

    assert "http://127.0.0.1:8765" in capsys.readouterr().out


def test_print_banner_survives_a_computer_with_no_network(monkeypatch, capsys):
    monkeypatch.setattr(banner, "lan_addresses", lambda: [])
    monkeypatch.setattr(banner, "tailscale_address", lambda: None)

    print_banner(passcode="483920", host="0.0.0.0", port=8765, projects=PROJECTS)

    assert "No network address was found" in capsys.readouterr().out


@pytest.mark.parametrize("is_terminal", [True, False])
def test_print_banner_asks_for_colours_only_when_it_writes_to_a_terminal(monkeypatch, is_terminal):
    monkeypatch.setattr(banner, "lan_addresses", lambda: ["192.168.1.20"])
    monkeypatch.setattr(banner, "tailscale_address", lambda: None)
    asked = []
    monkeypatch.setattr(banner, "qr_text", lambda url, **options: asked.append(options) or "<QR>")

    class Out:
        def write(self, text):
            pass

        def flush(self):
            pass

        def isatty(self):
            return is_terminal

    print_banner(passcode="1", host="0.0.0.0", port=8765, projects=[], out=Out())

    assert asked == [{"colors": is_terminal}]


def test_print_banner_writes_where_it_is_told_and_flushes(monkeypatch):
    monkeypatch.setattr(banner, "lan_addresses", lambda: ["192.168.1.20"])
    monkeypatch.setattr(banner, "tailscale_address", lambda: None)

    class Out:
        def __init__(self):
            self.text, self.flushed = "", False

        def write(self, text):
            self.text += text

        def flush(self):
            self.flushed = True

        def isatty(self):
            return False

    out = Out()
    print_banner(passcode="483920", host="0.0.0.0", port=8765, projects=[], out=out)

    assert "483920" in out.text and "█" in out.text
    assert out.flushed                       # the banner must appear at once even when piped


# --------------------------------------------------------------------------- the serve command


@pytest.fixture
def served(monkeypatch):
    """Run ``serve`` without a server: ``uvicorn.run`` records its call, the network answers fixed
    things. The fixture is the list of calls, each ``(app, options)``."""
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: calls.append((app, options)))
    monkeypatch.setattr(banner, "lan_addresses", lambda: ["192.168.1.20"])
    monkeypatch.setattr(banner, "tailscale_address", lambda: None)
    return calls


def login_status(app, passcode):
    """The status of ``POST /api/login`` with this passcode, asked of the app without a network."""
    async def ask():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as browser:
            response = await browser.post("/api/login",
                                          json={"passcode": passcode, "annotator": "pai"})
            return response.status_code

    return asyncio.run(ask())


def test_serve_prints_the_passcode_and_the_address_and_starts_the_server(
        tiny_project, served, capsys, monkeypatch):
    monkeypatch.setattr("annotator.server.WRONG_PASSCODE_DELAY", 0)

    code = main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "4321",
                 "--port", "9001"])

    assert code == 0
    [(app, options)] = served
    assert isinstance(app, FastAPI)
    assert (options["host"], options["port"]) == ("0.0.0.0", 9001)    # reachable from the iPad
    out = capsys.readouterr().out
    assert re.search(r"Passcode:\s+4321\b", out)
    assert "http://192.168.1.20:9001" in out
    assert login_status(app, "4321") == 200 and login_status(app, "0000") == 401


def test_serve_ignores_spaces_around_the_passcode(tiny_project, served, capsys, monkeypatch):
    monkeypatch.setattr("annotator.server.WRONG_PASSCODE_DELAY", 0)

    main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "  4321 "])

    [(app, options)] = served
    assert "\n  Passcode:  4321\n" in capsys.readouterr().out
    assert login_status(app, "4321") == 200 and login_status(app, " 4321 ") == 200


def test_serve_makes_a_six_digit_passcode_when_none_is_given(
        tiny_project, served, capsys, monkeypatch):
    monkeypatch.setattr("annotator.server.WRONG_PASSCODE_DELAY", 0)

    main(["serve", "--root", str(tiny_project.dir.parent)])

    [(app, options)] = served
    assert options["port"] == 8765                                    # the default port
    [passcode] = re.findall(r"Passcode:\s+(\d{6})\b", capsys.readouterr().out)
    assert login_status(app, passcode) == 200


def test_the_random_passcodes_are_not_always_the_same(tiny_project, served, capsys):
    seen = set()
    for _ in range(5):
        main(["serve", "--root", str(tiny_project.dir.parent)])
        seen.update(re.findall(r"Passcode:\s+(\d{6})\b", capsys.readouterr().out))

    assert len(seen) > 1


def test_serve_registers_the_images_of_every_project_before_it_starts(
        tiny_project, plain_project, served):
    main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"])

    with closing(open_db(tiny_project)) as conn:
        assert queue(conn) == ["img_c", "img_a", "img_b"]
    with closing(open_db(plain_project)) as conn:
        assert queue(conn) == ["img_a", "img_b", "img_c"]


def test_serve_backs_up_every_project_that_works_when_it_starts(tiny_project, plain_project,
                                                                served, capsys):
    broken = tiny_project.dir.parent / "broken"
    broken.mkdir()
    (broken / "project.yaml").write_text("images_dir: nowhere\n", encoding="utf-8")

    assert main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"]) == 0

    out = capsys.readouterr().out
    for cfg in (tiny_project, plain_project):
        [made] = (cfg.dir / "backups").glob("*.zip")
        assert re.fullmatch(r"auto-\d{8}-\d{6}\.zip", made.name)
        with zipfile.ZipFile(made) as archive:
            assert "annotations.sqlite" in archive.namelist()
        when = datetime.strptime(made.name[len("auto-"):-len(".zip")], "%Y%m%d-%H%M%S")
        assert re.search(rf"\n\s+{cfg.name}\s+3 images[^\n]*\n\s+último backup: "
                         rf"{when:%Y-%m-%d %H:%M}\n", out)
    assert not (broken / "backups").exists()                # a broken project is left alone
    assert re.search(r"\n\s+broken\s+NOT AVAILABLE[^\n]*\n\s+último backup: nenhum\n", out)
    assert len(served) == 1


def test_a_backup_that_fails_is_one_warning_and_the_server_starts_all_the_same(
        tiny_project, plain_project, served, capsys, caplog):
    (tiny_project.dir / "backups").write_text("a file where the folder should be")

    code = main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"])

    assert code == 0 and len(served) == 1
    [warning] = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert "tiny" in warning.getMessage() and "\n" not in warning.getMessage()
    assert len(list((plain_project.dir / "backups").glob("auto-*.zip"))) == 1   # the others are made
    assert re.search(r"\n\s+tiny\s+3 images[^\n]*\n\s+último backup: nenhum\n",
                     capsys.readouterr().out)


def test_serve_keeps_its_secret_in_the_projects_folder_between_runs(tiny_project, served):
    root = tiny_project.dir.parent
    secret = root / ".secret"
    assert not secret.exists()

    main(["serve", "--root", str(root), "--passcode", "1"])
    first = secret.read_bytes()
    main(["serve", "--root", str(root), "--passcode", "1"])

    assert len(first) == 32 and secret.read_bytes() == first          # a restart keeps the sessions
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600


def test_serve_starts_even_when_a_project_is_broken_and_says_which(
        tiny_project, served, capsys):
    broken = tiny_project.dir.parent / "broken"
    broken.mkdir()
    (broken / "project.yaml").write_text("images_dir: nowhere\n", encoding="utf-8")

    code = main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"])

    assert code == 0 and len(served) == 1
    out = capsys.readouterr().out
    assert re.search(r"broken\s+NOT AVAILABLE: .*images_dir does not exist", out)
    assert re.search(r"tiny\s+3 images \(0 done\), 3 boxes \(0 resolved\)", out)


def test_serve_starts_even_when_a_project_yaml_cannot_be_read(
        tiny_project, tiny_files, served, capsys, unreadable):
    root = tiny_project.dir.parent
    locked = create_project(root, "locked", images=tiny_files / "images")
    unreadable(locked.dir / "project.yaml")

    code = main(["serve", "--root", str(root), "--passcode", "1"])      # (it used to traceback)

    assert code == 0 and len(served) == 1
    out = capsys.readouterr().out
    assert re.search(r"locked\s+NOT AVAILABLE: .*cannot be read", out)
    assert re.search(r"tiny\s+3 images \(0 done\)", out)


def test_serve_with_no_projects_yet_starts_and_says_how_to_make_one(tmp_path, served, capsys):
    root = tmp_path / "projects"
    root.mkdir()

    code = main(["serve", "--root", str(root), "--passcode", "1"])

    assert code == 0 and len(served) == 1
    assert "new-project" in capsys.readouterr().out


def test_serve_does_not_crash_when_the_network_has_no_address(
        tiny_project, served, capsys, monkeypatch):
    monkeypatch.setattr(banner, "lan_addresses", lambda: [])

    code = main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"])

    assert code == 0 and len(served) == 1
    assert "No network address was found" in capsys.readouterr().out


def test_serve_shows_the_tailscale_address_when_there_is_one(
        tiny_project, served, capsys, monkeypatch):
    monkeypatch.setattr(banner, "tailscale_address", lambda: "100.101.102.103")

    main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"])

    assert "http://100.101.102.103:8765" in capsys.readouterr().out


def test_serve_on_one_address_shows_only_that_address(tiny_project, served, capsys):
    main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1",
          "--host", "127.0.0.1"])

    [(app, options)] = served
    assert options["host"] == "127.0.0.1"
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8765" in out and "192.168.1.20" not in out


def test_serve_stops_quietly_on_ctrl_c(tiny_project, monkeypatch, capsys):
    def interrupted(app, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn, "run", interrupted)
    monkeypatch.setattr(banner, "lan_addresses", lambda: [])
    monkeypatch.setattr(banner, "tailscale_address", lambda: None)

    code = main(["serve", "--root", str(tiny_project.dir.parent), "--passcode", "1"])

    assert code == 0
    captured = capsys.readouterr()
    assert "Stopped" in captured.out and captured.err == ""


def test_serve_refuses_a_projects_folder_that_does_not_exist(tmp_path, served, capsys):
    root = tmp_path / "projcts"                  # a typo, perhaps: nothing should be made for it

    code = main(["serve", "--root", str(root), "--passcode", "1"])

    assert code == 1 and served == []
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "new-project" in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""
    assert not root.exists()


@pytest.mark.parametrize("options", [
    ["--passcode", ""], ["--passcode", "   "],
    ["--port", "0"], ["--port", "65536"], ["--port", "-1"], ["--port", "http"],
])
def test_serve_refuses_a_blank_passcode_and_a_port_that_does_not_exist(
        tiny_project, served, capsys, options):
    with pytest.raises(SystemExit) as exit_info:
        main(["serve", "--root", str(tiny_project.dir.parent), *options])

    assert exit_info.value.code == 2             # argparse's "usage error" status
    assert served == []
    assert options[0] in capsys.readouterr().err


def test_serve_is_listed_in_the_help_with_its_options(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["serve", "--help"])

    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    for option in ("--root", "--host", "--port", "--passcode", "8765", "0.0.0.0"):
        assert option in text


# --------------------------------------------------------------------------- the real server


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until_listening(port, process, seconds=30):
    """Wait for the server process to accept connections; stop at once if it died."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"the server stopped by itself:\n{process.stdout.read()}\n"
                        f"{process.stderr.read()}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    pytest.fail(f"nothing listened on port {port} after {seconds} s")


def test_python_dash_m_annotator_serve_starts_a_server_that_answers(tiny_project, tmp_path):
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "annotator", "serve", "--root", str(tiny_project.dir.parent),
         "--host", "127.0.0.1", "--port", str(port), "--passcode", "4321"],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_until_listening(port, process)
        # A real browser stand-in over a real socket: the cookie goes through the real
        # Set-Cookie and Cookie headers, as it does from the iPad.
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as browser:
            assert browser.get("/api/projects").status_code == 401
            assert browser.post("/api/login", json={"passcode": "0000",
                                                    "annotator": "pai"}).status_code == 401
            login = browser.post("/api/login", json={"passcode": "4321", "annotator": "pai"})
            assert login.status_code == 200
            projects = browser.get("/api/projects").json()
            assert [project["name"] for project in projects] == ["tiny"]
            assert projects[0]["images_total"] == 3
            picture = browser.get("/api/projects/tiny/images/img_a/display.png")
            assert picture.status_code == 200 and picture.headers["content-type"] == "image/png"
    finally:
        process.terminate()
        try:
            out, err = process.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            out, err = process.communicate()
            pytest.fail(f"the server did not stop when asked to:\n{out}\n{err}")

    assert re.search(r"Passcode:\s+4321\b", out)
    assert f"http://127.0.0.1:{port}" in out
    # uvicorn shuts down properly and then lets the signal take the process, so the status is
    # either 0 or "ended by SIGTERM". A crash would be neither.
    assert process.returncode in (0, -signal.SIGTERM), err
    assert "Traceback" not in err
