"""What ``python -m annotator serve`` tells the person who starts it.

Starting the server is the one technical step of the whole day, so the screen it leaves behind
is meant to be enough to carry on without help: the **passcode** to type on the iPad, the
**addresses** to open (and a **QR code** of the main one, to point the iPad's camera at instead
of typing it), and the list of projects with their progress, with the broken ones marked, and
under each one when its last backup was ("último backup"; ``serve`` makes one as it starts, so
an old date there means that the automatic backup did not work).

The addresses are looked for with the standard library only:

* ``lan_addresses`` are the IPv4 addresses of this computer on its networks (Wi-Fi, cable), the
  one the operating system uses to reach the network first, because the QR code is made from
  the first one. Loopback (``127.x``, this computer only), self-assigned (``169.254.x``, the
  network gave none) and Tailscale's (``100.64.0.0/10``, which has its own line) are left out.
  A network that gives out public addresses is a network all the same, so those are kept.
* ``tailscale_address`` is the address of this computer on the user's Tailscale network, asked of
  the ``tailscale`` program if it is there. Tailscale is optional: no program, no answer in two
  seconds, or an error, simply mean no Tailscale line.

Nothing in here can stop the server from starting: a computer with no network at all gets a
banner that says so. The text is made by ``render_banner`` (a pure function, so it is easy to
test) and written by ``print_banner``.
"""

import io
import ipaddress
import socket
import subprocess
import sys
import textwrap
from typing import TextIO

import qrcode

# The addresses a server listens on when it can be reached from the other devices of the network.
ALL_INTERFACES = ("0.0.0.0", "::", "")

# How long to wait for the ``tailscale`` program, in seconds.
TAILSCALE_TIMEOUT = 2

# Tailscale gives out addresses of the shared address space 100.64.0.0/10 (the "CGNAT" range).
_TAILSCALE_NETWORK = ipaddress.ip_network("100.64.0.0/10")

# Colours for a QR code on a terminal: white on black, whatever the theme of the terminal is.
_BLACK_BACKGROUND = "\x1b[48;5;232m"
_WHITE_FOREGROUND = "\x1b[38;5;255m"
_RESET = "\x1b[0m"


def lan_addresses() -> list[str]:
    """The IPv4 addresses of this computer on its local networks, the main one first. May be empty.

    The main one is the address of the network interface that the operating system would use to
    reach the outside: it is the one the iPad most likely shares a network with. Then come the
    addresses that the computer's own name stands for, which is where a second interface (a
    cable next to the Wi-Fi) shows up. Each address is listed once.
    """
    found: list[str] = []
    for candidate in [_outgoing_address(), *_hostname_addresses()]:
        if candidate and candidate not in found and _is_lan(candidate):
            found.append(candidate)
    return found


def tailscale_address() -> str | None:
    """The IPv4 address of this computer on Tailscale, or ``None`` if there is none to be had.

    It is what ``tailscale ip -4`` prints. Anything that goes wrong (the program is not installed
    or not allowed to run, it does not answer in ``TAILSCALE_TIMEOUT`` seconds, it reports an
    error because Tailscale is stopped, or it prints something that is not an IPv4 address) is
    "no Tailscale".
    """
    try:
        result = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True,
                                timeout=TAILSCALE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    words = result.stdout.split()
    if result.returncode != 0 or not words:
        return None
    try:
        return str(ipaddress.IPv4Address(words[0]))
    except ValueError:
        return None


def qr_text(url: str, *, colors: bool = False) -> str:
    """The QR code of ``url`` drawn with block characters, as several lines of text.

    Each character stands for two rows of the code (the half blocks ``▀`` and ``▄`` and the full
    block ``█``), which makes the picture about as tall as it is wide in a terminal. The light
    parts, margin included, are the solid ones, which is the right way round on a terminal with
    light text on a dark background. With ``colors`` every line is also given its own colours (white
    on black, by the ANSI codes that terminals understand), which makes it right on a light
    terminal too; use it only when the text goes to a terminal, since in a file or a pipe
    the codes would be rubbish.
    """
    code = qrcode.QRCode(border=2)
    code.add_data(url)
    code.make(fit=True)
    plain = io.StringIO()
    code.print_ascii(out=plain, invert=True)
    text = plain.getvalue()
    if not colors:
        return text
    return "".join(f"{_BLACK_BACKGROUND}{_WHITE_FOREGROUND}{line}{_RESET}\n"
                   for line in text.splitlines())


def render_banner(*, passcode: str, host: str, port: int, lan: list[str], tailscale: str | None,
                  projects: list[dict], qr: str | None) -> str:
    """The text of the banner.

    ``host`` and ``port`` are what the server listens on. If it listens on all addresses (the
    usual case) the addresses to open are the ``lan`` ones, the ``tailscale`` one if there is
    one, and ``localhost``; if it listens on a single address, only that one is shown, because
    the others would not work. ``qr`` is the QR code of the first LAN address, if there is one.
    ``projects`` are the entries of ``GET /api/projects`` (``annotator.server.describe_projects``):
    ``{name, images_total, ...}`` or ``{name, error}``; an entry may also have ``last_backup``,
    the time of the project's newest backup (``None`` if it has none), which ``serve`` adds and
    which is shown on a line of its own under the project.
    """
    lines = ["", "iPad annotator is running.", "", f"  Passcode:  {passcode}", ""]

    if host in ALL_INTERFACES:
        if lan:
            lines.append("  Open on the iPad (it must be on the same Wi-Fi):")
            lines += [f"      http://{address}:{port}" for address in lan]
        else:
            lines.append("  No network address was found: is this computer connected to Wi-Fi?")
        if tailscale:
            lines += ["  Over Tailscale:", f"      http://{tailscale}:{port}"]
        lines += ["  On this computer:", f"      http://localhost:{port}"]
    else:
        shown = f"[{host}]" if ":" in host else host            # an IPv6 address has brackets
        lines += ["  Open:", f"      http://{shown}:{port}"]

    if qr:
        lines += ["", "  Point the iPad's camera at this to open the first address:", ""]
        lines.append(textwrap.indent(qr.rstrip("\n"), "    "))

    lines += ["", *_project_lines(projects), "", "  Press Ctrl+C to stop.", ""]
    return "\n".join(lines)


def print_banner(*, passcode: str, host: str, port: int, projects: list[dict],
                 out: TextIO | None = None) -> None:
    """Find the addresses and print the banner to ``out`` (default: the screen).

    Nothing is looked up for a server that listens on a single address. The output is flushed:
    when it is piped (to ``tee``, to a file) the banner must still appear at once, and not
    when the server stops.
    """
    out = sys.stdout if out is None else out
    lan: list[str] = []
    tailscale = None
    if host in ALL_INTERFACES:
        lan, tailscale = lan_addresses(), tailscale_address()
    is_terminal = getattr(out, "isatty", lambda: False)()
    qr = qr_text(f"http://{lan[0]}:{port}", colors=is_terminal) if lan else None
    out.write(render_banner(passcode=passcode, host=host, port=port, lan=lan,
                            tailscale=tailscale, projects=projects, qr=qr))
    out.flush()


def _project_lines(projects: list[dict]) -> list[str]:
    """The "Projects:" part of the banner, one line for each project."""
    if not projects:
        return ["  No projects yet. Make one with:",
                "      python -m annotator new-project NAME --images DIR"]
    width = max(len(project["name"]) for project in projects)
    lines = ["  Projects:"]
    for project in projects:
        if "error" in project:
            what = "NOT AVAILABLE: " + " ".join(project["error"].split())
        else:
            what = f"{project['images_total']} images ({project['images_done']} done)"
            if project["boxes_total"]:
                what += f", {project['boxes_total']} boxes ({project['boxes_resolved']} resolved)"
        lines.append(f"      {project['name']:<{width}}   {what}")
        if "last_backup" in project:
            when = project["last_backup"]
            shown = "nenhum" if when is None else f"{when:%Y-%m-%d %H:%M}"
            lines.append(f"      {'':<{width}}   último backup: {shown}")
    return lines


def _outgoing_address() -> str | None:
    """The address of the interface that would be used to reach the outside, or ``None``.

    A UDP socket that is "connected" sends nothing: connecting only makes the operating system
    choose the route, and so the local address, that a packet to that destination would use.
    The destination does not have to exist. With no route at all (no network) it fails.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
    except OSError:
        return None


def _hostname_addresses() -> list[str]:
    """The IPv4 addresses that the name of this computer stands for (none if it stands for none)."""
    try:
        return socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:                     # socket.gaierror and socket.herror are OSErrors
        return []


def _is_lan(text: str) -> bool:
    """True for an IPv4 address that another device of the network could use to reach this one."""
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    return (address.version == 4 and not address.is_loopback and not address.is_link_local
            and not address.is_unspecified and not address.is_multicast
            and address not in _TAILSCALE_NETWORK)
