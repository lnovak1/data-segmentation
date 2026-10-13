"""What ``python -m annotator serve`` prints when it starts: the banner.

The server runs inside a container, and what it prints goes to the container's log. The person who started the
stack reads it with::

    docker compose logs annotator

So the banner is written to be enough to carry on from there without help: the address that the iPad opens, with
a **QR code** of it (point the iPad's camera at the screen instead of typing the address), the address of the
**admin screen**, the **projects** the expert sees with their progress (and the ones that cannot be used, marked),
and how to **stop** the server. For example::

    iPad annotator is running.

      On the iPad, open:
          http://192.168.0.10:8765
      or point the iPad's camera at this:

        <the QR code>

      Admin screen, on this computer:
          http://localhost:8765/admin/

      Projects:
          CariesXrays   3000 images (812 done), 4120 boxes (1203 resolved)
          Dentes        NOT AVAILABLE: 'dentes/images' is not a folder in the data folder

      To stop it: docker compose stop

**Where the iPad's address comes from.** A program in a container cannot find it by itself. The container has
addresses of its own, on a small network that Docker makes for the stack, and the iPad cannot reach those: it
reaches the Mac, and Docker forwards the port to the container. Only the person who set the Mac up knows which
address of the Mac the iPad uses (the one on the Wi-Fi, or the one on Tailscale), so it is a setting:
``ANNOTATOR_PUBLIC_URL`` in ``.env`` (``annotator.settings``). Without it the banner says how to set it, and
shows no QR code, since there is nothing to draw.

**What it never shows: a passcode.** The passcodes are in ``.env``, chosen by the person, and a log is easy to copy
into a message or a bug report. So they are never printed: ``render_banner`` is not even given them.

**The last backup.** When the server has made backups, the banner says when the newest one was ("último backup"):
an old time there means that the automatic backups are not working. The backups arrive with a later step of the
rebuild; until then there is none to tell of, and the line is left out.

``render_banner`` makes the text. It is a pure function: the same arguments always give the same text, which makes
it easy to test. ``print_banner`` writes it, and ``qr_text`` draws the QR code with characters.
"""

import io
import sys
import textwrap
from typing import TextIO

import qrcode

# Colours for a QR code on a terminal: white on black, whatever the theme of the terminal is.
_BLACK_BACKGROUND = "\x1b[48;5;232m"
_WHITE_FOREGROUND = "\x1b[38;5;255m"
_RESET = "\x1b[0m"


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


def render_banner(*, public_url: str | None, port: int, projects: list[dict], last_backup: str | None,
                  colors: bool = False) -> str:
    """The text of the banner.

    ``public_url`` is the address the iPad uses (``ANNOTATOR_PUBLIC_URL``), or ``None`` when it is not set; ``port``
    is the one the server listens on, which is the one of the admin screen's address. ``projects`` are the active
    projects as ``ImageWork.projects()`` lists them: ``{"name", "images_total", "images_done", "boxes_total",
    "boxes_resolved"}`` for one that works and ``{"name", "error"}`` for one that cannot be used now. ``last_backup``
    is when the newest backup was, as the text to show, or ``None`` when there is none to tell of (then the line is
    left out). ``colors`` gives the QR code its own colours, for a terminal (``qr_text``).
    """
    lines = ["", "iPad annotator is running.", ""]

    if public_url:
        lines += ["  On the iPad, open:", f"      {public_url}", "  or point the iPad's camera at this:", "",
                  textwrap.indent(qr_text(public_url, colors=colors).rstrip("\n"), "    ")]
    else:
        lines += ["  The iPad's address is not set. Put it in .env as ANNOTATOR_PUBLIC_URL, for example",
                  "      ANNOTATOR_PUBLIC_URL=http://192.168.0.10:8765",
                  "  (the Mac's address on the Wi-Fi, or on Tailscale), then run docker compose up -d",
                  "  again: it is shown here, with a QR code to point the iPad's camera at."]

    admin = f"http://localhost:{port}/admin/"
    lines += ["", "  Admin screen, on this computer:", f"      {admin}", "", *_project_lines(projects, admin)]
    if last_backup is not None:
        lines += ["", f"  último backup: {last_backup}"]
    lines += ["", "  To stop it: docker compose stop", ""]
    return "\n".join(lines)


def print_banner(*, public_url: str | None, port: int, projects: list[dict], last_backup: str | None,
                 stream: TextIO | None = None) -> None:
    """Write the banner to ``stream``: the standard output unless another is given.

    The standard output is looked up when the banner is printed (``sys.stdout`` at that moment), not when this
    module is loaded, so that whoever replaces it in between (a test that reads what is printed) gets the banner.
    The QR code is coloured only when ``stream`` is a terminal: in a container the output is the log, which is not
    one. The text is flushed at once, so that it reaches the log now and not when the server stops.
    """
    stream = sys.stdout if stream is None else stream
    is_terminal = getattr(stream, "isatty", lambda: False)()
    stream.write(render_banner(public_url=public_url, port=port, projects=projects, last_backup=last_backup,
                               colors=is_terminal))
    stream.flush()


def _project_lines(projects: list[dict], admin: str) -> list[str]:
    """The "Projects:" part of the banner, one line for each project, or where to make the first one."""
    if not projects:
        return [f"  No projects yet. Make one on the admin screen: {admin}"]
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
    return lines
