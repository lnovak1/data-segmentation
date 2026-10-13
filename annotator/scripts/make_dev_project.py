"""Make the two practice projects the web page is tried on: ``dev`` and ``dev-plain``.

The real project (CariesXrays) is thousands of large X-rays that are not on every computer, and nobody should need
them to see the annotator work. This script makes two small projects from the tiny made-up dataset of
``annotator.devdata`` (three 300 x 200 pictures with a pretend lesion in the middle of each box):

    dev         the pictures, three boxes and the queue of splits.json, in the order of the real project
                (test_expert_priority, test, val, train)
    dev-plain   the same pictures, without boxes and without a queue: the box tools stay hidden and the
                images queue by file name

Two projects, because the page behaves differently with and without boxes (the box overlay, "Next box", "Wrong
box" and the rule that an image is done only when every box is resolved exist only in a project with boxes), and
both ways must be tried.

How it works
------------

The server runs in a container, and this script runs on the Mac, beside it. It works in two steps:

1. **The files.** It writes the dataset into the data folder, ``data/`` at the repository root, which the stack
   shares with the server (read-only, as ``/app/data``)::

       data/dev/          images/img_a.png img_b.png img_c.jpg, boxes.json, splits.json
       data/dev-plain/    images/ only: the same three pictures

2. **The projects.** It asks the running server to make the two projects from those files, the way the admin
   screen does: it logs in with the admin passcode (``POST /api/admin/login``), lists the projects
   (``GET /api/admin/projects``) and asks for each one that is not there yet (``POST /api/admin/projects``). The
   server checks the request and makes the project with the same use case as for the real one (``create_project``,
   ``ProjectSetup.create``).

Why through the server, and not into the database directly? The database is not reachable from the Mac
(``compose.yaml`` publishes no port for it), and the server's image has no ``scripts/`` folder, so this script
cannot run in there either. The admin API is the one door that needs neither, and going through it means the
practice projects are made by the very code that makes the real one.

The requests go through one function, ``call(method, path, body) -> (status, answer)``, which keeps the cookies
between calls, as a browser does (``http_caller`` makes it). ``create_dev_projects`` is given it, so a test can hand
in its own instead of a server.

How to use it
-------------

From the repository root, with the stack running (``docker compose up -d``)::

    annotator/.venv/bin/python annotator/scripts/make_dev_project.py

Then open http://localhost:8765/?desktop=1 and log in with the expert's passcode (``ANNOTATOR_PASSCODE`` in
``.env``). Options::

    --data DIR     where to write the files (default: data/ at the repository root, the stack's ./data)
    --url URL      the server (default: http://localhost:8765)
    --data-only    write the files and stop: no server is needed (the smoke test makes its own projects)

The admin passcode is ``ANNOTATOR_ADMIN_PASSCODE``: from the environment if it is set there, or else from the
``.env`` file at the repository root, the one the stack itself reads.

It is safe to run again. The files are written again (they are always the same), and a project that exists is left
exactly as it is, with its annotations; the output says so. A server that does not answer is one line, and the
files have been written all the same.
"""

import argparse
import http.cookiejar
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from annotator.devdata import make_dev_files

# The repository root: this file is annotator/scripts/make_dev_project.py. Worked out from the place of the file,
# not from the folder the script is run in, so the defaults are the same wherever it is run from.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / "data"                 # the stack's ./data
ENV_FILE = REPO_ROOT / ".env"                     # the stack's settings
DEFAULT_URL = "http://localhost:8765"

PASSCODE_SETTING = "ANNOTATOR_ADMIN_PASSCODE"

# How long one request may take, in seconds. Making a project reads its pictures, which for three small ones is
# quick; a server that takes longer than this is not well.
TIMEOUT = 30

# The groups of splits.json in the order they are worked on, as in the real CariesXrays project. The dev
# splits.json has no "val" group on purpose: the queue has to cope with a group that the file does not have.
QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]

# The two projects, as the admin screen asks for them: the paths are relative to the data folder.
DEV_PROJECTS = (
    {"name": "dev", "images_dir": "dev/images", "boxes_file": "dev/boxes.json", "queue_file": "dev/splits.json",
     "queue_order": QUEUE_ORDER},
    {"name": "dev-plain", "images_dir": "dev-plain/images"},
)

# One request to the server: (method, path, JSON body or None) -> (status, the decoded JSON answer).
Call = Callable[[str, str, dict | None], tuple[int, Any]]


class ScriptError(Exception):
    """Something the script cannot get past: a refusal of the server, or no admin passcode. One line for a person."""


# --------------------------------------------------------------------------- the files


def write_dev_data(data_dir: Path) -> list[Path]:
    """Write the dataset twice into ``data_dir``: ``dev/`` with boxes and a queue file, ``dev-plain/`` without.

    Returns the two folders. Files that are there already are written again; nothing else in ``data_dir`` is
    touched. Raises ``OSError`` if a folder cannot be written.
    """
    data_dir = Path(data_dir)
    return [make_dev_files(data_dir / "dev"), make_dev_files(data_dir / "dev-plain", with_boxes=False)]


# --------------------------------------------------------------------------- the projects


def create_dev_projects(call: Call) -> list[str]:
    """Log in as the admin and make ``dev`` and ``dev-plain`` through the admin API, each only if it is not there.

    ``call(method, path, body)`` sends one request to the server and returns ``(status, answer)``; it must keep
    the cookies between calls, as a browser does, so that the requests after the login carry the admin's session.
    The passcode comes from ``admin_passcode()``. Prints one line for each project, ``made dev`` or ``dev already
    exists``, and returns those lines. Raises ``ScriptError`` when the server refuses a request (the line says what
    it answered), and lets a network error through (``OSError``: nothing answered).
    """
    _expect(call("POST", "/api/admin/login", {"passcode": admin_passcode()}), 200, "the admin login")
    listing = _expect(call("GET", "/api/admin/projects", None), 200, "the list of projects")
    existing = {project["name"] for project in listing}

    lines = []
    for body in DEV_PROJECTS:
        name = body["name"]
        if name in existing:
            line = f"{name} already exists"
        else:
            _expect(call("POST", "/api/admin/projects", body), 201, f"making the project {name!r}")
            line = f"made {name}"
        print(line)
        lines.append(line)
    return lines


def _expect(answered: tuple[int, Any], status: int, what: str) -> Any:
    """The answer of a request that should have had ``status``; ``ScriptError`` naming ``what`` if it had another.

    An error of the server is ``{"error": code, "message": sentence}``, and the line gives both.
    """
    got, answer = answered
    if got == status:
        return answer
    if isinstance(answer, dict) and "error" in answer:
        said = f"{answer['error']}: {answer.get('message', '')}"
    else:
        said = str(answer)
    raise ScriptError(f"{what} was refused ({got} {' '.join(said.split())})")


# --------------------------------------------------------------------------- the admin passcode


def admin_passcode(environ: Mapping[str, str] | None = None, env_file: Path | None = None) -> str:
    """The admin passcode: ``ANNOTATOR_ADMIN_PASSCODE`` from ``environ``, or else from ``env_file``.

    By default they are this program's environment and the stack's ``.env`` (``ENV_FILE``), looked up when the
    function is called. The blanks around the passcode are dropped, as the server drops them. Raises
    ``ScriptError`` when neither has it.
    """
    environ = os.environ if environ is None else environ
    env_file = ENV_FILE if env_file is None else env_file
    passcode = environ.get(PASSCODE_SETTING, "").strip()
    if not passcode and env_file.is_file():
        passcode = read_env_file(env_file).get(PASSCODE_SETTING, "").strip()
    if not passcode:
        raise ScriptError(f"{PASSCODE_SETTING} is not set: the script logs in to the admin API with it. Put it in "
                          f"{env_file} (copy .env.example) or in the environment")
    return passcode


# A value in quotes, single or double, perhaps followed by a comment: 'a #b $c'  # the admin's
_QUOTED = re.compile(r"""(['"])(.*)\1(?:\s+#.*)?""")


def read_env_file(path: Path) -> dict[str, str]:
    """The settings of a ``.env`` file, as ``{name: value}``.

    It reads the plain forms that Docker Compose reads, and ``.env.example`` uses: a ``NAME=value`` per line, blank
    lines and lines that start with ``#`` left out, ``export NAME=value`` allowed. A value in single or double quotes
    is taken as it is between them (which is how a value with blanks, ``#`` or ``$`` is written); an unquoted one
    ends where a comment starts, at a ``#`` after a blank. (Compose does a little more inside double quotes, such
    as ``\\n``; a passcode has no use for it.)
    """
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        name, equals, value = line.partition("=")
        if equals:
            values[name.strip()] = _value_of(value.strip())
    return values


def _value_of(text: str) -> str:
    quoted = _QUOTED.fullmatch(text)
    if quoted:
        return quoted.group(2)
    return re.split(r"\s#", text, maxsplit=1)[0].strip()


# --------------------------------------------------------------------------- HTTP


def http_caller(base_url: str) -> Call:
    """A ``call`` that sends real requests to the server at ``base_url``, keeping its cookies in a jar.

    A body is sent as JSON, with ``Content-Type: application/json``, which the admin API wants of every write. An
    answer with an error status (4xx, 5xx) is an answer all the same: ``(status, the decoded body)``. Nothing that
    answers at all raises ``urllib.error.URLError``, an ``OSError``.
    """
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    base = base_url.rstrip("/")

    def call(method: str, path: str, body: dict | None) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(base + path, data=data, headers=headers, method=method)
        try:
            with opener.open(request, timeout=TIMEOUT) as response:
                return response.status, _decoded(response.read())
        except urllib.error.HTTPError as error:         # an answer, with an error status
            with error:
                return error.code, _decoded(error.read())

    return call


def _decoded(raw: bytes) -> Any:
    """The JSON of an answer; an answer that is not JSON (not the annotator, perhaps) is shown as text."""
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", errors="replace")[:200]


# --------------------------------------------------------------------------- the script


def main(argv: list[str] | None = None) -> int:
    """Run the script: write the files, make the projects (unless ``--data-only``), return the exit status."""
    parser = argparse.ArgumentParser(
        description="Write the practice dataset into the data folder, then make the projects 'dev' (boxes and a "
                    "queue) and 'dev-plain' (pictures only) through the admin API of the running server, "
                    "skipping any that exist.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, metavar="DIR",
                        help=f"the data folder to write into (default: {_shown(DEFAULT_DATA)})")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"the server (default: {DEFAULT_URL})")
    parser.add_argument("--data-only", action="store_true",
                        help="write the files and stop: make no project, and need no server")
    args = parser.parse_args(argv)

    try:
        folders = write_dev_data(args.data)
    except OSError as error:
        print(f"error: the files could not be written: {error}", file=sys.stderr)
        return 1
    for folder in folders:
        print(f"wrote {_shown(folder)}")
    if args.data_only:
        return 0

    try:
        create_dev_projects(http_caller(args.url))
    except ScriptError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except OSError as error:                # urllib's URLError among them: nothing answered at that address
        reason = getattr(error, "reason", error)
        print(f"error: nothing answered at {args.url} ({reason}). Is the stack running? "
              f"Start it with: docker compose up -d", file=sys.stderr)
        return 1

    print()
    print(f"Open {args.url.rstrip('/')}/?desktop=1 and log in with the expert's passcode (ANNOTATOR_PASSCODE "
          f"in .env).")
    return 0


def _shown(path: Path) -> str:
    """The path as it is easiest to read: relative to the current folder if it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    sys.exit(main())
