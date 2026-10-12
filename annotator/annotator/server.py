"""The HTTP API of the annotator, and the web page it serves.

``create_app(root, passcode, secret)`` makes the whole server as a FastAPI app: the API under
``/api`` and, at ``/``, the files of the web page (``annotator/web/``). The iPad opens the page and
the page talks to the API. ``python -m annotator serve`` runs the app with uvicorn (a web server),
and the tests call it in memory.

**The routes.** ``{p}`` is a project name, ``{i}`` an image id, ``{a}`` an annotation number and
``{b}`` a box id. Everything succeeds with status 200 and JSON, unless it says otherwise::

    POST   /api/login                          {passcode, annotator} -> {annotator} + the cookie
    GET    /api/projects                       [{name, images_total, images_done, boxes_total,
                                                boxes_resolved} | {name, error}]
    GET    /api/projects/{p}/queue             {next: [image_id], progress}
    GET    /api/projects/{p}/review            [{image_id, done_at}]
    GET    /api/projects/{p}/images/{i}        {image_id, width, height, display_scale, status,
                                                boxes, annotations}
    GET    /api/projects/{p}/images/{i}/display.png
    POST   /api/projects/{p}/images/{i}/open | skip | done      {image_id, status}
    POST   /api/projects/{p}/images/{i}/heartbeat    {seconds} -> {image_id}
    GET    /api/projects/{p}/labels            [label]          POST {name, force?} -> label
    PATCH  /api/projects/{p}/labels/{id}       {name} -> label  DELETE -> the label that was deleted
    POST   /api/projects/{p}/images/{i}/annotations      multipart: mask + meta -> annotation
    PUT    /api/projects/{p}/annotations/{a}             multipart: mask? + meta -> annotation
    DELETE /api/projects/{p}/annotations/{a}?base_version=N                    -> annotation
    PUT    /api/projects/{p}/annotations/{a}/links       {base_version, box_ids} -> annotation
    GET    /api/projects/{p}/annotations/{a}/mask.png    the PNG, and the header X-Bbox: x0,y0,x1,y1
    POST   /api/projects/{p}/boxes/{b}/decision          {decision, reason?} -> box_status of its
                                                         image

``width`` and ``height`` of an image are those of the original file (boxes and masks are in its
pixels); ``display.png`` is the picture the iPad draws on, ``display_scale`` times as large (see
``annotator.images``). A request with a JSON body must say so with the header ``Content-Type:
application/json``: FastAPI does not guess, and without it the answer is a 422. ``meta`` is a JSON
text inside a multipart form. The fields of a new annotation are ``client_uuid``,
``offset_x``, ``offset_y``, ``label_id`` and, optional, ``unsure``, ``active_seconds`` and
``stroke_count``; an update has ``base_version`` and, optional, ``label_id``, ``unsure``,
``active_seconds``, ``stroke_count`` and, together with a new ``mask``, ``offset_x`` and
``offset_y``.
Errors, with their statuses and codes, are in ``annotator.api_errors``.

**Who may ask.** Every path under ``/api/`` except ``/api/login`` needs the cookie that login sets
(``annotator.auth``). The check is a middleware, ``RequireLogin``, that runs before FastAPI reads
the request, so a stranger's upload is not even read, and a path that is no route is a 401 for
him too. The page's own files need no login: they hold no data, and they are sent with
``Cache-Control: no-cache`` so that a browser never mixes old and new modules (see ``_WebFiles``).
The annotator named in the cookie is the one the work is recorded for. A session that is used is
renewed once a day, so it ends only after 14 days *without use* (see ``RequireLogin``).

**Nothing of the API is kept on the iPad.** Every answer under ``/api/`` says
``Cache-Control: no-store`` (the middleware ``NoStore``), so that the X-rays and the masks never
land in Safari's cache: the spec promises that no image is stored on the iPad.

**Guessing the passcode is slow.** The attempts at logging in take turns. The first is looked at
at once and each one after it ``WRONG_PASSCODE_DELAY`` (a second) after the one before, however
many connections they come from, and a wrong passcode is answered (401) only after one more
delay. So at most one passcode is tried a second: a six-digit one takes days to find. The waiting
is done *before* the passcode is looked at, not only when it turns out to be wrong; otherwise a
program that sends a thousand guesses together would have the right one answered at once, and
nothing would be slowed down. A right passcode with nobody in line is answered at once. At most
``MAX_PENDING_LOGINS`` attempts wait in line; one more is refused (429) without being looked at,
so that a flood cannot make the server hold an ever longer line of waiting requests. See
``_book_a_login_turn``.

**Ids are lookups, not paths.** A project name, image id or box id of an address is only ever
looked up (in the dict of the projects, in the database, in the boxes file) and never joined into
the name of a file. An annotation or label number must be a plain run of digits, and anything else
is simply "no such annotation" (404).

**One connection for each request.** A SQLite connection may only be used by the thread that made
it. FastAPI runs a route that is a plain ``def`` in a thread of a pool, and a *dependency* that
yields a value would be set up, used and torn down in three separate calls that need not be on
the same thread (they were not: with 30 overlapping requests, every one of them used three
different threads). So each route opens its connection itself, with ``_db``, uses it and closes
it, all inside its own call.

**The projects** are read once, when the app is made: each project is loaded on its own, and a
project that cannot be (a typo in its ``project.yaml``, a folder that has gone) is kept as a
``BrokenProject``, listed with its message, with a warning in the log, and answered with a 404
and that message wherever its name appears in an address; the healthy ones are not affected. The
images of every healthy project are registered then too (``annotator.images.sync_images``), as
``serve`` promises. To see a new project, a changed ``project.yaml`` or new image files, start the
server again.
"""

import asyncio
import errno
import hmac
import io
import json
import logging
import math
import os
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from annotator import annotations, boxes, images, labels
from annotator.api_errors import (
    ApiError,
    describe_problems,
    error_response,
    register_error_handlers,
)
from annotator.auth import COOKIE_NAME, SESSION_MAX_AGE, make_session, needs_renewal, read_session
from annotator.db import open_db, write_transaction
from annotator.masks import InvalidMaskError
from annotator.project import BrokenProject, ProjectConfig, ProjectError, iter_projects

logger = logging.getLogger(__name__)

# The web page's files: annotator/web/ (next to the package). The client tasks create it.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# The seconds between two login attempts (each waits for its turn, which comes this long after the
# turn of the one before), and the seconds a wrong passcode is made to wait before it is answered.
# A person who mistyped does not mind; a program that tries passcodes is held to one a second.
WRONG_PASSCODE_DELAY = 1.0

# How many login attempts may wait in line for their turn. Past that, an attempt is refused (429).
# Nobody typing a passcode on an iPad gets near it.
MAX_PENDING_LOGINS = 10

# The most that a mask upload may be, in bytes. A drawing's PNG is a few kilobytes; a bigger one
# is a mistake, and is refused without being decoded.
MAX_MASK_BYTES = 8 * 1024 * 1024

# Limits on what a request may say. None of them is near a real value; they stop a mistake from
# turning into a 500 (a number too big for the database, for instance) instead of a clear 422.
MAX_ANNOTATOR_LENGTH = 80       # it goes into the cookie, which browsers refuse beyond ~4,000 bytes
MAX_OFFSET = 100_000            # display pixels (a display image is at most 4096 across)
MAX_COUNT = 1_000_000           # strokes in one drawing
MAX_REASON_LENGTH = 200
MAX_CLIENT_UUID_LENGTH = 100

LOGIN_PATH = "/api/login"

# The kinds of problem with one project that must not stop the others from being shown: a
# ProjectError (its files are wrong), an OSError (a folder that cannot be read or written) or a
# sqlite3.Error (a database that cannot be opened).
_PROJECT_PROBLEMS = (ProjectError, OSError, sqlite3.Error)

# The headers of an answer as ASGI gives them: (name, value) pairs of bytes (see _edit_headers).
_Headers = list[tuple[bytes, bytes]]


def create_app(root: Path, passcode: str, secret: bytes) -> FastAPI:
    """Make the server for the projects in ``root``, to be opened with ``passcode``.

    ``secret`` signs the session cookies (``annotator.auth.load_or_create_secret`` gives it, and
    keeps it between runs). The projects are loaded and their images registered here, once (see
    the module docstring). Raises ``ValueError`` for a blank passcode, which would let anybody in.
    """
    passcode = passcode.strip()
    if not passcode:
        raise ValueError("the passcode must not be blank")

    # The interactive docs of FastAPI are off: they would answer without a login, and load
    # their scripts from a CDN, which the annotator never does.
    app = FastAPI(title="iPad annotator", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.passcode = passcode
    app.state.secret = secret
    app.state.projects = _load_projects(Path(root))
    app.state.next_login_turn = 0.0          # when the next login attempt may be looked at
    app.add_middleware(RequireLogin, secret=secret)
    # Added last, so it is the outermost: it sees every answer, the refusals of RequireLogin too.
    app.add_middleware(NoStore)
    register_error_handlers(app)
    app.include_router(router, prefix="/api")
    # Last, so that an address that is a route is always the route: the files only answer what
    # no route wants.
    app.mount("/", _WebFiles(directory=WEB_DIR, html=True, check_dir=False), name="web")
    return app


def describe_projects(projects: dict[str, ProjectConfig | BrokenProject]) -> list[dict]:
    """The project list as ``GET /api/projects`` gives it, and the banner of ``serve`` shows it.

    ``{name, images_total, images_done, boxes_total, boxes_resolved}`` for a project that works
    and ``{name, error}`` for one that does not: a broken project, or one that fails now, while
    the list is made (a boxes file that was damaged after the start). One project's failure
    is that project's entry only.
    """
    listing = []
    for name, project in projects.items():
        if isinstance(project, BrokenProject):
            listing.append({"name": name, "error": project.error})
            continue
        try:
            with _db(project) as conn:
                listing.append({"name": name, **boxes.progress(conn, project)})
        except _PROJECT_PROBLEMS as error:
            logger.warning("project %r cannot be listed: %s", name, _one_line(error))
            listing.append({"name": name, "error": str(error)})
    return listing


def _load_projects(root: Path) -> dict[str, ProjectConfig | BrokenProject]:
    """Load the projects of ``root`` one by one, registering the images of the healthy ones.

    A project that cannot be loaded, or whose images cannot be registered, is a ``BrokenProject``
    and one line in the log; the rest go on.
    """
    projects: dict[str, ProjectConfig | BrokenProject] = {}
    for project in iter_projects(root):
        if isinstance(project, ProjectConfig):
            project = _register_images(project)
        if isinstance(project, BrokenProject):
            logger.warning("project %r is not available: %s", project.name,
                           _one_line(project.error))
        projects[project.name] = project
    return projects


def _register_images(cfg: ProjectConfig) -> ProjectConfig | BrokenProject:
    """Register the image files of the project (``sync_images``), or say why that cannot be."""
    try:
        with _db(cfg) as conn:
            images.sync_images(conn, cfg)
    except _PROJECT_PROBLEMS as error:
        return BrokenProject(name=cfg.name, error=str(error))
    return cfg


def _one_line(text: object) -> str:
    """A message as one line (the log is read by line): each run of white space becomes a space."""
    return " ".join(str(text).split())


# --------------------------------------------------------------------------- login for everything


class RequireLogin:
    """Refuse (401) every request to ``/api/`` that has no good session cookie, except the login.

    It is an ASGI middleware, the lowest-level kind, written as a class with ``__call__``: it
    sees the request before FastAPI does, so FastAPI never reads the body of a stranger (it would
    read a whole upload before looking at a route's dependencies). A good cookie puts the
    annotator's name into ``scope["state"]``, which is ``request.state`` for the routes.

    It also keeps a session that is in use from running out. When the cookie's token is more than
    a day old (``annotator.auth.needs_renewal``), the answer, whatever it is, carries a new session
    cookie, made now and set exactly as the login sets it (``_set_session_cookie``). The browser
    keeps the new one, so a session ends only after 14 days in which the app was not used.
    """

    def __init__(self, app: ASGIApp, secret: bytes) -> None:
        self.app = app
        self.secret = secret

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and self._needs_login(scope["path"]):
            token = Request(scope).cookies.get(COOKIE_NAME, "")
            now = time.time()
            annotator = read_session(token, self.secret, now)
            if annotator is None:
                refusal = error_response(401, "unauthorized",
                                         "log in first: POST /api/login with the passcode")
                await refusal(scope, receive, send)
                return
            scope.setdefault("state", {})["annotator"] = annotator
            if needs_renewal(token, self.secret, now):
                cookie = _session_cookie_header(annotator, self.secret, now)
                send = _edit_headers(send, lambda headers: [*headers, cookie])
        await self.app(scope, receive, send)

    @staticmethod
    def _needs_login(path: str) -> bool:
        return path.startswith("/api/") and path != LOGIN_PATH


class NoStore:
    """Tell the browser to keep no copy of any answer of the API: ``Cache-Control: no-store``.

    No image may be stored on the iPad (the spec, section 1), and the answers of the API are the
    X-rays (``display.png``), the masks and the rest of the expert's work. Without a
    ``Cache-Control`` header Safari keeps a picture in its cache, on the iPad's disk; with
    ``no-cache`` it keeps it all the same and only asks the server before using it again.
    ``no-store`` is the value that forbids keeping a copy at all.

    It is set on every answer under ``/api/``, in place of whatever a route set, the login and
    the refusals included. The page's own files are not answers of the API: they keep their
    ``no-cache`` (``_WebFiles``). The answer to an unexpected failure (a 500) is the one that
    Starlette sends from outside every middleware, so it gets the header where it is made
    (``annotator.api_errors``). The price of ``no-store``: the picture of an image is downloaded
    again each time the image is opened, which on the home network takes a moment.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith("/api/"):
            send = _edit_headers(send, lambda headers: [
                *((name, value) for name, value in headers if name.lower() != b"cache-control"),
                (b"cache-control", b"no-store")])
        await self.app(scope, receive, send)


def _edit_headers(send: Send, edit: Callable[[_Headers], _Headers]) -> Send:
    """``send``, changed so that ``edit(headers)`` gives the headers of the answer it sends.

    An ASGI answer goes out as messages: ``http.response.start`` carries the status and the
    headers, as a list of ``(name, value)`` pairs of bytes, and the body follows. ``edit`` takes
    that list and returns the one to send instead. A middleware that wants to change the headers
    of an answer it did not make passes this to the app in place of ``send``.
    """
    async def send_edited(message) -> None:
        if message["type"] == "http.response.start":
            message = {**message, "headers": edit(list(message.get("headers", [])))}
        await send(message)

    return send_edited


def _set_session_cookie(response: Response, annotator: str, secret: bytes, now: float) -> None:
    """Give ``response`` the session cookie of ``annotator``, with a token made at ``now``.

    This is the one place where the cookie is made: the login sets it, and so does the renewal of
    a session in use (``RequireLogin``). HttpOnly: a script of the page cannot read it.
    SameSite=Lax: another site cannot make the browser send it with a form or a script. No
    "Secure": the address on the home network is plain http, and a cookie marked Secure would
    never be sent there.
    """
    response.set_cookie(COOKIE_NAME, make_session(annotator, secret, now),
                        max_age=SESSION_MAX_AGE, httponly=True, samesite="lax", path="/")


def _session_cookie_header(annotator: str, secret: bytes, now: float) -> tuple[bytes, bytes]:
    """The ``Set-Cookie`` header that ``_set_session_cookie`` makes, as a raw ``(name, value)``.

    A middleware adds a header to an answer that a route made as such a pair. Taking it from an
    empty answer that was given the cookie makes it exactly the login's, attributes and all.
    """
    carrier = Response()
    _set_session_cookie(carrier, annotator, secret, now)
    return next(header for header in carrier.raw_headers if header[0] == b"set-cookie")


class _WebFiles(StaticFiles):
    """The page's files; a missing folder is a 404, not a crash, and no copy is trusted blindly.

    ``StaticFiles(check_dir=False)`` lets the app start without the folder, but still raises at
    the first request that reaches it. The folder is made by a later part of the project, and
    until then (and if it is ever removed) the API should still work and ``/`` should say 404.

    **Every file is sent with** ``Cache-Control: no-cache``. The page is a set of ES modules with
    no build step, and without that header Safari may use the copy of a module it kept earlier
    for days, so that after an update some modules are old and some new, and the page breaks in
    ways nobody can explain. ``no-cache`` does not forbid keeping a copy: it makes the browser ask
    first whether the copy is still current. The files carry an ``ETag``, so for an unchanged one
    the answer is a short ``304 Not Modified``. The answers of the API are not touched.
    """

    async def check_config(self) -> None:
        return None

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"      # also on a 304, which repeats it
        return response


# --------------------------------------------------------------------------- what a request holds


def current_annotator(request: Request) -> str:
    """The annotator of the session: what ``RequireLogin`` found in the cookie."""
    return request.state.annotator


def find_project(project: str, request: Request) -> ProjectConfig:
    """The project named in the address. 404 if there is none, or if it is a broken one."""
    found = request.app.state.projects.get(project)
    if found is None:
        raise ApiError(404, "unknown_project", f"there is no project named {project!r}")
    if isinstance(found, BrokenProject):
        raise ApiError(404, "project_broken", found.error)
    return found


# Annotation and label numbers must be plain digits: ``int()`` would also take " 7", "+7", "1_0"
# and digits of other alphabets, and a number of 19 digits or more does not fit the database.
_PLAIN_NUMBER = re.compile(r"[0-9]{1,18}")


def annotation_number(annotation: str) -> int:
    """The number of the annotation in the address; a thing that is no number is "no such one"."""
    if not _PLAIN_NUMBER.fullmatch(annotation):
        raise ApiError(404, "unknown_annotation",
                       f"there is no annotation with the number {annotation!r}")
    return int(annotation)


def label_number(label: str) -> int:
    """The number of the label in the address; a thing that is no number is "no such one"."""
    if not _PLAIN_NUMBER.fullmatch(label):
        raise ApiError(404, "unknown_label", f"there is no label with the number {label!r}")
    return int(label)


Annotator = Annotated[str, Depends(current_annotator)]
Project = Annotated[ProjectConfig, Depends(find_project)]
AnnotationNumber = Annotated[int, Depends(annotation_number)]
LabelNumber = Annotated[int, Depends(label_number)]


# The types of the numbers and ids in a request, with their limits (see MAX_OFFSET...). Whether
# 5.0, "5" or true is accepted where a whole number is wanted is not decided here but by ``_Body``.
Offset = Annotated[int, Field(ge=-MAX_OFFSET, le=MAX_OFFSET)]
LabelId = Annotated[int, Field(ge=1, le=labels.MAX_LABELS)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=MAX_COUNT)]
Uuid = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                        max_length=MAX_CLIENT_UUID_LENGTH)]


class _Body(BaseModel):
    """What the bodies of the requests have in common: every field strict, extra keys ignored.

    *Strict* is what refuses a float (``5.0``) or a string (``"5"``) where a whole number is
    wanted, a number where text is wanted and ``1`` or ``"true"`` where a boolean is wanted. The
    default, *lax*, would accept all of those and quietly turn them into what the field is.
    Extra keys are ignored on purpose: the client may send a field that a route has no use for
    (a ``client_uuid`` in an update, say) and that is no reason to refuse the request.
    """

    model_config = ConfigDict(strict=True)


class LoginBody(_Body):
    passcode: str
    annotator: str


class LabelBody(_Body):
    name: str
    force: bool = False


class RenameBody(_Body):
    name: str


class HeartbeatBody(_Body):
    seconds: Seconds


class LinksBody(_Body):
    base_version: int
    box_ids: list[str]


class DecisionBody(_Body):
    decision: Literal["wrong_box", "cleared"]
    reason: str | None = Field(default=None, max_length=MAX_REASON_LENGTH)


class NewAnnotationMeta(_Body):
    """The ``meta`` of a new annotation."""

    client_uuid: Uuid
    offset_x: Offset
    offset_y: Offset
    label_id: LabelId
    unsure: bool = False
    active_seconds: Seconds = 0.0
    stroke_count: Count = 0


class AnnotationChanges(_Body):
    """The ``meta`` of an update: what is not given is not changed."""

    base_version: int
    label_id: LabelId | None = None
    unsure: bool | None = None
    offset_x: Offset | None = None
    offset_y: Offset | None = None
    active_seconds: Seconds = 0.0
    stroke_count: Count = 0


# --------------------------------------------------------------------------- helpers for the routes


def _db(cfg: ProjectConfig):
    """A new connection to the project's database, closed when the ``with`` block ends.

    Use it inside the route, never in a dependency: see "One connection for each request" at the
    top of this module.
    """
    return closing(open_db(cfg))


@contextmanager
def _ids_in_the_body():
    """Make "no such label" and "no such box" a 422 where the number came in the *body*.

    The same exception means 404 when the number is in the address (``api_errors`` says so for
    every route), but in a body it is the request that is wrong, not the thing that is missing.
    """
    try:
        yield
    except annotations.UnknownLabelError as error:
        raise ApiError(422, "unknown_label", str(error)) from error
    except boxes.UnknownBoxError as error:
        raise ApiError(422, "unknown_box", str(error)) from error


@contextmanager
def _reading_a_picture():
    """Make a picture of the project that cannot be read a 422, where it is read.

    A file that is gone stays what it is, a 404 (``api_errors`` gives it). A file that is there
    but cannot be used is the picture's fault and not the server's: it is not a picture, it is cut
    short, it cannot be opened, it is too large to open safely (all ``unreadable_image``) or it
    has 16 bits per pixel (``unsupported_image``: ``annotator.images`` refuses it with a
    ``ProjectError``). Use it around the calls that read a picture, and only those: a
    ``ProjectError`` or an ``OSError`` from the rest of a route (a damaged boxes file, a full
    disk) is something else.
    """
    try:
        yield
    except FileNotFoundError:
        raise
    except ProjectError as error:
        raise ApiError(422, "unsupported_image", str(error)) from error
    except (OSError, Image.DecompressionBombError) as error:
        raise ApiError(422, "unreadable_image", f"the picture cannot be read: {error}") from error


def _read_mask(upload: UploadFile) -> bytes:
    """The bytes of an uploaded mask; 413 if there are more than ``MAX_MASK_BYTES`` of them.

    At most one byte more than the limit is read, and nothing is decoded: a PNG of a few
    kilobytes can describe a picture of gigabytes, and the size of the file says nothing about
    it, so the file is refused for its size alone, before anybody opens it.
    """
    data = upload.file.read(MAX_MASK_BYTES + 1)
    if len(data) > MAX_MASK_BYTES:
        raise ApiError(413, "mask_too_large",
                       f"a mask is at most {MAX_MASK_BYTES // 2 ** 20} MB; this one is larger")
    return data


def _parse_meta(model: type[BaseModel], text: str):
    """Read the ``meta`` part of a multipart request as ``model``; 422 if it does not fit.

    ``meta`` arrives as text inside the form, so it is read here and not by FastAPI. It must
    be a JSON object whose fields have the right types (see ``Offset``, ``Seconds``...).
    """
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as error:      # RecursionError: "[[[[[..." nested deeply
        raise ApiError(422, "invalid_meta", f"meta is not valid JSON: {error}") from error
    try:
        return model.model_validate(data)
    except ValidationError as error:
        sentence, details = describe_problems(error.errors())
        raise ApiError(422, "invalid_meta", f"meta is not valid: {sentence}",
                       details=details) from error


def _check_crop_fits(original_size: tuple[int, int], png: bytes) -> None:
    """422 if the drawing's picture is wider or taller than the display image it was drawn on.

    A drawing is a crop of the display image, so it cannot be larger than that. The limit
    protects the server: a PNG is compressed, and a few kilobytes can decode into a picture
    of gigabytes. Only the PNG's header is read here, and an unreadable one is a 422 as well.
    The size of the display image is ``images.display_size`` of the original's, the very rule
    that makes the picture the iPad draws on: a drawing as large as it is accepted, and one pixel
    more in either direction is not.
    """
    limit_width, limit_height = images.display_size(*original_size)
    width, height = _png_size(png)
    if width > limit_width or height > limit_height:
        raise ApiError(422, "crop_too_large",
                       f"the drawing is {width} x {height} pixels, larger than the display "
                       f"image ({limit_width} x {limit_height})")


def _png_size(png: bytes) -> tuple[int, int]:
    """The width and height written in the header of a PNG, without decoding the picture."""
    try:
        with Image.open(io.BytesIO(png), formats=["PNG"]) as picture:
            return picture.size
    # The ways Pillow says "this is not a picture": see annotator.masks.decode_mask_png.
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidMaskError(f"the mask is not a readable PNG picture: {error}") from error


# --------------------------------------------------------------------------- the routes


router = APIRouter()


def _clock() -> float:
    """The time that paces the login attempts, in seconds.

    A monotonic clock: it only goes forward, whatever happens to the computer's own time (set
    right by the network, say), which could otherwise let a whole line of attempts through at
    once. It is a function so that a test can replace it.
    """
    return time.monotonic()


def _book_a_login_turn(state, now: float) -> float | None:
    """Take the next place in the line of login attempts: how long to wait for it, or ``None``.

    The attempts take turns. The first is looked at at once (the wait is 0) and each one after
    it ``WRONG_PASSCODE_DELAY`` seconds after the one before, so passcodes are tried at most
    once per delay, whatever the number of connections. ``state.next_login_turn`` is the time
    of the next free place. Nothing here waits or awaits, so no other request can come between
    the reading of it and the writing of it.

    The wait comes *before* the passcode is looked at. If the passcode were looked at at once
    and only the wrong ones were held back, a program that sends a thousand guesses together
    would have the right one answered the moment it arrived, and the delay would slow it down
    by nothing. Held to their turns, the guesses are looked at one by one. Every attempt takes
    a turn, since nobody can tell a right passcode from a wrong one before looking at it; so a
    right passcode waits too when others are in line, and with nobody in line it does not.

    At most ``MAX_PENDING_LOGINS`` attempts wait for their turn, behind the one that is being
    looked at. If the line is longer than that, ``None`` is returned and nothing is booked: the
    attempt is turned away without being looked at, and a flood of attempts cannot make the
    server keep an ever growing line of waiting requests.
    """
    turn = max(now, state.next_login_turn)
    # (the 1e-9 keeps the sum of many delays, which floating point numbers cannot add exactly,
    # from turning the last place of the line into a refusal)
    if turn - now > MAX_PENDING_LOGINS * WRONG_PASSCODE_DELAY + 1e-9:
        return None
    state.next_login_turn = turn + WRONG_PASSCODE_DELAY
    return turn - now


@router.post("/login")
async def login(body: LoginBody, request: Request) -> JSONResponse:
    """Check the passcode and, if it is right, start the session: set the cookie.

    The attempt waits for its turn (see ``_book_a_login_turn``; with nobody in line there is no
    wait) and then the passcode is checked: with a wrong one the answer is 401, after one more
    delay. Then the name: it is tidied (white space collapsed) and must be 1 to
    ``MAX_ANNOTATOR_LENGTH`` characters (else 422). The route is ``async`` so that the waiting
    does not hold up other requests: ``asyncio.sleep`` gives the thread back while it waits.
    """
    state = request.app.state
    wait = _book_a_login_turn(state, _clock())
    if wait is None:
        raise ApiError(429, "too_many_attempts",
                       "too many login attempts at the same time; wait a moment and try again",
                       retry_after=max(1, math.ceil(WRONG_PASSCODE_DELAY)))
    if wait > 0:
        await asyncio.sleep(wait)
    # compare_digest takes the same time for any wrong passcode (see annotator.auth). The
    # passcode is trimmed: a keyboard may add a space after a word it has completed.
    if not hmac.compare_digest(body.passcode.strip().encode("utf-8"),
                               state.passcode.encode("utf-8")):
        await asyncio.sleep(WRONG_PASSCODE_DELAY)
        raise ApiError(401, "wrong_passcode", "the passcode is wrong")
    annotator = " ".join(body.annotator.split())
    if not annotator or len(annotator) > MAX_ANNOTATOR_LENGTH:
        raise ApiError(422, "invalid_annotator",
                       f"the name must have 1 to {MAX_ANNOTATOR_LENGTH} characters")

    response = JSONResponse({"annotator": annotator})
    _set_session_cookie(response, annotator, state.secret, time.time())
    return response


@router.get("/projects")
def read_projects(request: Request) -> list[dict]:
    """The projects, each with its progress (or with its error: see ``describe_projects``)."""
    return describe_projects(request.app.state.projects)


@router.get("/projects/{project}/queue")
def read_queue(cfg: Project) -> dict:
    """The images still to do, in the order to do them, and the progress of the project."""
    with _db(cfg) as conn:
        return {"next": images.queue(conn), "progress": boxes.progress(conn, cfg)}


@router.get("/projects/{project}/review")
def read_review(cfg: Project) -> list[dict]:
    """The finished images, the one finished last first."""
    with _db(cfg) as conn:
        return images.review_list(conn)


@router.get("/projects/{project}/images/{image}")
def read_image(cfg: Project, image: str) -> dict:
    """What the screen of an image needs: its size, status, boxes and annotations."""
    with _db(cfg) as conn:
        status = images.image_status(conn, image)
        with _reading_a_picture():
            width, height = images.image_size(cfg, image)
        return {
            "image_id": image,
            "width": width,
            "height": height,
            "display_scale": images.display_scale(width, height),
            "status": status,
            "boxes": boxes.box_status(conn, cfg, image),
            "annotations": annotations.list_annotations(conn, image),
        }


@router.get("/projects/{project}/images/{image}/display.png")
def read_display_png(cfg: Project, image: str) -> FileResponse:
    """The picture to draw on (made the first time it is asked for, then kept)."""
    with _reading_a_picture():
        path, _scale = images.display_image(cfg, image)
    return FileResponse(path, media_type="image/png")


@router.post("/projects/{project}/images/{image}/open")
def open_image(cfg: Project, image: str, annotator: Annotator) -> dict:
    """The expert starts working on the image.

    A new image or a skipped one becomes ``in_progress``. An image that is ``done`` (opened from
    the review list) stays done, with the annotator and the time it had; one that is already in
    progress is left alone too. Looking and changing happen under one lock.
    """
    with _db(cfg) as conn, write_transaction(conn):
        status = images.image_status(conn, image)
        if status in ("todo", "skipped"):
            images.set_status(conn, image, "in_progress", annotator)
            status = "in_progress"
    return {"image_id": image, "status": status}


@router.post("/projects/{project}/images/{image}/skip")
def skip_image(cfg: Project, image: str, annotator: Annotator) -> dict:
    """Put the image aside; it comes back after the others."""
    with _db(cfg) as conn:
        images.set_status(conn, image, "skipped", annotator)
    return {"image_id": image, "status": "skipped"}


@router.post("/projects/{project}/images/{image}/done")
def finish_image(cfg: Project, image: str, annotator: Annotator) -> dict:
    """Mark the image as done, if every one of its boxes is resolved; else 409 and which are not."""
    with _db(cfg) as conn, write_transaction(conn):
        unresolved = boxes.unresolved_boxes(conn, cfg, image)
        if unresolved:
            raise ApiError(409, "unresolved_boxes",
                           f"{len(unresolved)} box(es) of this image have no annotation and are "
                           f"not marked as wrong", box_ids=unresolved)
        images.set_status(conn, image, "done", annotator)
    return {"image_id": image, "status": "done"}


@router.post("/projects/{project}/images/{image}/heartbeat")
def add_heartbeat(cfg: Project, image: str, body: HeartbeatBody) -> dict:
    """Add the seconds the expert spent on the image since the last heartbeat."""
    with _db(cfg) as conn:
        images.add_active_seconds(conn, image, body.seconds)
    return {"image_id": image}


@router.get("/projects/{project}/labels")
def read_labels(cfg: Project) -> list[dict]:
    """The project's labels, the one used most recently first."""
    with _db(cfg) as conn:
        return labels.list_labels(conn)


@router.post("/projects/{project}/labels")
def add_label(cfg: Project, body: LabelBody, annotator: Annotator) -> dict:
    """Make a label. 409 ``exists`` or ``near_match`` (unless ``force``), 422 for a bad name."""
    with _db(cfg) as conn:
        return labels.create_label(conn, body.name, annotator, force=body.force)


@router.patch("/projects/{project}/labels/{label}")
def rename_label(cfg: Project, label: LabelNumber, body: RenameBody, annotator: Annotator) -> dict:
    """Give a label a new name; every annotation that uses it shows the new name."""
    with _db(cfg) as conn:
        return labels.rename_label(conn, label, body.name, annotator)


@router.delete("/projects/{project}/labels/{label}")
def remove_label(cfg: Project, label: LabelNumber) -> dict:
    """Delete a label that no annotation uses (409 ``in_use`` otherwise); returns the label."""
    with _db(cfg) as conn:
        gone = next((entry for entry in labels.list_labels(conn) if entry["label_id"] == label),
                    None)
        if gone is None:
            raise labels.LabelNotFoundError(f"there is no label with the number {label!r}")
        labels.delete_label(conn, label)
    return gone


@router.post("/projects/{project}/images/{image}/annotations")
def add_annotation(cfg: Project, image: str, annotator: Annotator,
                   mask: Annotated[UploadFile, File()], meta: Annotated[str, Form()]) -> dict:
    """Save a new drawing. ``mask`` is the PNG of the crop, ``meta`` the JSON text described above.

    The same ``client_uuid`` again is not a new annotation: the one saved first is returned, so
    a Save that is tapped twice or sent again after a timeout saves once.
    """
    with _reading_a_picture():
        original_size = images.image_size(cfg, image)         # the first thing: is there an image?
    png = _read_mask(mask)
    values = _parse_meta(NewAnnotationMeta, meta)
    _check_crop_fits(original_size, png)
    with _db(cfg) as conn, _ids_in_the_body():
        return annotations.create_annotation(
            conn, cfg, image, values.client_uuid, png, (values.offset_x, values.offset_y),
            values.label_id, values.unsure, annotator, values.active_seconds, values.stroke_count)


@router.put("/projects/{project}/annotations/{annotation}")
def change_annotation(cfg: Project, annotation: AnnotationNumber, annotator: Annotator,
                      meta: Annotated[str, Form()],
                      mask: Annotated[UploadFile | None, File()] = None) -> dict:
    """Change an annotation as a new version: drawing, label or flag. 409 if the version is old.

    A new drawing can move the annotation to another box. If that leaves a box of a done image
    open, the image goes back to the queue (``boxes.reopen_if_unresolved``), in the same
    transaction as the change; so do the deletion, the links and the box decisions below.
    """
    changes = _parse_meta(AnnotationChanges, meta)
    png = offset = None
    if mask is not None:
        png = _read_mask(mask)
        if changes.offset_x is None or changes.offset_y is None:
            raise ApiError(422, "invalid_meta",
                           "meta needs offset_x and offset_y to go with a new mask")
        offset = (changes.offset_x, changes.offset_y)
        with _db(cfg) as conn:
            image = annotations.get_annotation(conn, annotation)["image_id"]
        with _reading_a_picture():
            original_size = images.image_size(cfg, image)
        _check_crop_fits(original_size, png)
    with _db(cfg) as conn, write_transaction(conn), _ids_in_the_body():
        changed = annotations.update_annotation(
            conn, cfg, annotation, changes.base_version, annotator, mask_png=png, offset_xy=offset,
            label_id=changes.label_id, unsure=changes.unsure,
            active_seconds=changes.active_seconds, stroke_count=changes.stroke_count)
        boxes.reopen_if_unresolved(conn, cfg, changed["image_id"], annotator)
        return changed


@router.delete("/projects/{project}/annotations/{annotation}")
def remove_annotation(cfg: Project, annotation: AnnotationNumber, base_version: int,
                      annotator: Annotator) -> dict:
    """Delete an annotation (softly, as a new version). 409 if ``base_version`` is old."""
    with _db(cfg) as conn, write_transaction(conn):
        deleted = annotations.delete_annotation(conn, annotation, base_version, annotator)
        boxes.reopen_if_unresolved(conn, cfg, deleted["image_id"], annotator)
        return deleted


@router.put("/projects/{project}/annotations/{annotation}/links")
def change_links(cfg: Project, annotation: AnnotationNumber, body: LinksBody,
                 annotator: Annotator) -> dict:
    """Set by hand the boxes an annotation belongs to. 422 for a box that is not on its image."""
    with _db(cfg) as conn, write_transaction(conn), _ids_in_the_body():
        linked = annotations.set_links(conn, cfg, annotation, body.base_version, body.box_ids,
                                       annotator)
        boxes.reopen_if_unresolved(conn, cfg, linked["image_id"], annotator)
        return linked


@router.get("/projects/{project}/annotations/{annotation}/mask.png")
def read_mask_png(cfg: Project, annotation: AnnotationNumber) -> FileResponse:
    """The mask of the current version, cut to its box; ``X-Bbox`` says where it goes."""
    with _db(cfg) as conn:
        bbox = annotations.get_annotation(conn, annotation)["bbox"]
        path = annotations.current_mask_path(conn, cfg, annotation)
    if not path.is_file():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    # (It is a different file after each new drawing, at the same address: it is never kept by the
    # browser, like every answer of the API, so it is always fetched anew. See NoStore.)
    return FileResponse(path, media_type="image/png",
                        headers={"X-Bbox": ",".join(str(side) for side in bbox)})


@router.post("/projects/{project}/boxes/{box}/decision")
def decide_box(cfg: Project, box: str, body: DecisionBody, annotator: Annotator) -> list[dict]:
    """Flag a box as wrong, or take the flag back; returns the status of its image's boxes.

    Taking the flag back on a done image sends it back to the queue (see ``change_annotation``).
    """
    image = boxes.image_of_box(cfg, box)
    with _db(cfg) as conn:
        with write_transaction(conn):
            boxes.set_box_decision(conn, cfg, box, body.decision, body.reason, annotator)
            boxes.reopen_if_unresolved(conn, cfg, image, annotator)
        return boxes.box_status(conn, cfg, image)
