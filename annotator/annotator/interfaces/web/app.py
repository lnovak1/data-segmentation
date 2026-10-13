"""The web application: the page of the iPad, the API behind it, and the rules that hold for all of it.

``create_app(services, passcode=..., admin_passcode=..., secret=..., routers=[...])`` makes the whole
server as a FastAPI app: the API under ``/api`` and, at ``/``, the files of the web page
(``annotator/web/``). The iPad opens the page and the page talks to the API; the admin does the same from
a browser on the Mac. ``python -m annotator serve`` runs the app with uvicorn (a web server), and the tests
call it in memory.

**What the app has of its own.** The routes that every other route depends on, and the rules that hold for
all of them; the rest is given to it as ``routers``::

    POST /api/login        {passcode, annotator} -> {annotator} + the expert's cookie
    POST /api/admin/login  {passcode} -> {} + the admin's cookie
    GET  /api/health       {"status": "ok"}, or 503 {"status": "unavailable"} when the database is down

    routers                the routes of the expert (the iPad) and of the admin, each an ``APIRouter`` that
                           is mounted under ``/api``; they reach the use cases through
                           ``request.app.state.services`` and the session through ``request.state``

**Who may ask.** Requests to ``/api/`` are of three kinds, and ``RequireLogin`` sorts them by their path::

    open       /api/login, /api/admin/login and /api/health: they have to be, to log in at all
               and for Docker to ask whether the server is well. Nothing is looked at.
    admin      /api/admin/ and everything under it: needs the admin's cookie (``annot_admin``).
    expert     every other path under /api/: needs the expert's cookie (``annot_session``).

The check is a middleware that runs before FastAPI reads the request, so a stranger's upload is not even
read, and a path that is no route is a 401 for him too. A good cookie puts two things in ``request.state``
for the routes: ``role`` (``"expert"`` or ``"admin"``) and ``annotator`` (the name in the cookie, which for
an expert is the annotator the work is recorded for, and for the admin is the word ``admin``). The cookie of
the other role is no cookie at all (see ``annotator.interfaces.web.sessions``). The page's own files need
no login: they hold no data, and they are sent with ``Cache-Control: no-cache`` so that a browser never mixes
old and new modules (see ``WebFiles``). An expert's session that is used is renewed once a day, so it ends
only after 14 days *without use* (see ``RequireLogin``); the admin's ends 12 hours after the login.

**The admin's writes must say they are JSON.** An admin request that is not a GET or a HEAD needs the header
``Content-Type: application/json``, or it is refused with 415 before any route is called. A form on another
site cannot send that header, so the rule keeps such a form from changing anything here (spec 7.3). It is
the middleware's, and not each route's, so that no admin route can forget it: see ``RequireLogin``.

**Nothing of the API is kept on the iPad.** Every answer under ``/api/`` says ``Cache-Control: no-store``
(the middleware ``NoStore``), so that the X-rays and the masks never land in Safari's cache: the spec
promises that no image is stored on the iPad. The downloads of the admin are answers of the API too.

**The order of the middlewares.** A middleware wraps the app, and the one added last is the outermost, the
first to see a request and the last to see the answer::

    request  ->  NoStore  ->  RequireLogin  ->  FastAPI: the routing, the routes, the error handlers
    answer   <-  NoStore  <-  RequireLogin  <-  FastAPI

``NoStore`` is added last on purpose: being outside, it sees every answer, including the refusals that
``RequireLogin`` sends without FastAPI ever being called. One answer is sent from outside both, the 500 for a
failure nobody expected (Starlette's own outermost layer sends it), and that one gets its ``no-store``
where it is made (``errors.py``).

**Guessing the passcode is slow.** Both logins take their turns in one line, and a wrong passcode is
answered only after a pause: see ``annotator.interfaces.web.login``.

**Order of the routes.** The app's own routes are added first, then the routers, then the web files, last.
So a router cannot answer for ``/api/login``, and an address that is a route is always the route: the files
only answer what no route wants.
"""

import time
from collections.abc import Callable, Sequence
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from annotator.application.services import Services
from annotator.interfaces.web import login
from annotator.interfaces.web.errors import ApiError, error_response, register_error_handlers
from annotator.interfaces.web.sessions import (
    ADMIN,
    ADMIN_COOKIE,
    ADMIN_MAX_AGE,
    EXPERT,
    EXPERT_COOKIE,
    EXPERT_MAX_AGE,
    make_token,
    needs_renewal,
    read_token,
)
from annotator.interfaces.web.text import has_nul

# The web page's files: annotator/web/ (next to the package, not inside it: the page is not Python).
WEB_DIR = Path(__file__).resolve().parents[3] / "web"

# Limit on what a request may say. It is not near a real value; it stops a mistake from turning into a 500
# instead of a clear 422. The name goes into the cookie, which browsers refuse beyond ~4,000 bytes.
MAX_ANNOTATOR_LENGTH = 80

# The three paths that need no login, and the prefix of the admin's.
LOGIN_PATH = "/api/login"
ADMIN_LOGIN_PATH = "/api/admin/login"
HEALTH_PATH = "/api/health"
OPEN_PATHS = frozenset({LOGIN_PATH, ADMIN_LOGIN_PATH, HEALTH_PATH})
ADMIN_PREFIX = "/api/admin"

# The methods that only read. An admin request with any other method must say that it is JSON (RequireLogin).
READ_METHODS = frozenset({"GET", "HEAD"})
JSON_MEDIA_TYPE = "application/json"

# For each role: the cookie that holds its token, and how long its session lasts.
_COOKIES = {EXPERT: (EXPERT_COOKIE, EXPERT_MAX_AGE), ADMIN: (ADMIN_COOKIE, ADMIN_MAX_AGE)}

# What a refusal tells the one who is refused, so that someone who tries with curl knows where to start.
_REFUSALS = {
    EXPERT: "log in first: POST /api/login with the passcode",
    ADMIN: "log in first: POST /api/admin/login with the admin passcode",
}

# What the 415 tells the client that is refused.
_MUST_BE_JSON = ("an admin request that changes something must be sent as JSON: "
                 "set the header Content-Type: application/json")

# The headers of an answer as ASGI gives them: (name, value) pairs of bytes (see _edit_headers).
_Headers = list[tuple[bytes, bytes]]


def create_app(services: Services, *, passcode: str, admin_passcode: str, secret: bytes,
               routers: Sequence[APIRouter] = ()) -> FastAPI:
    """Make the server over ``services``, to be opened with ``passcode`` (expert) or ``admin_passcode``.

    ``secret`` signs the session cookies of both roles (``annotator.infrastructure.secrets.read_secret``
    reads it from the database, so that a restart does not log anybody out). ``routers`` are the routes
    to add under ``/api``. Raises ``ValueError`` for a blank passcode of either kind, which would let anybody
    in. The other rules about the passcodes (the admin's has at least 8 characters, and it differs from the
    expert's) are those of the settings, which are checked when the program starts.

    The app keeps what it was given in ``app.state``, where the routes and the middlewares find it:
    ``services``, ``passcode`` and ``admin_passcode`` (trimmed), ``secret``, and ``next_login_turn``, the
    time at which the next login attempt may be looked at (the one line of both logins, see ``login.py``).
    """
    passcode = passcode.strip()
    admin_passcode = admin_passcode.strip()
    if not passcode:
        raise ValueError("the passcode must not be blank")
    if not admin_passcode:
        raise ValueError("the admin passcode must not be blank")

    # The interactive docs of FastAPI are off: they would answer without a login, and load
    # their scripts from a CDN, which the annotator never does.
    app = FastAPI(title="iPad annotator", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.services = services
    app.state.passcode = passcode
    app.state.admin_passcode = admin_passcode
    app.state.secret = secret
    app.state.next_login_turn = 0.0          # when the next login attempt may be looked at
    app.add_middleware(RequireLogin, secret=secret)
    # Added last, so it is the outermost: it sees every answer, the refusals of RequireLogin too.
    app.add_middleware(NoStore)
    register_error_handlers(app)
    app.include_router(router, prefix="/api")
    for extra in routers:
        app.include_router(extra, prefix="/api")
    # Last, so that an address that is a route is always the route: the files only answer what
    # no route wants.
    app.mount("/", WebFiles(directory=WEB_DIR, html=True, check_dir=False), name="web")
    return app


# --------------------------------------------------------------------------- login for everything


class RequireLogin:
    """Refuse (401) every request to ``/api/`` that has no good session cookie of the right role.

    The paths are of three kinds (see the top of this module): the open ones are let through without a
    look; ``/api/admin/…`` needs the admin's cookie; every other path under ``/api/`` needs the expert's. A
    path that is no route at all is sorted in the same way, so for a stranger it is a 401, not a 404 that
    tells him what exists.

    It is an ASGI middleware, the lowest-level kind, written as a class with ``__call__``: it
    sees the request before FastAPI does, so FastAPI never reads the body of a stranger (it would
    read a whole upload before looking at a route's dependencies). A good cookie puts the role and the
    name into ``scope["state"]``, which is ``request.state`` for the routes. (It looks at HTTP requests
    only: the app has no websockets.)

    It also keeps an expert's session that is in use from running out. When the cookie's token is more than
    a day old (``sessions.needs_renewal``), the answer, whatever it is, carries a new session cookie, made
    now and set exactly as the login sets it (``_set_session_cookie``). The browser keeps the new one, so a
    session ends only after 14 days in which the app was not used. The admin's session is not renewed.

    **The admin's writes must say they are JSON.** An admin request whose method is not GET or HEAD (a POST,
    a PUT, a PATCH, a DELETE) must have the header ``Content-Type: application/json`` (a charset after it
    is fine), or it is refused with 415 ``unsupported_media_type`` before any route is called (spec 7.3).
    The reason is a page on another site. It can make the admin's browser send a request to this server, with
    a form that posts to it. A form can only be sent as ``application/x-www-form-urlencoded``,
    ``multipart/form-data`` or ``text/plain``; it cannot be sent as JSON, and a script that tries
    (``fetch`` with that header) is stopped by the browser unless the server agrees to requests from other
    sites, which this one never does. So a request that says it is JSON was not made by such a form.
    The cookie's ``SameSite=Lax`` already keeps the browser from sending it with a cross-site POST; this
    rule does not rely on that.

    The rule is here, and not in each route, because the routes that need it most have no body to refuse
    (delete a project, back up now), and FastAPI looks at the type only of a body that is there. In one
    place no admin route can forget it, and a route added later is covered. The login is not one of these
    requests: it is open, it needs no cookie, and its body model refuses a body that is not JSON by itself.

    **It comes after the cookie.** The order is the usual one: who are you, and then is the request well
    formed. A stranger is refused with the same 401 whatever he sends, so what he sends changes nothing in
    the answer he gets; the 415 is for a client that is logged in and made a mistake (a script that forgot
    the header), and the message tells it which header. A client whose session has run out is told to log
    in first, which is the problem it has first.
    """

    def __init__(self, app: ASGIApp, secret: bytes) -> None:
        self.app = app
        self.secret = secret

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        role = self._role_needed(scope["path"]) if scope["type"] == "http" else None
        if role is not None:
            cookie_name, max_age = _COOKIES[role]
            token = Request(scope).cookies.get(cookie_name, "")
            now = time.time()
            name = read_token(token, role, self.secret, now, max_age)
            if name is None:
                refusal = error_response(401, "unauthorized", _REFUSALS[role])
                await refusal(scope, receive, send)
                return
            if role == ADMIN and scope["method"] not in READ_METHODS and not self._says_json(scope):
                refusal = error_response(415, "unsupported_media_type", _MUST_BE_JSON)
                await refusal(scope, receive, send)
                return
            scope.setdefault("state", {}).update(role=role, annotator=name)
            if needs_renewal(token, self.secret, now):      # (it says no to an admin's token: never renewed)
                cookie = _session_cookie_header(role, name, self.secret, now)
                send = _edit_headers(send, lambda headers: [*headers, cookie])
        await self.app(scope, receive, send)

    @staticmethod
    def _says_json(scope: Scope) -> bool:
        """Whether the request's ``Content-Type`` is ``application/json``, its parameters (a charset) aside.

        Only that media type: the case does not matter and nor do the blanks round it, but a type that starts
        like it (``application/jsonx``) or a parameter that mentions it (``text/plain; charset=application/json``)
        is not it. No ``Content-Type`` at all is not it either.
        """
        content_type = Request(scope).headers.get("content-type", "")
        return content_type.partition(";")[0].strip().lower() == JSON_MEDIA_TYPE

    @staticmethod
    def _role_needed(path: str) -> str | None:
        """The role whose cookie a request to ``path`` needs, or ``None`` if it needs no login."""
        if path in OPEN_PATHS:
            return None
        if path == ADMIN_PREFIX or path.startswith(ADMIN_PREFIX + "/"):
            return ADMIN
        if path.startswith("/api/"):
            return EXPERT
        return None


class NoStore:
    """Tell the browser to keep no copy of any answer of the API: ``Cache-Control: no-store``.

    No image may be stored on the iPad (the spec, section 1), and the answers of the API are the
    X-rays (``display.png``), the masks and the rest of the expert's work. Without a
    ``Cache-Control`` header Safari keeps a picture in its cache, on the iPad's disk; with
    ``no-cache`` it keeps it all the same and only asks the server before using it again.
    ``no-store`` is the value that forbids keeping a copy at all.

    It is set on every answer under ``/api/``, in place of whatever a route set, the logins and
    the refusals included. The page's own files are not answers of the API: they keep their
    ``no-cache`` (``WebFiles``). The answer to an unexpected failure (a 500) is the one that
    Starlette sends from outside every middleware, so it gets the header where it is made
    (``errors.py``). The price of ``no-store``: the picture of an image is downloaded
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


def _set_session_cookie(response: Response, role: str, name: str, secret: bytes, now: float) -> None:
    """Give ``response`` the session cookie of ``role`` for ``name``, with a token made at ``now``.

    This is the one place where a cookie is made: the logins set it, and so does the renewal of an
    expert's session in use (``RequireLogin``). HttpOnly: a script of the page cannot read it.
    SameSite=Lax: another site cannot make the browser send it with a form or a script. No
    "Secure": the address on the home network is plain http, and a cookie marked Secure would
    never be sent there. The path is ``/``, so the browser sends the cookie with every request to the app;
    only the paths under ``/api/`` look at it.
    """
    cookie_name, max_age = _COOKIES[role]
    response.set_cookie(cookie_name, make_token(role, name, secret, now),
                        max_age=max_age, httponly=True, samesite="lax", path="/")


def _session_cookie_header(role: str, name: str, secret: bytes, now: float) -> tuple[bytes, bytes]:
    """The ``Set-Cookie`` header that ``_set_session_cookie`` makes, as a raw ``(name, value)``.

    A middleware adds a header to an answer that a route made as such a pair. Taking it from an
    empty answer that was given the cookie makes it exactly the login's, attributes and all.
    """
    carrier = Response()
    _set_session_cookie(carrier, role, name, secret, now)
    return next(header for header in carrier.raw_headers if header[0] == b"set-cookie")


class WebFiles(StaticFiles):
    """The page's files; a missing folder is a 404, not a crash, and no copy is trusted blindly.

    ``StaticFiles(check_dir=False)`` lets the app start without the folder, but still raises at
    the first request that reaches it. The folder may be missing (a copy of the program without the
    page, a test that points elsewhere), and then the API should still work and ``/`` should say 404.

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


# --------------------------------------------------------------------------- the routes of the app itself


class LoginBody(BaseModel):
    """What the expert's login says. Both fields are text: a passcode that arrives as the number 1234 is a
    mistake of the client (422), not a passcode. Extra keys are ignored on purpose: the client may send a
    field that the route has no use for, and that is no reason to refuse the request.

    The two login bodies are not built on ``RequestBody`` (``text.py``), whose models refuse the character NUL
    in any of their text before a route runs. Here the route decides: the passcode comes first, and a stranger
    is told nothing about the form of his request; a NUL in the passcode only makes it a wrong one (it is kept
    nowhere), and a NUL in the name is refused after a right passcode, as ``invalid_annotator``."""

    passcode: str
    annotator: str


class AdminLoginBody(BaseModel):
    """What the admin's login says: the passcode, as text."""

    passcode: str


router = APIRouter()


@router.post("/login")
async def expert_login(body: LoginBody, request: Request) -> JSONResponse:
    """Check the expert's passcode and, if it is right, start the session: set the cookie.

    The attempt waits for its turn and the passcode is checked (``login.check_passcode``; with nobody
    in line there is no wait): with a wrong one the answer is 401, after one more delay. Then the name:
    it is tidied (white space collapsed) and must be 1 to ``MAX_ANNOTATOR_LENGTH`` characters, none of
    them the character NUL (else 422). The cookie holds it, and it is the annotator that the expert's work
    is recorded for, in rows of PostgreSQL, which keeps no NUL (``text.py``).
    """
    state = request.app.state
    await login.check_passcode(state, body.passcode, state.passcode)
    annotator = " ".join(body.annotator.split())
    if not annotator or len(annotator) > MAX_ANNOTATOR_LENGTH:
        raise ApiError(422, "invalid_annotator",
                       f"the name must have 1 to {MAX_ANNOTATOR_LENGTH} characters")
    if has_nul(annotator):
        raise ApiError(422, "invalid_annotator", "the name must not contain the character NUL (code 0)")

    response = JSONResponse({"annotator": annotator})
    _set_session_cookie(response, EXPERT, annotator, state.secret, time.time())
    return response


@router.post("/admin/login")
async def admin_login(body: AdminLoginBody, request: Request) -> JSONResponse:
    """Check the admin's passcode and, if it is right, start the admin session: set the admin's cookie.

    The same line as the expert's login, the same pause after a wrong passcode, the same refusals
    (``login.check_passcode``). The admin types no name, so the answer is ``{}`` and the token carries the
    word ``admin`` where an expert's has his name. The session lasts 12 hours and is not renewed.
    """
    state = request.app.state
    await login.check_passcode(state, body.passcode, state.admin_passcode)

    response = JSONResponse({})
    _set_session_cookie(response, ADMIN, ADMIN, state.secret, time.time())
    return response


@router.get("/health")
def health(request: Request) -> JSONResponse:
    """Whether the server can do its work: 200 ``{"status": "ok"}``, or 503 ``{"status": "unavailable"}``.

    It needs no login, because Docker asks it (the health check of the ``annotator`` service in
    ``compose.yaml``) and has no cookie. It gives away nothing but yes or no. The answer comes from the
    services (``Services.is_healthy``), which know how to ask the database; a database that does not
    answer is a 503, and the container is then marked unhealthy. The route is a plain ``def``, so FastAPI
    runs it in a thread of its pool and the wait for the database does not stop the other requests.
    """
    if request.app.state.services.is_healthy():
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "unavailable"}, status_code=503)
