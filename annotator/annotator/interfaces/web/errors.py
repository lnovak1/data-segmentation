"""The errors of the HTTP API: one place that says which problem is which answer.

Every answer that is not a success is JSON with at least two keys::

    {"error": "version_conflict", "message": "the annotation is at version 3, ...",
     "current_version": 3}

``error`` is a short code that never changes: it is what the client switches on (the web page has
its own texts, in Portuguese and English, for the codes it knows). ``message`` is a sentence in
English for the person who maintains the app, and for the logs. Some errors carry more keys, as
the example does.

**Which problem is which answer.** The domain and the application raise their own exception classes
(``domain/errors.py`` and ``application/errors.py``), and neither knows what HTTP is. The routes do not
catch them one by one: ``DOMAIN_ERRORS`` below is the whole table, and ``register_error_handlers`` gives it
to the app, which turns an exception that comes out of a route into its answer. The table holds the
classes of both families. Only those classes are in it, never a general one such as ``KeyError``,
``ValueError`` or ``OSError``: a bug that raises one of those must show as a failure of the server (500),
not be taken for a mistake of the client. An error of the two families that is *not* in the table is the
same: a class somebody forgot to map is a failure to fix, not an answer to invent.

======================  ======  ===========================================================
what                    status  codes
======================  ======  ===========================================================
not found               404     unknown_project, unknown_image, unknown_annotation,
                                unknown_box, unknown_label, file_missing, project_broken,
                                not_found
refused input           422     invalid_request, invalid_meta, invalid_annotator, invalid_label,
                                invalid_path, empty_mask, invalid_mask, crop_too_large,
                                unreadable_image, unsupported_image, and ``unknown_label`` /
                                ``unknown_box`` when the number is in the *body*
too big                 413     mask_too_large
wrong kind of body      415     unsupported_media_type (an admin request that changes something does not
                                say it is JSON; ``RequireLogin`` in app.py sends it, not a route)
conflicts               409     version_conflict, exists, near_match, in_use, limit,
                                unresolved_boxes, project_problems, server_running
not logged in           401     unauthorized, wrong_passcode
too many login          429     too_many_attempts (the line of login attempts is full; the
attempts at once                body has ``retry_after``, in seconds)
wrong method            405     method_not_allowed (any other status that routing itself
                                raises is ``http_error``)
the disk said no        500     export_failed (an export could not be written or listed) and
                                backup_failed (a backup could not be made, listed or put back):
                                the body's message has the system's own words
a bug                   500     internal_error
======================  ======  ===========================================================

A number that does not exist is **404 when it is in the address** (``/annotations/9``: there is no
such resource) and **422 when it is in the body** (``label_id: 9``: the request asks for
something that cannot be). The same exception class, ``UnknownLabel`` or ``UnknownBox``, means both; the
table says 404 and the routes with such numbers in their bodies turn it into a 422 (the expert API does it
where the body is read).

``not_found`` is the code of a routing 404 (an address that is no route) and also of ``UnknownExport``, a file that is
none of the project's exports (``admin_api.py``), and of ``UnknownBackup``, a file that is none of the backups: all say
"there is nothing at this address". ``export_failed`` and ``backup_failed`` are 500s with codes of their own because
they are not bugs: the folder of the exports or of the backups cannot be written (the permissions of ``./exports`` or
``./backups`` on the host, a full disk), or ``pg_dump`` cannot reach the database; the admin can fix it, and the page says
so in words. ``server_running`` (409) is a restore asked while a server holds the database; the admin screen has no restore
(it is a command, which needs the server stopped), so no route raises it, and it has its row so that the day one does it is
told as what it is and not as a failure of the server.

Two codes serve two kinds of thing, and say which by the route they come from: ``exists`` is a label with that name
(expert API) or a project with that name (admin API), and ``in_use`` is a label that annotations use or a project
that has work in it. Each page has the sentence for the meaning it needs (the iPad's page ``error.exists``, the
admin's ``admin.error.exists``). Two more are the admin's: ``project_problems`` (409) carries ``report``, the report
of the check that found problems, and ``invalid_path`` (422) says that a project's images folder cannot be read
(``admin_api.py`` has the cases).

**Adding an error.** Give the new exception class a row in ``DOMAIN_ERRORS``: its status, its code, and
(if the answer must carry more than the message) a function that takes the exception and gives the extra
keys. Nothing else changes. (``tests/test_web_app.py`` fails for a class of the program that has no row and is
not named there as one that is never answered as it is.)
"""

from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from annotator.application.errors import (
    BackupFailed,
    CropTooLarge,
    ExportFailed,
    ImageFileMissing,
    LabelTaken,
    LabelTooSimilar,
    ProjectBroken,
    ProjectProblems,
    ServerRunning,
    UnknownBackup,
    UnknownExport,
    UnreadableImage,
    UnsupportedImage,
)
from annotator.domain.errors import (
    EmptyMask,
    InvalidLabelName,
    InvalidMask,
    InvalidPath,
    InvalidProjectName,
    InvalidQueueOrder,
    LabelInUse,
    LabelLimit,
    ProjectExists,
    ProjectHasWork,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownLabel,
    UnknownProject,
    UnresolvedBoxes,
    VersionConflict,
)


class ApiError(Exception):
    """A route's way of saying "answer with this status and this error", wherever it is raised.

    ``extra`` are more keys for the JSON answer (``retry_after`` for ``too_many_attempts``). The
    answer is made by ``register_error_handlers``. It is for the answers that have no class of their
    own in the domain or the application, such as a refused login: a rule that was broken has a class
    and a row in the table.
    """

    def __init__(self, status: int, code: str, message: str, **extra):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.extra = extra


def error_response(status: int, code: str, message: str, *, headers: dict | None = None,
                   **extra) -> JSONResponse:
    """The JSON answer for an error: ``{"error": code, "message": message, **extra}``."""
    return JSONResponse({"error": code, "message": message, **extra}, status_code=status,
                        headers=headers)


def describe_problems(problems: list[dict]) -> tuple[str, list[dict]]:
    """Turn the list of problems that pydantic finds in a request into what the answer carries.

    ``problems`` is ``errors()`` of a ``ValidationError`` or of a ``RequestValidationError``:
    dicts with the place of the problem (``loc``) and what is wrong (``msg``). Returns the
    sentence for ``message`` and the list for ``details``, ``[{"field": "body.name", "message":
    "Field required"}, ...]``. The rest of what pydantic knows (the value that was sent, ...) is
    left out: it can be large, and it is not always JSON.
    """
    details = [{"field": ".".join(str(part) for part in problem["loc"]),
                "message": problem["msg"]} for problem in problems]
    sentence = "; ".join(f"{detail['field']}: {detail['message']}" if detail["field"]
                         else detail["message"] for detail in details)
    return sentence, details


# (exception class, status, error code, function that gives the extra keys of the answer or None)
# The message of the answer is always str(exception): the domain and the application write them for people.
_Extra = Callable[[Exception], dict]
DOMAIN_ERRORS: tuple[tuple[type[Exception], int, str, _Extra | None], ...] = (
    # something that is not there
    (UnknownProject, 404, "unknown_project", None),
    (ProjectBroken, 404, "project_broken", None),
    (UnknownImage, 404, "unknown_image", None),
    (UnknownAnnotation, 404, "unknown_annotation", None),
    (UnknownBox, 404, "unknown_box", None),
    (UnknownLabel, 404, "unknown_label", None),
    (ImageFileMissing, 404, "file_missing", None),
    (UnknownExport, 404, "not_found", None),
    (UnknownBackup, 404, "not_found", None),
    # input that cannot be accepted
    (EmptyMask, 422, "empty_mask", None),
    (InvalidMask, 422, "invalid_mask", None),
    (InvalidLabelName, 422, "invalid_label", None),
    (UnreadableImage, 422, "unreadable_image", None),
    (UnsupportedImage, 422, "unsupported_image", None),
    (CropTooLarge, 422, "crop_too_large", None),
    # input that cannot be accepted: the admin's (a project name or a queue order that breaks its rule is a
    # request of the wrong shape, like any other; a path the data folder refuses has a code of its own)
    (InvalidPath, 422, "invalid_path", None),
    (InvalidProjectName, 422, "invalid_request", None),
    (InvalidQueueOrder, 422, "invalid_request", None),
    # the work was changed by someone else, or the rules do not allow it
    (VersionConflict, 409, "version_conflict", lambda error: {"current_version": error.current_version}),
    (LabelTaken, 409, "exists", lambda error: {"label": error.label}),
    (LabelTooSimilar, 409, "near_match", lambda error: {"candidates": error.candidates}),
    (LabelInUse, 409, "in_use", None),
    (LabelLimit, 409, "limit", None),
    (UnresolvedBoxes, 409, "unresolved_boxes", lambda error: {"box_ids": error.box_ids}),
    # ... the admin's: a project that exists, a project that has work in it, and a request that has problems
    # (the answer carries the report of the check, for the page to show every one of them)
    (ProjectExists, 409, "exists", None),
    (ProjectHasWork, 409, "in_use", None),
    (ProjectProblems, 409, "project_problems", lambda error: {"report": error.report}),
    # the disk said no to an export (the message has the system's words, and no path)
    (ExportFailed, 500, "export_failed", None),
    # ... or to a backup, or pg_dump did (the message ends with the reason, without a path or a password); and a
    # restore that waits for the server to be stopped
    (BackupFailed, 500, "backup_failed", None),
    (ServerRunning, 409, "server_running", None),
)

# The statuses that routing and the static files raise by themselves, with the codes they get.
_HTTP_CODES = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed"}


def register_error_handlers(app: FastAPI) -> None:
    """Teach the app to answer every exception of the table, and the framework's own, in JSON.

    Besides ``DOMAIN_ERRORS``: ``ApiError`` (raised by the routes), ``RequestValidationError`` (a
    request of the wrong shape, 422), ``HTTPException`` (a path that does not exist, a method
    that is not allowed) and, last, any other exception (500 with no details: the traceback goes to the
    console of the server, not to the client).
    """
    for exception, status, code, extra in DOMAIN_ERRORS:
        app.add_exception_handler(exception, _handler_for(status, code, extra))
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected)


def _handler_for(status: int, code: str, extra: _Extra | None):
    """A handler that answers ``status`` and ``code`` with the message of the exception."""

    async def handle(request: Request, exc: Exception) -> JSONResponse:
        return error_response(status, code, str(exc), **(extra(exc) if extra else {}))

    return handle


async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.status, exc.code, exc.message, **exc.extra)


async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    sentence, details = describe_problems(exc.errors())
    return error_response(422, "invalid_request", f"the request is not valid: {sentence}",
                          details=details)


async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = _HTTP_CODES.get(exc.status_code, "http_error")
    return error_response(exc.status_code, code, str(exc.detail), headers=exc.headers)


async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    # Starlette sends this answer and then raises the exception again, which is what makes the
    # server print the traceback. The client gets no detail of it. It is sent from outside every
    # middleware, so the "keep no copy" of every API answer (NoStore, in app.py) is set here.
    return error_response(500, "internal_error",
                          "the server failed to do this; its console has the details",
                          headers={"Cache-Control": "no-store"})
