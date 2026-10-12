"""The errors of the HTTP API: one place that says which problem is which answer.

Every answer that is not a success is JSON with at least two keys::

    {"error": "version_conflict", "message": "the annotation is at version 3, ...",
     "current_version": 3}

``error`` is a short code that never changes: it is what the client switches on (the web page has
its own texts, in Portuguese and English, for the codes it knows). ``message`` is a sentence in
English for the person who maintains the app, and for the logs. Some errors carry more keys, as
the example does.

**Which problem is which answer.** The domain modules raise their own exception classes; the
routes do not catch them one by one. ``DOMAIN_ERRORS`` below is the whole table, and
``register_error_handlers`` gives it to the app, which turns an exception that comes out of a
route into its answer. Only
those classes are in the table, never a general one such as ``KeyError``, ``ValueError`` or
``OSError``: a bug that raises one of those must show as a failure of the server (500), not be
taken for a mistake of the client.

======================  ======  ===========================================================
what                    status  codes
======================  ======  ===========================================================
not found               404     unknown_project, unknown_image, unknown_annotation,
                                unknown_box, unknown_label, file_missing, project_broken,
                                not_found
refused input           422     invalid_request, invalid_meta, invalid_annotator, invalid_label,
                                empty_mask, invalid_mask, crop_too_large, unreadable_image,
                                unsupported_image, and ``unknown_label`` / ``unknown_box`` when
                                the number is in the *body*
too big                 413     mask_too_large
conflicts               409     version_conflict, exists, near_match, in_use, limit,
                                unresolved_boxes
not logged in           401     unauthorized, wrong_passcode
too many login          429     too_many_attempts (the line of login attempts is full; the
attempts at once                body has ``retry_after``, in seconds)
wrong method            405     method_not_allowed (any other status that routing itself
                                raises is ``http_error``)
the server's own data   500     project_error (a damaged boxes file...), internal_error
is wrong, or a bug
======================  ======  ===========================================================

A number that does not exist is **404 when it is in the address** (``/annotations/9``: there is no
such resource) and **422 when it is in the body** (``label_id: 9``: the request asks for
something that cannot be). The same exception class, ``LabelNotFoundError`` or ``UnknownBoxError``,
means both; the table says 404 and the routes with such numbers in their bodies turn it into a 422
(``annotator.server`` does it where the body is read).
"""

import logging
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.exceptions import HTTPException as StarletteHTTPException

from annotator.annotations import UnknownAnnotationError, VersionConflictError
from annotator.boxes import UnknownBoxError
from annotator.images import UnknownImageError
from annotator.labels import (
    LabelExistsError,
    LabelInUseError,
    LabelInvalidError,
    LabelLimitError,
    LabelNearMatchError,
    LabelNotFoundError,
)
from annotator.masks import EmptyMaskError, InvalidMaskError
from annotator.project import ProjectError

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """A route's way of saying "answer with this status and this error", wherever it is raised.

    ``extra`` are more keys for the JSON answer (``box_ids`` for ``unresolved_boxes``). The
    answer is made by ``register_error_handlers``.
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
# The message of the answer is always str(exception): the domain modules write them for people.
_Extra = Callable[[Exception], dict]
DOMAIN_ERRORS: tuple[tuple[type[Exception], int, str, _Extra | None], ...] = (
    # a number or an id of the address that is not there
    (UnknownImageError, 404, "unknown_image", None),
    (UnknownAnnotationError, 404, "unknown_annotation", None),
    (UnknownBoxError, 404, "unknown_box", None),
    (LabelNotFoundError, 404, "unknown_label", None),
    # input that cannot be accepted
    (EmptyMaskError, 422, "empty_mask", None),
    (InvalidMaskError, 422, "invalid_mask", None),
    (LabelInvalidError, 422, "invalid_label", None),
    (UnidentifiedImageError, 422, "unreadable_image", None),     # a file that is not a picture
    (Image.DecompressionBombError, 422, "unreadable_image", None),
    # the work was changed by someone else, or the rules do not allow it
    (VersionConflictError, 409, "version_conflict",
     lambda error: {"current_version": error.current_version}),
    (LabelExistsError, 409, "exists", lambda error: {"label": error.existing}),
    (LabelNearMatchError, 409, "near_match", lambda error: {"candidates": error.candidates}),
    (LabelInUseError, 409, "in_use", None),
    (LabelLimitError, 409, "limit", None),
)

# The statuses that routing and the static files raise by themselves, with the codes they get.
_HTTP_CODES = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed"}


def register_error_handlers(app: FastAPI) -> None:
    """Teach the app to answer every exception of the table, and the framework's own, in JSON.

    Besides ``DOMAIN_ERRORS``: ``ApiError`` (raised by the routes), ``RequestValidationError`` (a
    request of the wrong shape, 422), ``HTTPException`` (a path that does not exist, a method
    that is not allowed), ``FileNotFoundError`` (a file of the data has gone, 404),
    ``ProjectError`` (a project's own files are damaged, 500) and, last, any other exception
    (500 with no details: the traceback goes to the console of the server, not to the client).
    """
    for exception, status, code, extra in DOMAIN_ERRORS:
        app.add_exception_handler(exception, _handler_for(status, code, extra))
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(FileNotFoundError, _file_missing)
    app.add_exception_handler(ProjectError, _project_error)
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


async def _file_missing(request: Request, exc: FileNotFoundError) -> JSONResponse:
    return error_response(404, "file_missing", f"a file of the project is missing: {exc.filename}"
                          if exc.filename else str(exc))


async def _project_error(request: Request, exc: ProjectError) -> JSONResponse:
    # Handled here, so the server's console would otherwise say nothing about it.
    logger.warning("%s %s: %s", request.method, request.url.path, exc)
    return error_response(500, "project_error", str(exc))


async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    # Starlette sends this answer and then raises the exception again, which is what makes the
    # server print the traceback. The client gets no detail of it. It is sent from outside every
    # middleware, so the "keep no copy" of every API answer (annotator.server.NoStore) is set here.
    return error_response(500, "internal_error",
                          "the server failed to do this; its console has the details",
                          headers={"Cache-Control": "no-store"})
