"""The expert's API: the routes that the iPad calls, from the list of projects to the verdict on a box.

The dentist works in a web page on the iPad (``annotator/web/``), and the page talks to the server through these
routes. They are the first version's routes, unchanged: the same addresses, the same bodies, the same answers and
the same error codes, so the page did not have to change when the server moved from SQLite files to PostgreSQL.
``router`` holds them; the composition root (``annotator.bootstrap``) hands it to ``create_app`` (``app.py``),
which mounts it under ``/api``.

**The routes.** ``{p}`` is a project name, ``{i}`` an image id, ``{a}`` an annotation number and
``{b}`` a box id. Everything succeeds with status 200 and JSON, unless it says otherwise::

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

The login, ``POST /api/login``, is the app's own route (``app.py``), beside the admin's login and the health
check: the expert logs in there, and every route above needs the cookie it sets.

``width`` and ``height`` of an image are those of the original file (boxes and masks are in its
pixels); ``display.png`` is the picture the iPad draws on, ``display_scale`` times as large (see
``annotator.domain.geometry``). A request with a JSON body must say so with the header ``Content-Type:
application/json``: FastAPI does not guess, and without it the answer is a 422. ``meta`` is a JSON
text inside a multipart form. The fields of a new annotation are ``client_uuid``,
``offset_x``, ``offset_y``, ``label_id`` and, optional, ``unsure``, ``active_seconds`` and
``stroke_count``; an update has ``base_version`` and, optional, ``label_id``, ``unsure``,
``active_seconds``, ``stroke_count`` and, together with a new ``mask``, ``offset_x`` and
``offset_y``. Errors, with their statuses and codes, are in ``errors.py``.

**A route is a thin translation.** It reads the request and checks its shape (the strict models below), calls one
method of the use cases, and returns what that method gave. For example::

    @router.post("/projects/{project}/images/{image}/skip")
    def skip_image(project: ProjectName, image: ImageId, annotator: Annotator, services: AppServices) -> dict:
        return services.work.skip(project, image, annotator)

``ProjectName``, ``ImageId``, ``Annotator`` and ``AppServices`` are FastAPI *dependencies*: small functions that
FastAPI calls before the route, with what the request holds, and whose answers it hands to the route. The first
two check an id of the address (see below). ``Annotator`` is the expert the work is recorded for, whom
``RequireLogin`` (``app.py``) found in the session's cookie and put in ``request.state.annotator``. ``AppServices``
are the use cases, which the app keeps in ``app.state.services`` (a ``Services``: ``work``, ``labels``,
``annotating``).

Nothing else happens in a route. The rules are the domain's, the order of the work (find the project, take its
lock, load, change, save, commit) is the use cases', and the errors are not caught here: the use cases raise them,
and the table in ``errors.py`` turns each into its answer. A few things are the routes' own, because only a route
knows where a value came from:

* **A number in the body is not a number in the address.** "No such label" is 404 when the number is in the
  address (``/labels/9``: there is no such resource) and 422 when it is in the body (``label_id: 9``: the request
  asks for something that cannot be). The use cases raise the same error for both; the routes that read such
  numbers from a body make it a 422 (``_ids_in_the_body``).
* **A new mask needs its offsets.** In an update, ``offset_x`` and ``offset_y`` are optional, but a new ``mask``
  without them cannot be placed; the route says so with a 422 ``invalid_meta``, before any use case is asked.
* **An id of the address is checked before it is looked up.** An annotation number must be a plain run of digits
  that a PostgreSQL ``integer`` can hold, a label number one of 1 to 254, and a project name, an image id or a
  box id must not hold the character NUL, which PostgreSQL does not keep in text. Anything else is simply "no such
  one" (404), the answer of every id that does not exist, and the database is not asked: it would refuse the
  query, and the answer would be a failure of the server. Apart from that, an id is only ever looked up (in the
  database), never joined into the name of a file.

The same character is refused in the bodies, by their models rather than by the routes: every body is built on
``RequestBody`` (``text.py``), and a NUL in any of its text is a body of the wrong shape, 422 ``invalid_request``
(or ``invalid_meta``, in the meta of a drawing), answered before the database is asked.

**The order of the checks of a new drawing** is the first version's, so that a request that is wrong in two ways
gets the answer it always got. First, is there such an image (``work.original_size``: 404, before the upload is
even looked at)? Then the size of the upload (413, before anything is decoded), then the ``meta`` (422), and only
then ``annotating.create``, which measures the drawing against the image, decodes it, places it and saves it
(``application/annotating.py`` says in what order, and why). The size of the image comes from the database: no
route opens a picture, except ``display.png``, which sends it.

**Plain ``def`` routes.** FastAPI runs a route that is a plain ``def`` in a thread of its pool, so a request
that waits (for the database, or for the lock of a project that another request is changing) holds up no other
request. Each use case borrows a connection from the engine's pool for the length of its unit of work and gives
it back before it returns, so two requests that run at once never share one.
"""

import json
import re
from contextlib import contextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from starlette.responses import Response

from annotator.application.services import Services
from annotator.domain.errors import UnknownBox, UnknownImage, UnknownLabel, UnknownProject
from annotator.domain.labels import MAX_LABELS
from annotator.interfaces.web.app import MAX_ANNOTATOR_LENGTH  # noqa: F401  (listed with the limits below)
from annotator.interfaces.web.errors import ApiError, describe_problems
from annotator.interfaces.web.text import RequestBody, has_nul

# The most that a mask upload may be, in bytes. A drawing's PNG is a few kilobytes; a bigger one
# is a mistake, and is refused without being decoded.
MAX_MASK_BYTES = 8 * 1024 * 1024

# Limits on what a request may say. None of them is near a real value; they stop a mistake from
# turning into a 500 (a number too big for the database, for instance) instead of a clear 422.
# One more limit, MAX_ANNOTATOR_LENGTH (80 characters of the expert's name), belongs to the login:
# it is checked in app.py, where the name is read, and imported above so that the list is whole.
MAX_OFFSET = 100_000            # display pixels (a display image is at most 4096 across)
MAX_COUNT = 1_000_000           # strokes in one drawing
MAX_REASON_LENGTH = 200
MAX_CLIENT_UUID_LENGTH = 100


# --------------------------------------------------------------------------- what a request holds


def app_services(request: Request) -> Services:
    """The use cases of the app: what ``create_app`` was given, kept in ``app.state.services``."""
    return request.app.state.services


def current_annotator(request: Request) -> str:
    """The annotator of the session: what ``RequireLogin`` found in the cookie."""
    return request.state.annotator


# No project name, image id or box id holds the character NUL, which PostgreSQL cannot keep, and a
# query that names one is refused with an error, which would be answered as a failure of the server
# (500): see text.py. An id of the address with a NUL is therefore looked up nowhere: it is "no such
# one", raised here as the use case raises it for any other id that does not exist.


def project_name(project: str) -> str:
    """The project's name in the address; a name that no project can have is "no such project"."""
    if has_nul(project):
        raise UnknownProject(project)
    return project


def image_id(image: str) -> str:
    """The image's id in the address; an id that no image can have is "no such image"."""
    if has_nul(image):
        raise UnknownImage(image)
    return image


def box_id(box: str) -> str:
    """The box's id in the address; an id that no box can have is "no such box"."""
    if has_nul(box):
        raise UnknownBox(box)
    return box


# Annotation and label numbers must be plain digits: ``int()`` would also take " 7", "+7", "1_0"
# and digits of other alphabets. They must also be numbers that can exist, because PostgreSQL does
# not answer "no such row" for a number that its column cannot hold: it refuses the query ("integer
# out of range"), which would be a failure of the server (500). An annotation's number is a
# PostgreSQL ``integer`` (an identity column: 1 to 2**31 - 1), and a label's is 1 to 254
# (MAX_LABELS), the only numbers a label is ever given. Any other number is "no such one", and no
# query is made. (The first version kept its numbers in SQLite, whose integers have 64 bits.) The
# text is read only if it has at most ten digits, as many as the largest integer has, so ``int()``
# is never handed a long one.
_PLAIN_NUMBER = re.compile(r"[0-9]{1,10}")
MAX_ANNOTATION_NUMBER = 2**31 - 1       # the largest PostgreSQL integer: annotations.annotation_id


def annotation_number(annotation: str) -> int:
    """The number of the annotation in the address; a thing that is no annotation's number is "no such one"."""
    if not (_PLAIN_NUMBER.fullmatch(annotation) and 1 <= int(annotation) <= MAX_ANNOTATION_NUMBER):
        raise ApiError(404, "unknown_annotation",
                       f"there is no annotation with the number {annotation!r}")
    return int(annotation)


def label_number(label: str) -> int:
    """The number of the label in the address; a thing that is no label's number is "no such one"."""
    if not (_PLAIN_NUMBER.fullmatch(label) and 1 <= int(label) <= MAX_LABELS):
        raise ApiError(404, "unknown_label", f"there is no label with the number {label!r}")
    return int(label)


AppServices = Annotated[Services, Depends(app_services)]
Annotator = Annotated[str, Depends(current_annotator)]
ProjectName = Annotated[str, Depends(project_name)]
ImageId = Annotated[str, Depends(image_id)]
BoxId = Annotated[str, Depends(box_id)]
AnnotationNumber = Annotated[int, Depends(annotation_number)]
LabelNumber = Annotated[int, Depends(label_number)]


# The types of the numbers and ids in a request, with their limits (see MAX_OFFSET...). Whether
# 5.0, "5" or true is accepted where a whole number is wanted is not decided here but by ``_Body``.
Offset = Annotated[int, Field(ge=-MAX_OFFSET, le=MAX_OFFSET)]
LabelId = Annotated[int, Field(ge=1, le=MAX_LABELS)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=MAX_COUNT)]
Uuid = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                        max_length=MAX_CLIENT_UUID_LENGTH)]


class _Body(RequestBody):
    """What the bodies of the requests have in common: every field strict, extra keys ignored.

    *Strict* is what refuses a float (``5.0``) or a string (``"5"``) where a whole number is
    wanted, a number where text is wanted and ``1`` or ``"true"`` where a boolean is wanted. The
    default, *lax*, would accept all of those and quietly turn them into what the field is.
    Extra keys are ignored on purpose: the client may send a field that a route has no use for
    (a ``client_uuid`` in an update, say) and that is no reason to refuse the request.

    And no text in a body may hold the character NUL, which PostgreSQL cannot keep: that rule is
    inherited from ``RequestBody`` (``text.py``), which every body of the API is built on.
    """

    model_config = ConfigDict(strict=True)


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


@contextmanager
def _ids_in_the_body():
    """Make "no such label" and "no such box" a 422 where the number came in the *body*.

    The same exception means 404 when the number is in the address (``errors.py`` says so for
    every route), but in a body it is the request that is wrong, not the thing that is missing.
    """
    try:
        yield
    except UnknownLabel as error:
        raise ApiError(422, "unknown_label", str(error)) from error
    except UnknownBox as error:
        raise ApiError(422, "unknown_box", str(error)) from error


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


# --------------------------------------------------------------------------- the routes


router = APIRouter()


@router.get("/projects")
def read_projects(services: AppServices) -> list[dict]:
    """The active projects, each with its progress, or with the reason it cannot be used now."""
    return services.work.projects()


@router.get("/projects/{project}/queue")
def read_queue(project: ProjectName, services: AppServices) -> dict:
    """The images still to do, in the order to do them, and the progress of the project."""
    return services.work.queue(project)


@router.get("/projects/{project}/review")
def read_review(project: ProjectName, services: AppServices) -> list[dict]:
    """The finished images, the one finished last first."""
    return services.work.review(project)


@router.get("/projects/{project}/images/{image}")
def read_image(project: ProjectName, image: ImageId, services: AppServices) -> dict:
    """What the screen of an image needs: its size, status, boxes and annotations."""
    return services.work.image(project, image)


@router.get("/projects/{project}/images/{image}/display.png")
def read_display_png(project: ProjectName, image: ImageId, services: AppServices) -> FileResponse:
    """The picture to draw on (made the first time it is asked for, then kept in the cache)."""
    return FileResponse(services.work.display_png(project, image), media_type="image/png")


@router.post("/projects/{project}/images/{image}/open")
def open_image(project: ProjectName, image: ImageId, annotator: Annotator, services: AppServices) -> dict:
    """The expert starts working on the image.

    A new image or a skipped one becomes ``in_progress``. An image that is ``done`` (opened from
    the review list) stays done, with the annotator and the time it had; one that is already in
    progress is left alone too.
    """
    return services.work.open(project, image, annotator)


@router.post("/projects/{project}/images/{image}/skip")
def skip_image(project: ProjectName, image: ImageId, annotator: Annotator, services: AppServices) -> dict:
    """Put the image aside; it comes back after the others."""
    return services.work.skip(project, image, annotator)


@router.post("/projects/{project}/images/{image}/done")
def finish_image(project: ProjectName, image: ImageId, annotator: Annotator, services: AppServices) -> dict:
    """Mark the image as done, if every one of its boxes is resolved; else 409 and which are not."""
    return services.work.finish(project, image, annotator)


@router.post("/projects/{project}/images/{image}/heartbeat")
def add_heartbeat(project: ProjectName, image: ImageId, body: HeartbeatBody, services: AppServices) -> dict:
    """Add the seconds the expert spent on the image since the last heartbeat."""
    return services.work.heartbeat(project, image, body.seconds)


@router.get("/projects/{project}/labels")
def read_labels(project: ProjectName, services: AppServices) -> list[dict]:
    """The project's labels, the one used most recently first."""
    return services.labels.list(project)


@router.post("/projects/{project}/labels")
def add_label(project: ProjectName, body: LabelBody, annotator: Annotator, services: AppServices) -> dict:
    """Make a label. 409 ``exists`` or ``near_match`` (unless ``force``), 422 for a bad name."""
    return services.labels.create(project, body.name, annotator, force=body.force)


@router.patch("/projects/{project}/labels/{label}")
def rename_label(project: ProjectName, label: LabelNumber, body: RenameBody, services: AppServices) -> dict:
    """Give a label a new name; every annotation that uses it shows the new name."""
    return services.labels.rename(project, label, body.name)


@router.delete("/projects/{project}/labels/{label}")
def remove_label(project: ProjectName, label: LabelNumber, services: AppServices) -> dict:
    """Delete a label that no annotation uses (409 ``in_use`` otherwise); returns the label."""
    return services.labels.delete(project, label)


@router.post("/projects/{project}/images/{image}/annotations")
def add_annotation(project: ProjectName, image: ImageId, annotator: Annotator, services: AppServices,
                   mask: Annotated[UploadFile, File()], meta: Annotated[str, Form()]) -> dict:
    """Save a new drawing. ``mask`` is the PNG of the crop, ``meta`` the JSON text described above.

    The same ``client_uuid`` again is not a new annotation: the one saved first is returned, so
    a Save that is tapped twice or sent again after a timeout saves once.
    """
    services.work.original_size(project, image)           # the first thing: is there an image?
    png = _read_mask(mask)
    values = _parse_meta(NewAnnotationMeta, meta)
    with _ids_in_the_body():
        return services.annotating.create(
            project, image, annotator, client_uuid=values.client_uuid, mask_png=png,
            offset_xy=(values.offset_x, values.offset_y), label_id=values.label_id, unsure=values.unsure,
            active_seconds=values.active_seconds, stroke_count=values.stroke_count)


@router.put("/projects/{project}/annotations/{annotation}")
def change_annotation(project: ProjectName, annotation: AnnotationNumber, annotator: Annotator,
                      services: AppServices, meta: Annotated[str, Form()],
                      mask: Annotated[UploadFile | None, File()] = None) -> dict:
    """Change an annotation as a new version: drawing, label or flag. 409 if the version is old.

    A new drawing can move the annotation to another box. If that leaves a box of a done image
    open, the image goes back to the queue, in the same transaction as the change; so do the
    deletion, the links and the box decisions below (the rule is the image's, in the domain).
    """
    changes = _parse_meta(AnnotationChanges, meta)
    png = offset = None
    if mask is not None:
        png = _read_mask(mask)
        if changes.offset_x is None or changes.offset_y is None:
            raise ApiError(422, "invalid_meta",
                           "meta needs offset_x and offset_y to go with a new mask")
        offset = (changes.offset_x, changes.offset_y)
    with _ids_in_the_body():
        return services.annotating.update(
            project, annotation, annotator, base_version=changes.base_version, mask_png=png, offset_xy=offset,
            label_id=changes.label_id, unsure=changes.unsure, active_seconds=changes.active_seconds,
            stroke_count=changes.stroke_count)


@router.delete("/projects/{project}/annotations/{annotation}")
def remove_annotation(project: ProjectName, annotation: AnnotationNumber, base_version: int,
                      annotator: Annotator, services: AppServices) -> dict:
    """Delete an annotation (softly, as a new version). 409 if ``base_version`` is old."""
    return services.annotating.delete(project, annotation, base_version, annotator)


@router.put("/projects/{project}/annotations/{annotation}/links")
def change_links(project: ProjectName, annotation: AnnotationNumber, body: LinksBody,
                 annotator: Annotator, services: AppServices) -> dict:
    """Set by hand the boxes an annotation belongs to. 422 for a box that is not on its image."""
    with _ids_in_the_body():
        return services.annotating.set_links(project, annotation, body.base_version, body.box_ids, annotator)


@router.get("/projects/{project}/annotations/{annotation}/mask.png")
def read_mask_png(project: ProjectName, annotation: AnnotationNumber, services: AppServices) -> Response:
    """The mask of the current version, cut to its box; ``X-Bbox`` says where it goes."""
    png, bbox = services.annotating.mask_png(project, annotation)
    # (It is a different picture after each new drawing, at the same address: it is never kept by the
    # browser, like every answer of the API, so it is always fetched anew. See NoStore, in app.py.)
    return Response(png, media_type="image/png", headers={"X-Bbox": ",".join(str(side) for side in bbox)})


@router.post("/projects/{project}/boxes/{box}/decision")
def decide_box(project: ProjectName, box: BoxId, body: DecisionBody, annotator: Annotator,
               services: AppServices) -> list[dict]:
    """Flag a box as wrong, or take the flag back; returns the status of its image's boxes.

    Taking the flag back on a done image sends it back to the queue (see ``change_annotation``).
    """
    return services.annotating.decide_box(project, box, body.decision, body.reason, annotator)
