"""The admin's API: the routes that the admin screen calls, to set projects up and to look after them.

The admin works in a page in the browser of the Mac (``annotator/web/admin/``, served at ``/admin/``), and the page
talks to the server through these routes. They are the expert API's sister (``expert_api.py``): the same kind of thin
translation, for the other person. ``router`` holds them; the composition root (``annotator.bootstrap``) hands it,
beside the expert's, to ``create_app`` (``app.py``), which mounts it under ``/api``. The router has the prefix
``/admin``, so every address below is under ``/api/admin``.

**The routes.** ``{p}`` is a project's name. Everything succeeds with status 200 and JSON, unless it says otherwise::

    GET    /api/admin/data                      {folders: [{path, images}], json_files: [path]}
    POST   /api/admin/projects/check            {name, images_dir, boxes_file?, queue_file?, queue_order?} -> report
    POST   /api/admin/projects                  the same body -> the project's summary (201)
    GET    /api/admin/projects                  [summary]
    PATCH  /api/admin/projects/{p}              {queue_order?, archived?} -> the project's summary
    POST   /api/admin/projects/{p}/refresh      -> {added, missing, requeued, problems}
    DELETE /api/admin/projects/{p}              -> the deleted project's summary, as it was
    POST   /api/admin/projects/{p}/exports      {include_unfinished} -> {file, images, annotations, bytes}
    GET    /api/admin/projects/{p}/exports      [{file, created_at, bytes}], newest first
    GET    /api/admin/projects/{p}/exports/{f}  the file, as an attachment
    POST   /api/admin/backups                   -> {file, kind, created_at, bytes}
    GET    /api/admin/backups                   [{file, kind, created_at, bytes}], newest first

The login, ``POST /api/admin/login``, is the app's own route (``app.py``), beside the expert's login and the health
check: the admin logs in there, and every route above needs the cookie it sets.

* **data** is what the new-project form offers in its dropdowns: the folders below the data root that hold pictures
  (with how many) and its ``.json`` files, as the data folder lists them (``DataFolder.listing``).
* **check** looks at a request for a new project and answers with a *report* (``application/views.py``)::

      {"name", "images", "boxes", "groups": [{"name", "images"}], "queue_order", "problems", "warnings"}

  It writes nothing. The ``problems`` block the creation and the ``warnings`` do not; each is a sentence in English
  for a person, listing every problem at once, not only the first. A request that has problems is still a good
  question: the answer is 200, and the report is the answer. ``queue_order`` is what the request gave or, if it gave
  none, the order the queue file lists its groups in: the form shows it, to be reordered.
* **create** is the same request, looked at again (a check is true only for the moment it was made) and, if it has
  no problem, carried out: 201 and the new project's *summary*. If it has any, nothing is made and the answer is 409
  ``project_problems`` with the report in the body.
* **projects** lists every project, archived ones included, each as a *summary*
  (``Queries.project_summaries``)::

      {"name", "archived", "created_at", "images_dir", "boxes_file", "queue_file", "queue_order", "groups",
       "images_total", "images_done", "images_missing", "boxes_total", "boxes_resolved", "annotations",
       "last_activity", "can_delete"}

  ``can_delete`` is true while the project has no annotation (a deleted one counts) and no verdict on a box: the
  admin screen shows its Delete button only then.
* **patch** changes the queue order and/or archives or unarchives the project; what is not given is not changed. An
  archived project is hidden from the expert (his routes answer "no such project") and loses nothing.
* **refresh** looks at the images folder and the queue file again: new pictures are registered, pictures whose file
  has gone are flagged (they stay, with their work), and the queue is worked out again. ``problems`` is always there,
  an empty list when no file was skipped; its lines, like those of a report, are sentences in English for the admin.
* **delete** removes a project that has no work in it (the images, boxes and labels it owns go with it). A project
  with work is 409 ``in_use``: archive it instead.
* **exports** write a project's annotations as one COCO file and give the files back (``application/export.py``,
  ``infrastructure/coco.py``). ``POST`` makes a new file in ``exports/<project>/`` and answers with its name, how many
  images and annotations it holds and its size in bytes. ``include_unfinished`` (default false) puts every image of
  the project in, each with its status; false, only the images that are done. It reads the database as it was at one
  moment, so it can be pressed while the expert works, and it never overwrites an earlier file. ``GET`` lists the
  project's files, newest first, each with the UTC second in its name as ``created_at``. The last route sends one
  file with ``Content-Disposition: attachment``. ``{f}`` is checked against the pattern of an export's name and
  against what the project's folder holds, and is never joined into a path as it came (spec 7.2). An archived project
  can be exported.
* **backups** copy the whole database into a file of ``backups/`` and list the files (``application/backups.py``,
  ``infrastructure/pg_backup.py``). ``POST`` makes a *manual* backup with ``pg_dump``, which reads a consistent snapshot
  and waits for nobody, so the button can be pressed while the expert works; it answers with the file's name, its kind
  (``manual``), the UTC second in its name as ``created_at`` and its size in bytes. The request has no fields to fill in:
  the body is there to say that it is JSON (the middleware insists), and what it holds is not read, so a client cannot
  ask for another kind of backup (an ``auto`` one prunes the older automatic ones). ``GET`` lists the files of every
  kind (``auto``, ``manual``, ``pre-restore``, from the prefix of the name), newest first. There is no download of a backup
  and no restore here: a backup holds the whole database, patient-derived masks included, and stays in the folder of
  the computer; a restore replaces every table, so it is a command that runs with the server stopped
  (``python -m annotator restore``).

**Who may ask.** Everything under ``/api/admin/`` needs the admin's cookie; the expert's is no cookie at all, and a
stranger is refused the same way (401). The check is the middleware's (``RequireLogin`` in ``app.py``), before FastAPI
reads a byte of the request. So is another rule: **every admin request that changes something must say it is JSON**
(``Content-Type: application/json``), or it is refused with 415 before a route is called. A form on another site
cannot send that header, so it cannot make the admin's browser change anything here (spec 7.3). A request with no
body to send, such as a delete, sends ``{}``.

**A route is a thin translation** (``expert_api.py`` says more): it reads the request, checks its shape, calls one
method of ``services.projects`` and returns what that method gave. The rules are the domain's, the order of the work
is the use case's, and the errors are not caught here: the table in ``errors.py`` turns each into its answer. The
admin's are::

    404 unknown_project    patch, refresh, delete or export of a name that no project has
    409 project_problems   create or refresh found problems; the body has ``report`` (create's is the check's report;
                           refresh's has the ``problems`` that stopped it, as in "the queue file cannot be read")
    409 in_use             delete of a project that has annotations or verdicts
    409 exists             a project with that name (ignoring case) exists. Create reports a name that is taken as
                           a problem of the request (``project_problems``), so this row is for a use case that
                           raises ``ProjectExists`` itself
    422 invalid_request    a body of the wrong shape (strict: ``"yes"`` is not true), a NUL in a text, a queue order
                           that names a group twice or has a blank one (and a project name that breaks its rule,
                           which the check reports as a problem, so that too is for a use case that raises it)
    422 invalid_path       refresh of a project whose images folder cannot be read: it is gone, or a link has made it
                           lead outside the data root. (A path in a *request for a new project* is told in the
                           report instead, with the other problems of the request.)
    404 not_found          a download of a file that is none of the project's exports (a name that is not an export's, a
                           way up, or a name that looks right and is not in the folder)
    500 export_failed      the exports folder cannot be written or read (permissions on the host, a full disk); the
                           message has the system's own words and never a path
    500 backup_failed      the backups folder cannot be written or read, or ``pg_dump`` failed (it cannot reach the
                           database, it is not installed...); the message ends with the reason, in the words of the system
                           or of the tool, and never has a path or a password

A project name in the address is checked before it is looked up (``shared.py``): one with the character NUL, which
PostgreSQL cannot keep, is "no such project".

**Plain ``def`` routes.** FastAPI runs a route that is a plain ``def`` in a thread of its pool, so a refresh that
waits for the lock of a project that the expert is changing holds up no other request.
"""

from fastapi import APIRouter
from fastapi.responses import FileResponse

from annotator.application.projects import ProjectRequest
from annotator.interfaces.web.shared import AppServices, ProjectName, StrictBody

router = APIRouter(prefix="/admin")


# --------------------------------------------------------------------------- the bodies


class ProjectBody(StrictBody):
    """A request for a new project, to check or to make: the same body for both.

    ``name`` and ``images_dir`` are needed. ``boxes_file`` and ``queue_file`` are left out (or ``null``) for a project
    without boxes or without a queue file; all three paths are relative to the data root. ``queue_order`` names the
    groups of the queue file that count, first to work on first; left out, it is the order the file lists them in.
    """

    name: str
    images_dir: str
    boxes_file: str | None = None
    queue_file: str | None = None
    queue_order: list[str] | None = None

    def to_request(self) -> ProjectRequest:
        """The same request as the use cases read it."""
        return ProjectRequest(self.name, self.images_dir, self.boxes_file, self.queue_file, self.queue_order)


class ProjectPatch(StrictBody):
    """What to change in a project; what is left out (or ``null``) is not changed."""

    queue_order: list[str] | None = None
    archived: bool | None = None


class ExportBody(StrictBody):
    """What to export. ``include_unfinished`` is the checkbox of the screen: false (the default) exports the images
    that are done, true every image. Strict, so that ``"yes"`` and ``1`` are refused and not read as true."""

    include_unfinished: bool = False


# --------------------------------------------------------------------------- the routes


@router.get("/data")
def read_data(services: AppServices) -> dict:
    """The folders of pictures and the JSON files of the data root: what the new-project form offers."""
    return services.projects.data_sources()


@router.post("/projects/check")
def check_project(body: ProjectBody, services: AppServices) -> dict:
    """Look at a request for a new project and report; nothing is written, and problems are still a 200."""
    return services.projects.check(body.to_request())


@router.post("/projects", status_code=201)
def create_project(body: ProjectBody, services: AppServices) -> dict:
    """Make the project. 409 ``project_problems``, with the report, if the request has any problem."""
    return services.projects.create(body.to_request())


@router.get("/projects")
def read_projects(services: AppServices) -> list[dict]:
    """Every project, archived ones too, with its counts and whether it can be deleted."""
    return services.projects.summaries()


@router.patch("/projects/{project}")
def change_project(project: ProjectName, body: ProjectPatch, services: AppServices) -> dict:
    """Change the queue order, and/or archive or unarchive the project. 422 for an order that is not one."""
    return services.projects.update(project, queue_order=body.queue_order, archived=body.archived)


@router.post("/projects/{project}/refresh")
def refresh_project(project: ProjectName, services: AppServices) -> dict:
    """Look at the images folder and the queue file again; answers ``{added, missing, requeued, problems}``."""
    return services.projects.refresh(project)


@router.delete("/projects/{project}")
def delete_project(project: ProjectName, services: AppServices) -> dict:
    """Delete a project that has no work in it (409 ``in_use`` otherwise); returns the project as it was."""
    return services.projects.delete(project)


@router.post("/projects/{project}/exports")
def export_project(project: ProjectName, body: ExportBody, services: AppServices) -> dict:
    """Write the project's COCO file; answers ``{file, images, annotations, bytes}`` (500 ``export_failed``: the disk said no)."""
    return services.exports.export(project, include_unfinished=body.include_unfinished)


@router.get("/projects/{project}/exports")
def read_exports(project: ProjectName, services: AppServices) -> list[dict]:
    """The project's exports, newest first: ``[{file, created_at, bytes}]``. Empty for a project that has made none."""
    return services.exports.list(project)


@router.get("/projects/{project}/exports/{file}")
def download_export(project: ProjectName, file: str, services: AppServices) -> FileResponse:
    """One of the project's exports, as a download. 404 ``not_found`` for a name that is not one of them.

    The name is checked and found among the folder's files by the use case (``services.exports.path``) before a path is
    made of it. ``filename`` makes the answer an attachment named like the file, so the browser saves it and does not
    show it; like every answer under ``/api/``, it says ``Cache-Control: no-store``.
    """
    return FileResponse(services.exports.path(project, file), media_type="application/json", filename=file)


@router.post("/backups")
def back_up_now(services: AppServices) -> dict:
    """Back the database up now, as a manual backup; answers ``{file, kind, created_at, bytes}``.

    The request has no body model on purpose: nothing in it is read (see "backups" in the module docstring). 500
    ``backup_failed`` when the disk or ``pg_dump`` says no, with their words and no path. It takes the seconds that
    ``pg_dump`` takes, in a thread of FastAPI's pool, so the other requests are not held up.
    """
    return services.backups.backup("manual")


@router.get("/backups")
def read_backups(services: AppServices) -> list[dict]:
    """The backups, newest first: ``[{file, kind, created_at, bytes}]``. Empty before the first one is made."""
    return services.backups.list()
