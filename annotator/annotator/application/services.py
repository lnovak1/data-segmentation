"""Services: the use cases of the program, handed over together as one object.

A web route, or a command of the command line, needs a use case: "create this label", "save this drawing",
"check this new project". There are several of them, kept in several classes (``LabelService``, ``ImageWork``,
``Annotating``, ``ProjectSetup``), each built over the adapters that talk to the database and the disk. Passing
each one around by name would make every signature longer every time the program learns to do something new.
So they travel as a single ``Services``, a small bag with one labelled pocket for each::

    services.labels.create("CariesXrays", "Cárie", "pai")
    services.work.queue("CariesXrays")
    services.annotating.mask_png("CariesXrays", 41)
    services.projects.check(request)                       # the admin's project set-up

``Services`` has no behaviour of its own. It is made once, when the program starts, by the composition root
(``bootstrap.py``, the one place that knows which adapter goes into which use case), and the web app is given
it (``create_app(services, ...)``). A test makes its own over the fakes of ``tests/fakes.py``, and the same
routes run against it. That is what lets the interface layer ask for use cases without ever importing the
infrastructure.

**The health check.** ``is_healthy`` is a question the program asks of itself: "can I reach my database?". The
web app answers ``GET /api/health`` with it, and Docker uses that answer to decide whether the container is
fine. It is a function, and not the database itself, because the interface layer must not know there is a
database: the composition root hands in ``lambda: database_answers(engine)``, a test hands in anything that says
yes or no. It must be quick and must not raise: a database that does not answer is ``False``.

**The export and the backups.** ``exports`` is the use case behind the admin screen's Export button and the ``export``
command (``export.py``); ``backups`` is the one behind the Backup button, the ``backup`` and ``restore`` commands, and
the automatic backup and the lock that ``serve`` takes (``backups.py``). The composition root wires both; a ``Services``
made without them (the tests of the web layer over fakes) has ``None``, and no route of theirs reads them.
"""

from collections.abc import Callable
from dataclasses import dataclass

from annotator.application.annotating import Annotating
from annotator.application.backups import Backups
from annotator.application.export import Exports
from annotator.application.labels import LabelService
from annotator.application.projects import ProjectSetup
from annotator.application.work import ImageWork


@dataclass
class Services:
    """The use cases, and the health question, in one object.

    ``projects`` is the admin's (check, create, update, refresh, delete a project); ``labels``, ``work`` and
    ``annotating`` are the expert's (the labels, the images and their status, the drawings). ``is_healthy`` says
    whether the database answers right now. ``exports`` is the export (``Exports``: write a project's COCO file,
    list the files, find one) and ``backups`` the backups (``Backups``: back up, list, restore, and the server's lock).
    Every field after ``is_healthy`` has a default, so a program that does not export or back up builds a
    ``Services`` without them.
    """

    projects: ProjectSetup
    labels: LabelService
    work: ImageWork
    annotating: Annotating
    is_healthy: Callable[[], bool]
    exports: Exports | None = None
    backups: Backups | None = None
