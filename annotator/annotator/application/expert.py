"""The expert's work: the rules that the three services of the iPad's use cases have in common.

The expert is the dentist who draws the masks on the iPad. What the iPad asks for is done by three services,
one for each thing the expert works on::

    labels.py       LabelService   the project's labels: list, create, rename, delete
    work.py         ImageWork      the images: the list of projects, the queue, the review list, an image's
                                   screen and picture, and its status (open, skip, finish, heartbeat)
    annotating.py   Annotating     the drawings: create, update, delete, links, mask; and the verdicts on boxes

(The admin's use cases, which make and change projects, are ``ProjectSetup`` in ``projects.py``.) All three
services begin and end in the same way, and the rules they share are written here, once, so that no use case
can forget one.

1. Finding the project
----------------------

Every request names a project, and every use case starts by finding it, with ``find_project``. It is the
project's **name** that arrives (it is in the address: ``/api/projects/CariesXrays/...``), and the name is only
ever looked up, never built into a path. Three things can be wrong, and the first two answer the same way
(``UnknownProject``) because the expert has no use for the difference::

    no project has that name                 UnknownProject
    the project is archived                  UnknownProject   (archived projects are hidden from the expert;
                                                               the admin can bring one back)
    its images folder cannot be read now     ProjectBroken    (the project is not lost: the folder is, say, on
                                                               a disk that is not mounted; the admin can still
                                                               see it, and the others go on working)

The folder is looked at on every request, not once when the program starts, so a project whose disk comes back
works again without restarting anything. The look is cheap: it opens the folder and reads nothing.

2. The lock
-----------

A use case that **writes** takes the project's lock before it reads anything it will change (spec 4.6), by
finding the project with ``lock=True``: that is ``UnitOfWork.lock_project``, a ``SELECT ... FOR UPDATE`` of the
project's row. Writes to one project then run one after the other, each seeing what the one before left, and
writes to different projects do not wait for each other. A use case that only **reads** takes no lock and
commits nothing: what a screen shows may be a moment old.

3. One unit of work, committed once
-----------------------------------

A write is one unit of work: find and lock the project, load what it changes, call the methods of the
aggregates (the rules are theirs), save, and ``commit()`` last. If a rule refuses the change, the error leaves
the ``with`` block, which undoes everything, so nothing is half done. The pictures are the exception to "one
unit of work": decoding an upload and making a display picture are slow, so they are done *outside* any unit
of work, before the lock is taken or after it is let go (``annotating.py`` explains the order).

4. Errors
---------

The errors of the domain (``domain/errors.py``) and of the application (``errors.py``) are not caught here. They
reach the caller as they were raised, and the web layer has one table that says which error is which answer.
"""

from annotator.application.errors import ProjectBroken
from annotator.application.ports import DataFolder, UnitOfWork
from annotator.domain.errors import UnknownProject
from annotator.domain.projects import Project


def find_project(work: UnitOfWork, data: DataFolder, name: str, *, lock: bool = False) -> Project:
    """The project the expert asked about, if the expert may work in it now.

    ``work`` is the open unit of work and ``data`` the data folder (it says whether the images folder can be
    read). With ``lock=True`` the project is locked until the unit of work ends, and is read as it is once the
    lock is held: use it in every use case that writes, and before reading anything that will change. Raises
    ``UnknownProject`` for a name that no project has and for an archived project, and ``ProjectBroken`` for a
    project whose images folder cannot be read. See "Finding the project" above.
    """
    project = work.lock_project(name) if lock else work.projects.get(name)
    if project.archived:
        raise UnknownProject(name)
    problem = data.folder_problem(project.images_dir)
    if problem is not None:
        raise ProjectBroken(name, problem)
    return project
