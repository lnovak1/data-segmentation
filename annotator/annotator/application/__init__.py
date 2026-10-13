"""Application: the use cases, and the ports through which they reach the outside world.

The domain says what the rules are; the application says what the program *does* with them. Each
thing a person can ask for ("create this label", "save this drawing", "mark this image done") is a
*use case*: a short piece of code that opens a unit of work, takes the project's lock, loads the
aggregates it needs, calls their methods and saves them::

    with uow() as work:
        project = work.lock_project(name)
        catalog = work.labels.get(project.project_id)
        label = catalog.create(name_typed, annotator, clock.now())   # the rules run in the domain
        work.labels.save(catalog)
        work.commit()

The use cases come in two kinds. The admin's is project set-up, which checks, creates, changes, refreshes
and deletes projects (``projects.py``), the export of a project's annotations as a COCO file
(``export.py``) and the backups of the database (``backups.py``). The expert's is everything the iPad does, on
labels, images and annotations (``labels.py``, ``work.py`` and ``annotating.py``; the rules those three share are in
``expert.py``).

Ports: asking without knowing who answers
-----------------------------------------

A use case needs a database, but it must not depend on one. If ``create_label`` imported SQLAlchemy,
it could only be tested with PostgreSQL running, and the rules of the program would be tied to one
way of storing them. So the application says what it needs, in its own words, as *ports*: small
interfaces written here, in ``ports.py``::

    class LabelCatalogRepository(Protocol):
        def get(self, project_id: int) -> LabelCatalog: ...
        def save(self, catalog: LabelCatalog) -> None: ...

Somebody else supplies an object that has those methods, an *adapter*. In the running program it is
``SqlLabelCatalogRepository`` (``infrastructure/repositories.py``), which speaks SQL; in the tests of
the use cases it is a fake that keeps the catalogue in a dictionary. The use case cannot tell them
apart, and has no need to.

This is called *dependency inversion*. Left to itself, high-level code (the use cases) calls
low-level code (the database) and so depends on it: change the database and the use cases change
too. Here both depend on the port instead, and the port belongs to the high-level side:
infrastructure imports ``application.ports`` to learn what it must implement, and the application
never imports infrastructure. The arrow of the dependency points the other way from the arrow of
the call, hence "inversion". ``tests/test_architecture.py`` checks that it stays so, and the one place
that decides which adapter goes into which use case is the composition root, ``bootstrap.py``.

A port is a ``typing.Protocol``: a class that lists methods and that nobody inherits from. An object
counts as a ``LabelCatalogRepository`` if it has those methods with those parameters, whatever its
class. (This is *structural typing*: duck typing with the contract written down.)

Errors and views
----------------

A use case answers with plain values, and fails with an error. The *views* (``views.py``) are the
plain dictionaries, made only of what JSON can carry, that a use case hands to the screens; their
shapes are part of the API. The *errors* (``errors.py``) are the ways a use case can fail that are not
a broken rule of the domain, such as a request that has problems. The domain's errors and these stay
two families, so that the web interface keeps one table of answers for each.

What is here so far::

    ports.py     the repositories, the unit of work, the read queries, the data folder, the clock, the
                 display images, the mask codec, the export's reader, builder and store and the backups' runner,
                 as Protocols, and the small frozen dataclasses that travel through them (NewImage, NewBox,
                 RegisteredImage, ImageFile, FolderScan, and the export's ExportBox, ExportImage, ExportAnnotation,
                 ExportSnapshot)
    errors.py    ApplicationError and its subclasses (ProjectProblems, ProjectBroken, ImageFileMissing,
                 UnreadableImage, UnsupportedImage, CropTooLarge, LabelTaken, LabelTooSimilar, ExportFailed,
                 UnknownExport, BackupFailed, UnknownBackup, ServerRunning)
    views.py     format_time, the JSON time format, the views of project set-up, and the views of the
                 expert's work (a label, an annotation, a box, an image)
    projects.py  ProjectSetup, the use cases that check, create, update, refresh and delete projects
    export.py    Exports, the use cases that write a project's COCO file, list the files and find one
    backups.py   Backups, the use cases that back the database up, list the backups, keep the newest ten of the
                 automatic ones, and restore one
    expert.py    find_project, and the rules every use case of the expert's work follows: finding the
                 project, the lock, one unit of work, errors
    labels.py    LabelService, the labels of a project: list, create, rename, delete
    work.py      ImageWork, the images: the project list, the queue, the review list, an image's screen
                 and picture, and its status (open, skip, finish, heartbeat)
    annotating.py
                 Annotating, the drawings: create, update, delete, links, mask, and the verdicts on boxes
    services.py  Services, the use cases above and the health question in one object, which is
                 what the interfaces are given (the web app is made from it)
"""
