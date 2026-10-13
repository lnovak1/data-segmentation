"""iPad annotator: draw labelled masks on images with an Apple Pencil.

This package is the Python half of a small, self-contained web app. A server keeps the images, the labels and the
masks, in a PostgreSQL database; the iPad opens a web page served by that server, and the expert draws on it. Both
run on the Mac, in Docker (``compose.yaml`` at the repository root): ``docker compose up -d`` starts them. Nothing
is stored on the iPad and nothing is sent to a third-party service.

Three rules shape everything in here:

* **The annotator is its own sub-project.** It has its own ``pyproject.toml``, virtual environment and tests, and
  it never imports anything from ``training/`` (nor the other way round). The two meet only through files on
  disk: the COCO file that the export writes.
* **Everything is organised in projects.** A project has its own images, its own label list and its own
  annotations; nothing is shared between projects. The admin makes them on the admin screen, from the datasets in
  the data folder.
* **The code is built in layers**, each of which may use only the layers inside it (Domain-Driven Design)::

      domain/          the rules of annotation, in plain Python: what a project, a label, an annotation and a
                       mask are, and what may be done to them. It imports no framework. Start reading here.
      application/     the use cases ("create this label", "save this drawing"), and the ports: the interfaces
                       through which a use case asks the outside world for what it needs
      infrastructure/  the adapters that answer the ports: PostgreSQL (SQLAlchemy, Alembic), the data folder,
                       the pictures and the PNG masks
      interfaces/      the ways in: the web app (the iPad's API, the logins, the page's files), the command line
                       and the banner it prints

  Beside them, ``settings.py`` reads the settings from the environment, ``bootstrap.py`` (the composition root) is
  the one place that plugs the real adapters into the use cases, and ``__main__.py`` starts the program
  (``python -m annotator serve``, which the container runs). Those last two are the only modules that know every
  layer; ``tests/test_architecture.py`` checks that the others keep to the rule. ``devdata.py`` makes the tiny
  made-up dataset that the tests and the practice projects use.

The full design lives in the local design notes (``docs/superpowers/specs/2026-10-12-annotator-v2-docker-postgres-design.md``,
kept out of the repository). Run ``python -m annotator --help`` to see the available commands.
"""
