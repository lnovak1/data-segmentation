"""iPad annotator: draw labelled masks on images with an Apple Pencil.

This package is the Python half of a small, self-contained web app. A server running on the
Mac (or the PC) keeps the images, the labels and the masks; the iPad opens a web page served by
that server and the expert draws on it. Nothing is stored on the iPad and nothing is sent to a
third-party service.

Two rules shape everything in here:

* **The annotator is its own sub-project.** It has its own ``pyproject.toml``, virtual
  environment and tests, and it never imports anything from ``training/`` (nor the other way
  round). The two meet only through files on disk.
* **Everything is organised in projects.** A project has its own images, its own label list,
  its own annotations and its own exports; nothing is shared between projects. The place to
  start reading is ``annotator.project``.

The full design lives in the local design notes (``docs/superpowers/specs/2026-10-11-ipad-annotator-design.md``, kept out of the repository).
Run ``python -m annotator --help`` to see the available commands.
"""
