"""The domain: the rules of annotation, written as plain Python.

The program is built in layers, and this is the innermost one. It holds what the annotator *is*,
whatever is used to store it or to show it: what a project is, what makes a label name
acceptable, where a drawing lands on an X-ray, which image comes next in the queue, when an image
may be called done. If every web page, every table and every file of the program were thrown
away, these rules would still be the same, and they are what is left to read when one wants to
know what the annotator promises.

The dependency rule
-------------------

Each layer may use the layers inside it, and none outside::

    domain          the standard library and numpy, nothing else
    application     the domain: the use cases, and the ports they ask the outside world through
    infrastructure  the application and the domain, plus PostgreSQL, files, pictures, backups
    interfaces      the application and the domain, plus the web framework and the command line

So the domain knows nobody. It never imports SQLAlchemy, FastAPI, Pillow or even the program's
own settings, and ``tests/test_architecture.py`` reads every file's imports to make sure it stays
that way. A rule written only in a document is broken within a month; a failing test is not.

Why the domain holds no framework
---------------------------------

* **The rules outlive the tools.** The first version of the annotator kept its data in SQLite, and
  its label rules were written in terms of it: the limit of 254 labels read SQLite's own counter
  of the numbers it had handed out. The same rules are plain Python here, so a change of database,
  of web framework or of file format leaves them alone. A framework inside the domain would drag
  them along with every change.
* **A rule that needs no database is tested without one.** The 254-label limit is checked by
  creating 254 labels in memory, in a few milliseconds, with no server to start and nothing to
  clean up afterwards (see ``tests/test_domain_labels.py``).
* **It can be read on its own.** Someone who wants to know what makes a label name a duplicate
  opens ``labels.py`` and finds the answer in Python, without having to read SQL or a web route
  to piece it together.

The one library the domain does use is numpy, because a mask is a grid of true and false pixels
and numpy is the standard way to hold a grid. It only calculates: it reads no file and opens no
connection.

How the objects here are meant to be used
-----------------------------------------

* **Aggregates.** Some objects must stay consistent as a group: a project's labels must never
  share a number, a project's queue order must never name a group twice, an image must not be
  finished while one of its boxes is unresolved. Such a group has one *root*, the only object that
  callers talk to, and the root's methods are the only way to change what is inside it.
  ``Project``, ``LabelCatalog`` and ``ImageTask`` are roots. A use case loads one, calls its
  methods and saves it; because the rules are in the methods, no caller can break one by
  forgetting to check. ``ImageTask`` (``images.py``) is the largest, and its docstring explains
  the idea at length.
* **Value objects.** ``BBox``, ``Mask``, ``QueuePosition``, ``QueueEntry``, ``ReferenceBox``,
  ``BoxDecision`` and ``AnnotationVersion`` stand for a value and are told apart by what they
  hold, not by an identity. They do not change once made (a ``Mask`` is the one exception, because
  it holds a numpy array; see ``masks.py``).
* **Errors.** A broken rule raises a ``DomainError`` named after the rule (``errors.py``), with a
  message written for a person. The layers above decide what to do with it.
* **Time.** The domain never reads the clock. A method that needs "now" is given it as an
  argument, a ``datetime`` that knows its time zone and is in UTC. That keeps the rules
  deterministic: a test passes a fixed moment and gets the same answer every time.

What is here so far::

    errors.py     the ways a rule can be broken, as classes (DomainError and its subclasses)
    geometry.py   BBox, the box of an annotation, and the size of the picture on the iPad
    masks.py      Mask, the pixels of one annotation, and Mask.place, which makes one from a drawing
    labels.py     LabelCatalog, a project's labels, with the rules for names, colours and numbers
    projects.py   Project, with the rules for its name, its data paths and its queue order
    queue.py      the queue rules: where each image stands, and which one to work on next
    boxes.py      ReferenceBox, BoxDecision and auto_link: the boxes to review, the verdicts on
                  them, and the rule that links a drawing to a box
    images.py     ImageTask, the work on one image: its status, its boxes and verdicts, and its
                  annotations with their versions (the aggregate that guards all of it)
"""
