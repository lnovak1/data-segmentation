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

The use cases arrive in the next steps of the rebuild; what is here so far is what they stand on.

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
that decides which adapter goes into which use case is the composition root (``bootstrap.py``, in a
later step).

A port is a ``typing.Protocol``: a class that lists methods and that nobody inherits from. An object
counts as a ``LabelCatalogRepository`` if it has those methods with those parameters, whatever its
class. (This is *structural typing*: duck typing with the contract written down.)

What is here so far::

    ports.py   the repositories, the unit of work and the read queries, as Protocols, and the
               small frozen dataclasses that travel through them (NewImage, NewBox, RegisteredImage)
"""
