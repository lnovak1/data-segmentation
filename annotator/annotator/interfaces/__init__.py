"""Interfaces: the ways a person, or another program, reaches the use cases.

The domain holds the rules and the application holds the use cases, and neither of them knows that a
person exists. This layer is where a request from the outside is turned into a call to a use case, and
what the use case answers is turned back into something the outside understands: an HTTP answer in JSON
for the iPad and the admin's browser (``web/``), and, in a later step of the rebuild, lines of text for
the command line.

It is a thin layer on purpose. A route reads and checks the request, calls one method of the use cases
(``Services``, ``application/services.py``) and returns what it gave. The rules are not here, and neither
is the database: this layer imports the application, the domain and the web framework (FastAPI, Starlette,
Pydantic, uvicorn, qrcode), and never ``annotator.infrastructure``. So the same routes run against
PostgreSQL in the program and against the in-memory fakes in the tests, and a test of a route needs no
database. ``tests/test_architecture.py`` reads the imports to make sure it stays so.

What is here so far::

    web/    the web application: the error table, the sessions, the logins, the app itself, and the
            expert's routes (the API that the iPad calls)
"""
