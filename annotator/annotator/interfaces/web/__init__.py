"""The web interface: one app that serves the page of the iPad and the API behind it.

``create_app`` (``app.py``) makes a FastAPI app out of the use cases and a few settings. Everything that
is the same for every route lives in this package, so that the routes themselves can be short, and so that
this part can be read, and tested, without them::

    errors.py     the error table: which problem is which HTTP answer, and the handlers that send it
    sessions.py   the signed tokens that say who is asking and in what role (expert or admin)
    login.py      the pacing of the logins, which makes guessing a passcode slow
    text.py       the one rule about text in a request: no character NUL, which PostgreSQL cannot keep
    shared.py     what the routers of the expert and of the admin have in common: the use cases, the project's
                  name in the address, and the strict base of the request bodies
    app.py        the app: the middlewares, the two logins, the health check, the routers and the web files

The routes themselves are routers of their own, given to ``create_app`` in its ``routers`` argument by the
composition root (``annotator/bootstrap.py``)::

    expert_api.py the expert's routes: the API that the iPad calls, from the project list to the masks
    admin_api.py  the admin's routes: the API that the admin screen (``/admin/``) calls, to set projects up

The tests of the app give it small routers of their own, which is why the app does not depend on any of them.

Nothing in this package imports the infrastructure: the secret that signs the sessions, and the use cases,
are handed to ``create_app`` by whoever starts the program.
"""
