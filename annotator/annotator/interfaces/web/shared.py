"""What the expert's routes and the admin's have in common.

The API has two routers: the expert's (``expert_api.py``, which the iPad calls) and the admin's (``admin_api.py``,
which the admin screen calls). Each is a thin translation (see ``expert_api.py``): it reads the request, calls one
method of the use cases and returns what that method gave. They need the same few pieces to do it, and a piece that
two files need is written once, here, and imported by both. A copy in each would drift: the day one of them was
fixed, the other would still have the bug.

Three of the pieces are FastAPI *dependencies*, small functions that FastAPI calls before a route, with what the
request holds, and whose answers it hands to the route as arguments::

    AppServices   the use cases of the app (what ``create_app`` was given, kept in ``app.state.services``)
    Annotator     who is asking: the name that ``RequireLogin`` (``app.py``) found in the session's cookie and put
                  in ``request.state.annotator`` (for an expert it is the annotator the work is recorded for, and
                  for the admin the word ``admin``)
    ProjectName   the name of a project, as written in the address

The fourth is not a function but the base of the request bodies::

    StrictBody    a body model whose fields are checked strictly, and whose text holds no NUL

For example, a route asks for them by naming them in its signature::

    @router.delete("/projects/{project}")
    def delete_project(project: ProjectName, services: AppServices) -> dict:
        return services.projects.delete(project)

**A project name in the address is checked before it is looked up.** PostgreSQL keeps no text with the character
NUL, and a query that names one is refused with an error, which would be answered as a failure of the server
(500): see ``text.py``. No project can have such a name, so a name with a NUL is simply "no such project" (404),
the answer of every name that does not exist, and the database is not asked. Apart from that a name is looked up in
the database. It is also the name of the project's folder of exports (``exports/<project>/``), and that is the one place
where a name becomes part of a path: the export store checks it against the rule for a project's name
(``check_project_name``: letters, digits, ``_`` and ``-``, no dot, no slash) before it makes the path, whatever this module
did, so a name like ``..`` can never lead out of the exports folder (``infrastructure/coco.py``).

**The bodies are strict.** *Strict* is what refuses a float (``5.0``) or a text (``"5"``) where a whole number is
wanted, a number where text is wanted and ``1`` or ``"true"`` where a boolean is wanted. The default, *lax*, would
accept all of those and quietly turn them into what the field is: an admin who sent ``{"archived": "yes"}`` would
get a project archived, or not, by a rule nobody wrote down. Extra keys are ignored on purpose: a client may send a
field that a route has no use for, and that is no reason to refuse the request.
"""

from typing import Annotated

from fastapi import Depends, Request
from pydantic import ConfigDict

from annotator.application.services import Services
from annotator.domain.errors import UnknownProject
from annotator.interfaces.web.text import RequestBody, has_nul

# --------------------------------------------------------------------------- what a request holds


def app_services(request: Request) -> Services:
    """The use cases of the app: what ``create_app`` was given, kept in ``app.state.services``."""
    return request.app.state.services


def current_annotator(request: Request) -> str:
    """The annotator of the session: what ``RequireLogin`` found in the cookie."""
    return request.state.annotator


def project_name(project: str) -> str:
    """The project's name in the address; a name that no project can have is "no such project"."""
    if has_nul(project):
        raise UnknownProject(project)
    return project


AppServices = Annotated[Services, Depends(app_services)]
Annotator = Annotated[str, Depends(current_annotator)]
ProjectName = Annotated[str, Depends(project_name)]


# --------------------------------------------------------------------------- what a body is made of


class StrictBody(RequestBody):
    """What the bodies of the requests have in common: every field strict, extra keys ignored.

    (The reasons are in the module docstring.) And no text in a body may hold the character NUL, which PostgreSQL
    cannot keep: that rule is inherited from ``RequestBody`` (``text.py``), which every body of the API is built on.
    """

    model_config = ConfigDict(strict=True)
