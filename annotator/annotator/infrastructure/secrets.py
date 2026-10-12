"""Secrets the program keeps in its database, by name.

The server signs the cookie that keeps a person logged in, so that a cookie cannot be forged. The
signature needs a secret key, and this is where that key lives: the migration creates it, once, as
32 random bytes, in the table ``app_secrets`` under the name ``session``.

It is kept in the database, and not in ``.env`` or a file, for three reasons. Nobody has to invent
or copy it. It survives restarts and rebuilds of the server's container, so a person who is logged
in stays logged in. And it is saved by the backups together with the data, so the sessions come
back after a restore as well.

(The name of this module is the same as the standard library's ``secrets``. That is harmless, since
Python 3 imports by full name: ``import secrets`` anywhere else still means the standard one, and
this one is ``annotator.infrastructure.secrets``.)
"""

from sqlalchemy import Engine, select

from annotator.infrastructure.migrate import SESSION_SECRET
from annotator.infrastructure.orm import AppSecretRow


def read_secret(engine: Engine, name: str = SESSION_SECRET) -> bytes:
    """The secret stored under ``name``. Raises ``LookupError`` if there is none (the database was not migrated)."""
    with engine.connect() as connection:
        value = connection.execute(select(AppSecretRow.value).where(AppSecretRow.name == name)).scalar_one_or_none()
    if value is None:
        raise LookupError(f"there is no secret named {name!r} in app_secrets: has the database been migrated?")
    return bytes(value)
