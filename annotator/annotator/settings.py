"""Settings: what the program needs to know about its surroundings, read once and checked.

The annotator runs in a container, and a container is configured through *environment
variables*: named values that Docker Compose copies from the ``.env`` file into the program's
surroundings. This module reads them in one place, checks them, and hands the rest of the
program a single ``Settings`` object. Nothing else calls ``os.environ``, so the list of what
can be configured is this file, and a test can run the program with any settings it likes.

Two kinds of setting
--------------------

The user sets four, in ``.env`` (``.env.example`` shows them)::

    POSTGRES_PASSWORD         the password of the database user                      (required)
    ANNOTATOR_PASSCODE        the expert's passcode: any text that is not blank      (required)
    ANNOTATOR_ADMIN_PASSCODE  the admin's passcode: at least 8 characters, and not
                              the same as the expert's                               (required)
    ANNOTATOR_PUBLIC_URL      the address the iPad uses, e.g. http://192.168.0.10:8765
                              or a Tailscale address; the banner prints it as a QR code

None of the three required ones may still be the placeholder of ``.env.example``: a value that
starts with ``change-me``, in any case, is refused (ruling R36). Why: ``.env.example`` is committed,
so its values are public, and the server answers on port 8765 to the whole Wi-Fi (and to the
tailnet), where the admin's passcode downloads the exports of masks derived from patients. A
``.env`` that was copied and never filled in must stop the server, not open it to anybody who has
read the repository. Only the start of a value counts: ``my-change-me`` is a real passcode.

The image sets the rest, so nobody has to touch them. Each has a default, which is the value the
image sets, so a program started outside Docker needs only the four above::

    ANNOTATOR_DATA_ROOT      /app/data     the datasets (images, boxes, queue files); read only
    ANNOTATOR_EXPORTS_DIR    /app/exports  where COCO exports are written
    ANNOTATOR_BACKUPS_DIR    /app/backups  where database backups are written
    ANNOTATOR_CACHE_DIR      /app/cache    the display images the server makes and reuses
    ANNOTATOR_DB_HOST        db            the database server (the Compose service's name)
    ANNOTATOR_DB_PORT        5432
    ANNOTATOR_DB_NAME        annotator
    ANNOTATOR_DB_USER        annotator
    ANNOTATOR_HOST           0.0.0.0       the address the server listens on (all of them)
    ANNOTATOR_PORT           8765

A variable that is set to nothing counts as not set. That matters because Compose passes
``ANNOTATOR_PUBLIC_URL=`` (empty) on to the program when the user leaves that line out of ``.env``.

All the problems at once
------------------------

``load_settings`` does not stop at the first mistake. It checks everything and raises one
``SettingsError``, whose message has one line per problem, each naming its variable, so that a
person who forgot three settings fixes them in one go::

    ANNOTATOR_PASSCODE is missing or blank: ...
    ANNOTATOR_ADMIN_PASSCODE is missing or blank: ...
    POSTGRES_PASSWORD is missing: ...

``load_settings`` takes the environment as an argument (``os.environ`` in the real program, a
plain dict in a test) instead of reading it itself.

The secrets stay out of sight. The passcodes and the database password are left out of the
``repr`` of ``Settings``, so printing it, or a traceback that shows it, cannot leak them; the
messages of ``SettingsError`` never repeat a passcode either.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ADMIN_PASSCODE_MIN_LENGTH = 8

# How every value of .env.example begins: a required setting that still begins so is refused
# (see the module docstring). It is compared with the value in lower case.
PLACEHOLDER = "change-me"

# 1 to 5 digits: long enough for 65535, and short enough that int() cannot be handed a number
# with thousands of digits. fullmatch (and not "^...$"): "$" would also let a final line break pass.
_PORT = re.compile(r"[0-9]{1,5}")


class SettingsError(Exception):
    """A setting is missing or wrong. The message has one line per problem, each naming its variable."""


@dataclass(frozen=True)
class Settings:
    """What the program needs from its surroundings. Make one with ``load_settings``; it never changes.

    ``passcode`` is the expert's and ``admin_passcode`` the admin's, both without surrounding
    blanks. ``public_url`` is the address the iPad uses, or ``None`` when the user did not say.
    The ``db_*`` fields say where the database is and how to log in to it. The four folders are
    inside the container: ``data_root`` holds the datasets and is never written to; the app
    writes ``exports_dir``, ``backups_dir`` and ``cache_dir``. ``host`` and ``port`` are where
    the server listens.
    """

    passcode: str = field(repr=False)
    admin_passcode: str = field(repr=False)
    public_url: str | None
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str = field(repr=False)
    data_root: Path
    exports_dir: Path
    backups_dir: Path
    cache_dir: Path
    host: str
    port: int


class _Reader:
    """Reads the variables one at a time and keeps a list of what is wrong with them.

    Every method returns a usable value even for a bad variable (the default, or an empty text),
    so that ``load_settings`` can go on to the next variable and report all the problems together.
    """

    def __init__(self, environ: Mapping[str, str]) -> None:
        self._environ = environ
        self.problems: list[str] = []

    def _value(self, name: str) -> str:
        """The variable without the blanks around it; empty when it is not set."""
        return self._environ.get(name, "").strip()

    def text(self, name: str, default: str) -> str:
        return self._value(name) or default

    def folder(self, name: str, default: str) -> Path:
        return Path(self.text(name, default))

    def port(self, name: str, default: int) -> int:
        value = self._value(name)
        if not value:
            return default
        if _PORT.fullmatch(value) and 1 <= int(value) <= 65535:
            return int(value)
        self.problems.append(f"{name} must be a number between 1 and 65535 (got {value!r})")
        return default

    def placeholder(self, name: str, value: str) -> None:
        """Note a problem if ``value`` is still the placeholder of ``.env.example``: it starts with ``change-me``.

        Neither the case of the letters nor blanks around the value change that. The line names the
        variable and the rule and says what to do, and never repeats the value: it may be a real
        passcode but for a slip.
        """
        if value.strip().lower().startswith(PLACEHOLDER):
            self.problems.append(f'{name} starts with "{PLACEHOLDER}", the placeholder of .env.example: '
                                 "set a real value in .env")

    def passcode(self) -> str:
        value = self._value("ANNOTATOR_PASSCODE")
        if not value:
            self.problems.append("ANNOTATOR_PASSCODE is missing or blank: set the expert's passcode (any text)")
        self.placeholder("ANNOTATOR_PASSCODE", value)
        return value

    def admin_passcode(self, experts: str) -> str:
        """The admin's passcode. It is compared with the expert's after both are trimmed.

        Trimming first means that padding with spaces can neither lengthen a short passcode
        nor make two equal passcodes look different.
        """
        name = "ANNOTATOR_ADMIN_PASSCODE"
        value = self._value(name)
        if not value:
            self.problems.append(f"{name} is missing or blank: set the admin's passcode "
                                 f"(at least {ADMIN_PASSCODE_MIN_LENGTH} characters, different from the expert's)")
            return value
        if len(value) < ADMIN_PASSCODE_MIN_LENGTH:
            self.problems.append(f"{name} has {len(value)} characters; it needs at least {ADMIN_PASSCODE_MIN_LENGTH}")
        if value == experts:
            self.problems.append(f"{name} must differ from ANNOTATOR_PASSCODE")
        self.placeholder(name, value)
        return value

    def database_password(self) -> str:
        """The password of the database user, exactly as written: unlike a passcode it is not trimmed.

        (Only to see whether it is still the placeholder is it looked at without its blanks.)
        """
        value = self._environ.get("POSTGRES_PASSWORD", "")
        if not value:
            self.problems.append("POSTGRES_PASSWORD is missing: set the password of the database user")
        self.placeholder("POSTGRES_PASSWORD", value)
        return value

    def public_url(self) -> str | None:
        name = "ANNOTATOR_PUBLIC_URL"
        value = self._value(name)
        if not value:
            return None
        if not _is_web_address(value):
            self.problems.append(f"{name} must be an http:// or https:// address, "
                                 f"such as http://192.168.0.10:8765 (got {value!r})")
            return None
        return value


def _is_web_address(text: str) -> bool:
    """Whether ``text`` is an http or https address that names a host (the port, if any, a valid one)."""
    try:
        parts = urlsplit(text)
        _ = parts.port      # looking at the port is what makes urlsplit complain about "host:abc"
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def load_settings(environ: Mapping[str, str]) -> Settings:
    """Read and check the settings in ``environ`` (``os.environ``, or a dict in a test).

    Raises ``SettingsError``, naming every variable that is missing or wrong, if there is any.
    """
    reader = _Reader(environ)

    passcode = reader.passcode()
    # Each argument below is read as it is reached, so the lines of a SettingsError come in this order.
    settings = Settings(
        passcode=passcode,
        admin_passcode=reader.admin_passcode(passcode),
        public_url=reader.public_url(),
        db_host=reader.text("ANNOTATOR_DB_HOST", "db"),
        db_port=reader.port("ANNOTATOR_DB_PORT", 5432),
        db_name=reader.text("ANNOTATOR_DB_NAME", "annotator"),
        db_user=reader.text("ANNOTATOR_DB_USER", "annotator"),
        db_password=reader.database_password(),
        data_root=reader.folder("ANNOTATOR_DATA_ROOT", "/app/data"),
        exports_dir=reader.folder("ANNOTATOR_EXPORTS_DIR", "/app/exports"),
        backups_dir=reader.folder("ANNOTATOR_BACKUPS_DIR", "/app/backups"),
        cache_dir=reader.folder("ANNOTATOR_CACHE_DIR", "/app/cache"),
        host=reader.text("ANNOTATOR_HOST", "0.0.0.0"),
        port=reader.port("ANNOTATOR_PORT", 8765),
    )
    if reader.problems:
        raise SettingsError("\n".join(reader.problems))
    return settings
