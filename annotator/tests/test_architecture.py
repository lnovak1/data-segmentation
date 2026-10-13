"""The dependency rule, checked: which layer of the program may import what.

The annotator is built in four layers (spec, section 4.1)::

    domain          the rules of annotation: plain Python, no framework
    application     the use cases, and the ports they need (what they ask of the outside world)
    infrastructure  the adapters that answer the ports: PostgreSQL, files, PNG, COCO, backups
    interfaces      the web API, the admin screen, the command line

and one rule keeps them apart: **a layer imports only the layers inside it**. The domain imports
nobody; the application imports the domain; infrastructure and interfaces import the application
and the domain, but never each other. Only ``bootstrap.py`` (the composition root) and
``__main__.py`` see every layer, because their job is to plug the adapters into the use cases.

A rule that only lives in a document is broken within a month, so this test reads the code. For
every ``.py`` file in the four folders it finds each ``import`` and ``from ... import`` with
``ast`` (Python's own parser, so imports hidden inside a function or an ``if TYPE_CHECKING:``
block are found too), writes relative imports (``from . import x``) out in full as
``annotator....``, and checks the module's name against the table below. Layers that do not exist
yet have no files, so they pass; the day a file appears it is checked.

The standard library is always allowed (``sys.stdlib_module_names`` is Python's own list of it).
Everything else must be in the layer's row of ``ALLOWED_IMPORTS``. A name there allows itself and
everything below it: ``"sqlalchemy"`` allows ``sqlalchemy.orm``.

The tests after the first one test the checker itself, on small made-up trees. A check that
cannot fail proves nothing, so they show that it does fail on a forbidden import, and why it does
not on an allowed one.
"""

import ast
import sys
from pathlib import Path

import pytest

# annotator/ : the folder with the package (annotator/annotator/) and the tests (annotator/tests/)
SOURCE_ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "annotator"

# --------------------------------------------------------------------------- the rule
#
# For each layer, what its files may import besides the standard library. This is the whole
# dependency rule, in one place; the tests below only apply it.
#
# * numpy is allowed wherever pixels are handled: the domain (a mask is a grid of booleans), the
#   application, and infrastructure (the PNG codec turns pictures into such grids and
#   pycocotools takes them). The interfaces never touch pixels, so they do not get it.
# * "annotator.settings" is how infrastructure and interfaces read their configuration. The
#   domain and the application never do: they are handed what they need.
ALLOWED_IMPORTS: dict[str, tuple[str, ...]] = {
    "domain": (
        "annotator.domain", "numpy",
    ),
    "application": (
        "annotator.application", "annotator.domain", "numpy",
    ),
    "infrastructure": (
        "annotator.infrastructure", "annotator.application", "annotator.domain",
        "annotator.settings",
        "numpy", "sqlalchemy", "psycopg", "alembic", "PIL", "pycocotools",
    ),
    "interfaces": (
        "annotator.interfaces", "annotator.application", "annotator.domain",
        "annotator.settings",
        "fastapi", "starlette", "pydantic", "uvicorn", "qrcode",
    ),
}


# --------------------------------------------------------------------------- the checker


def python_files(layer_dir: Path) -> list[Path]:
    """Every ``.py`` file below ``layer_dir``, sorted; none if the folder does not exist yet."""
    return sorted(layer_dir.rglob("*.py")) if layer_dir.is_dir() else []


def imported_modules(file: Path, source_root: Path) -> list[str]:
    """The dotted names of everything ``file`` imports, relative imports written out in full.

    ``from annotator.domain import labels`` gives ``annotator.domain``, and inside
    ``annotator/domain/x.py``, ``from .errors import Y`` gives ``annotator.domain.errors``. A
    ``from annotator import settings`` gives ``annotator.settings``: it names a module of
    the package, and which one decides which layer (or file) is being reached.
    """
    # The package the file lives in, as a list: annotator/domain/labels.py is in [annotator, domain]
    package = list(file.relative_to(source_root).with_suffix("").parts)[:-1]
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    # ast.walk visits the whole tree, inside functions and classes too. Sorting by line puts the
    # answer in the order of the file, which is the order a person reads a failure in.
    imports = (node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)))
    nodes = sorted(imports, key=lambda node: (node.lineno, node.col_offset))
    found: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        else:
            found.extend(_from_import(node, package))
    return found


def _from_import(node: ast.ImportFrom, package: list[str]) -> list[str]:
    """The module(s) reached by one ``from ... import ...``; ``package`` is where the file lives."""
    named = node.module.split(".") if node.module else []
    if node.level == 0:
        base = named
    else:
        # One dot is the file's own package, two its parent, and so on.
        if node.level > len(package):
            return ["." * node.level + (node.module or "")]    # above the top: never allowed
        base = package[:len(package) - (node.level - 1)] + named
    if base == [PACKAGE]:
        return [f"{PACKAGE}.{alias.name}" for alias in node.names]
    return [".".join(base)]


def is_allowed(imported: str, layer: str) -> bool:
    """True if a file of ``layer`` may import the module ``imported``."""
    if imported.split(".")[0] in sys.stdlib_module_names:
        return True
    return any(imported == name or imported.startswith(name + ".")
               for name in ALLOWED_IMPORTS[layer])


def violations(source_root: Path) -> list[str]:
    """Every import of the four layers that breaks the rule, as ``"file: module"``."""
    found: dict[str, None] = {}      # a dict keeps the order and drops an import that is repeated
    for layer in ALLOWED_IMPORTS:
        for file in python_files(source_root / PACKAGE / layer):
            for imported in imported_modules(file, source_root):
                if not is_allowed(imported, layer):
                    found[f"{file.relative_to(source_root).as_posix()}: {imported}"] = None
    return list(found)


# --------------------------------------------------------------------------- the test


def test_every_layer_imports_only_what_the_dependency_rule_allows():
    # The domain exists from the first step of the rebuild; if no file is found there the test
    # is looking in the wrong place, and "no violations" would mean nothing.
    domain_dir = SOURCE_ROOT / PACKAGE / "domain"
    assert python_files(domain_dir), f"no Python files in {domain_dir}: is this the right place?"

    found = violations(SOURCE_ROOT)
    assert not found, ("these imports break the dependency rule (spec 4.1; the table is at the "
                       "top of this test):\n  " + "\n  ".join(found))


# --------------------------------------------------------------------------- the checker, checked


def make_tree(root: Path, files: dict[str, str]) -> Path:
    """Write ``files`` ({path below root: code}) and return ``root``, a stand-in for annotator/."""
    for name, code in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
    return root


# (the layer the file is in, a line of code, the module it is reported for or None if allowed)
CASES = [
    # --- domain: the standard library, numpy and itself
    ("domain", "import json", None),
    ("domain", "from dataclasses import dataclass", None),
    ("domain", "from __future__ import annotations", None),
    ("domain", "import numpy as np", None),
    ("domain", "from annotator.domain.errors import DomainError", None),
    ("domain", "import annotator.domain.labels as labels", None),
    ("domain", "from .errors import DomainError", None),
    ("domain", "from . import errors", None),
    ("domain", "import sqlalchemy", "sqlalchemy"),
    ("domain", "from sqlalchemy.orm import Session", "sqlalchemy.orm"),
    ("domain", "from PIL import Image", "PIL"),
    ("domain", "import pycocotools.mask", "pycocotools.mask"),
    ("domain", "import yaml", "yaml"),
    ("domain", "from fastapi import FastAPI", "fastapi"),
    ("domain", "from annotator.application import use_cases", "annotator.application"),
    ("domain", "from annotator.infrastructure.orm import Base", "annotator.infrastructure.orm"),
    ("domain", "from annotator import settings", "annotator.settings"),
    ("domain", "from .. import settings", "annotator.settings"),
    ("domain", "from ..infrastructure import orm", "annotator.infrastructure"),
    ("domain", "import annotator.labels", "annotator.labels"),         # v1's modules are not domain
    ("domain", "from annotator.masks import place_mask", "annotator.masks"),
    ("domain", "from ...elsewhere import x", "...elsewhere"),            # above the package itself
    # --- application: the domain and numpy
    ("application", "from annotator.domain import labels", None),
    ("application", "from annotator.domain.errors import DomainError", None),
    ("application", "from ..domain import labels", None),
    ("application", "import numpy", None),
    ("application", "import dataclasses", None),
    ("application", "from annotator.infrastructure import orm", "annotator.infrastructure"),
    ("application", "from annotator.interfaces import web", "annotator.interfaces"),
    ("application", "from annotator.settings import Settings", "annotator.settings"),
    ("application", "import sqlalchemy", "sqlalchemy"),
    ("application", "from PIL import Image", "PIL"),
    ("application", "import pycocotools.mask", "pycocotools.mask"),     # the export's use case is handed build_coco
    # --- infrastructure: the application, the domain, settings and the libraries that reach out
    ("infrastructure", "import sqlalchemy as sa", None),
    ("infrastructure", "from sqlalchemy.dialects import postgresql", None),
    ("infrastructure", "import psycopg", None),
    ("infrastructure", "from alembic import op", None),
    ("infrastructure", "from PIL import Image", None),
    ("infrastructure", "import pycocotools.mask", None),
    ("infrastructure", "import numpy as np", None),
    ("infrastructure", "from annotator.settings import Settings", None),
    ("infrastructure", "from annotator.domain.labels import Label", None),
    ("infrastructure", "from annotator.application.ports import UnitOfWork", None),
    ("infrastructure", "from annotator.infrastructure.orm import Base", None),
    ("infrastructure", "from .orm import Base", None),
    ("infrastructure", "from annotator.interfaces import web", "annotator.interfaces"),
    ("infrastructure", "import fastapi", "fastapi"),
    ("infrastructure", "from annotator import bootstrap", "annotator.bootstrap"),
    # --- interfaces: the application, the domain, settings and the web libraries
    ("interfaces", "from fastapi import FastAPI", None),
    ("interfaces", "import starlette.responses", None),
    ("interfaces", "from pydantic import BaseModel", None),
    ("interfaces", "import uvicorn", None),
    ("interfaces", "import qrcode", None),
    ("interfaces", "from annotator.application import use_cases", None),
    ("interfaces", "from annotator.domain import errors", None),
    ("interfaces", "from annotator.settings import Settings", None),
    ("interfaces", "from annotator.infrastructure import database", "annotator.infrastructure"),
    ("interfaces", "from ..infrastructure.database import make_engine",
     "annotator.infrastructure.database"),
    ("interfaces", "import sqlalchemy", "sqlalchemy"),
    ("interfaces", "from PIL import Image", "PIL"),
    ("interfaces", "import numpy", "numpy"),
    ("interfaces", "import pycocotools", "pycocotools"),
]


@pytest.mark.parametrize("layer, line, reported", CASES,
                         ids=[f"{layer}: {line}" for layer, line, _ in CASES])
def test_the_checker_applies_the_table(tmp_path, layer, line, reported):
    make_tree(tmp_path, {f"annotator/{layer}/module.py": line + "\n"})
    expected = [] if reported is None else [f"annotator/{layer}/module.py: {reported}"]
    assert violations(tmp_path) == expected


def test_pycocotools_is_imported_by_the_cocos_module_of_infrastructure_and_by_nothing_else():
    # The run-length coding of the masks is the COCO export's business (spec 8.1). The use case that makes the
    # export lives in ``application``, which may not import it, and is handed ``build_coco`` instead
    # (``application/export.py`` says why); so the library has one user in the whole program.
    users = sorted(file.relative_to(SOURCE_ROOT).as_posix()
                   for file in SOURCE_ROOT.joinpath(PACKAGE).rglob("*.py")
                   if any(module.split(".")[0] == "pycocotools" for module in imported_modules(file, SOURCE_ROOT)))

    assert users == ["annotator/infrastructure/coco.py"]


def test_subprocess_is_imported_by_the_backup_runner_and_by_nothing_else():
    # Starting a program (``pg_dump``, ``pg_restore``) is the outside world's business. The standard library is allowed
    # to every layer, so the table above cannot say that the application must not do it; this does. The use case of the
    # backups (``application/backups.py``) is handed a runner and asks it, as the export is handed ``build_coco``.
    users = sorted(file.relative_to(SOURCE_ROOT).as_posix()
                   for file in SOURCE_ROOT.joinpath(PACKAGE).rglob("*.py")
                   if any(module.split(".")[0] == "subprocess" for module in imported_modules(file, SOURCE_ROOT)))

    assert users == ["annotator/infrastructure/pg_backup.py"]


def test_imports_inside_functions_and_type_checking_blocks_count(tmp_path):
    make_tree(tmp_path, {"annotator/domain/hidden.py": (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from annotator.application import ports\n"
        "def later():\n"
        "    import sqlalchemy\n"
        "    from fastapi import FastAPI\n"
        "class K:\n"
        "    def method(self):\n"
        "        import PIL\n")})
    assert violations(tmp_path) == [
        "annotator/domain/hidden.py: annotator.application",
        "annotator/domain/hidden.py: sqlalchemy",
        "annotator/domain/hidden.py: fastapi",
        "annotator/domain/hidden.py: PIL",
    ]


def test_relative_imports_are_resolved_from_the_folder_they_are_written_in(tmp_path):
    make_tree(tmp_path, {
        "annotator/domain/__init__.py": "from . import errors\nfrom .labels import Label\n",
        "annotator/domain/sub/deep.py": (
            "from .. import labels\n"                  # annotator.domain: fine
            "from ... import settings\n"               # annotator.settings: not for the domain
            "from ...infrastructure import orm\n"),   # annotator.infrastructure: not for the domain
    })
    assert violations(tmp_path) == [
        "annotator/domain/sub/deep.py: annotator.settings",
        "annotator/domain/sub/deep.py: annotator.infrastructure",
    ]


def test_every_offending_import_is_listed_and_a_repeated_one_only_once(tmp_path):
    make_tree(tmp_path, {
        "annotator/domain/a.py": "import sqlalchemy\nimport sqlalchemy\nimport json\n",
        "annotator/domain/b.py": "import PIL.Image\nimport yaml\n",
        "annotator/interfaces/c.py": "import psycopg\n",
    })
    assert violations(tmp_path) == [
        "annotator/domain/a.py: sqlalchemy",
        "annotator/domain/b.py: PIL.Image",
        "annotator/domain/b.py: yaml",
        "annotator/interfaces/c.py: psycopg",
    ]


def test_only_the_four_layer_folders_are_checked(tmp_path):
    # bootstrap.py and __main__.py see every layer by design; settings.py and the v1 modules
    # are outside the layers; a layer that does not exist yet has no files.
    make_tree(tmp_path, {
        "annotator/bootstrap.py": "import sqlalchemy\nfrom annotator.interfaces import web\n",
        "annotator/__main__.py": "from annotator.infrastructure import database\n",
        "annotator/settings.py": "import re\n",
        "annotator/labels.py": "import sqlite3\n",
        "annotator/domain/ok.py": "import re\n",
    })
    assert violations(tmp_path) == []


def test_an_empty_or_missing_tree_has_no_violations(tmp_path):
    assert violations(tmp_path) == []
    make_tree(tmp_path, {"annotator/application/__init__.py": ""})
    assert violations(tmp_path) == []
