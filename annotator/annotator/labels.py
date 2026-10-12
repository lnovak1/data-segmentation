"""Labels: the project's own list of names, and the rules that keep it tidy.

Every annotation carries one label ("Cárie", "Restauração", ...), chosen by the expert from a
list that belongs to the project. The list starts empty and grows as the expert adds labels
while drawing; it is never shared with another project. The labels live in the ``labels``
table of the project's database (see ``annotator.db``), and every function here takes the
``conn`` that ``open_db`` returns.

Annotations point to a label by its number (``label_id``), never by its name. That is why
renaming a label changes it for every annotation at once, and why the number matters: in the
exported mask images the label's number *is* the pixel value, where 0 is the background and
255 means "ignore". So label numbers must stay between 1 and 254, which is why numbers are
never reused and why there is a limit (see below).

**Names.** A name has 1 to 40 characters once the spaces around it are removed (runs of spaces
inside it are squeezed to one). Two names are the same name when ``normalize_label`` gives the
same text: accents, case and spacing do not count, so "Cárie  Oclusal" and "carie oclusal" are
one label (``LabelExistsError``). A name that is only *similar* to an existing one, like a
typo ("cariess" next to "caries"), is refused with the list of the similar labels
(``LabelNearMatchError``) unless the caller insists with ``force=True``; the app turns this
into a "Did you mean ...?" question. A list that drifts into "caries", "Caries" and "cárie" is
the main way labels go wrong over weeks of work, which is why both checks exist.

**Colours.** A new label takes the next colour of ``PALETTE``, and the palette starts again
after 20: the colour is ``PALETTE[(label_id - 1) % 20]``. The colour depends only on the
label's number, and a deleted label's number is not handed out again, so neither is its turn
in the palette.

**Limit.** A project can have 254 labels (``LabelLimitError``). Numbers are never reused, so
the limit counts every label ever created: after 254 have been created no number is left,
even if some were deleted. Counting only the labels that exist would let a new label get the
number 255 or more, which cannot be written into a mask.

**Renaming** keeps the label's number and colour and appends the old name to its history,
``renamed_from``. **Deleting** is refused (``LabelInUseError``) while any annotation refers to
the label, soft-deleted annotations included: they stay in the database with their history.
That is also how ``n_uses`` counts, so a label with ``n_uses == 0`` is exactly one that can be
deleted.

**Transactions.** The functions that write first take SQLite's write lock and only then look
at the existing labels, so two requests that arrive together run one after the other and the
second sees the first one's label (see ``annotator.db.write_transaction``, which does this).
Each function commits its change before it returns, or changes nothing if it raises. The one
exception is a caller that has a transaction of its own open: the function then takes part in
it, and the caller commits.
"""

import json
import sqlite3
import unicodedata
from difflib import SequenceMatcher

from annotator.db import utc_now, write_transaction

# The colours given to new labels, in the order they are given out.
PALETTE = (
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
    "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8",
    "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#ff4500",
)

MAX_LABELS = 254
MAX_NAME_LENGTH = 40

# Two normalised names are "similar" when difflib rates them at least this close, on a scale
# from 0 (nothing in common) to 1 (identical). 0.8 catches one wrong, missing, extra or swapped
# letter in a word of five or more letters ("carie" / "caries" is 0.91), but not labels that
# only share a first word ("carie oclusal" / "carie proximal" is 0.67).
NEAR_MATCH_RATIO = 0.8


class LabelInvalidError(Exception):
    """The name is empty, or longer than 40 characters once trimmed."""


class LabelExistsError(Exception):
    """A label with the same normalised name exists. ``existing`` is that label (a dict, like
    the ones ``list_labels`` returns), so that the caller can offer it to the user."""

    def __init__(self, existing: dict):
        super().__init__(f"the label {existing['name']!r} already exists")
        self.existing = existing


class LabelNearMatchError(Exception):
    """The name is very close to the name of one or more labels. ``candidates`` lists them
    (dicts like the ones ``list_labels`` returns), the closest first."""

    def __init__(self, candidates: list[dict]):
        names = ", ".join(repr(candidate["name"]) for candidate in candidates)
        super().__init__(f"the name is very close to the existing label(s) {names}")
        self.candidates = candidates


class LabelInUseError(Exception):
    """Annotations (soft-deleted ones included) still use the label, so it cannot be deleted."""


class LabelLimitError(Exception):
    """All 254 label numbers of the project have been used."""


class LabelNotFoundError(LookupError):
    """The project has no label with the number that was given."""


def normalize_label(name: str) -> str:
    """Return the form of ``name`` that decides whether two names are the same name.

    The accents are removed (``NFKD`` splits "á" into "a" plus a separate accent mark, which
    is then dropped; it also turns look-alike characters such as full-width letters into the
    plain ones), the case is folded (``casefold``, a stronger ``lower``: "ß" becomes "ss"),
    and any run of whitespace becomes one space, with none at either end. So "  Cárie
    OCLUSAL" becomes "carie oclusal". The text shown to the user is not changed, only the
    text compared.
    """
    decomposed = unicodedata.normalize("NFKD", name)
    unaccented = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(unaccented.casefold().split())


def list_labels(conn: sqlite3.Connection) -> list[dict]:
    """Return the project's labels as ``{label_id, name, color, n_uses}``, best choice first.

    The order is the one a label picker wants: the labels used most recently come first
    (the time of the latest save of any annotation that uses the label), and labels never used
    come last, newest first. ``n_uses`` is the number of annotations that use the label,
    soft-deleted ones included (see the module docstring). A new project has no labels.
    """
    return [_as_dict(row) for row in _labels(conn)]


def create_label(conn: sqlite3.Connection, name: str, created_by: str,
                 force: bool = False) -> dict:
    """Add a label to the project and return it as ``{label_id, name, color, n_uses}``.

    ``created_by`` is the annotator's name. The colour is the next one of ``PALETTE``. Raises:

    * ``LabelInvalidError`` if the name is empty or has more than 40 characters;
    * ``LabelExistsError`` if a label with the same normalised name exists (``force`` does not
      override this: two labels with one name would be one label too many);
    * ``LabelNearMatchError`` if a label has a similar name, unless ``force`` is true;
    * ``LabelLimitError`` if the project has used all 254 label numbers.

    Nothing is written when an error is raised.
    """
    cleaned, normalized = _check_name(name)
    with write_transaction(conn):
        existing = _with_name(conn, normalized)
        if existing is not None:
            raise LabelExistsError(_as_dict(existing))
        if not force:
            candidates = _near_matches(_labels(conn), normalized)
            if candidates:
                raise LabelNearMatchError(candidates)

        created_so_far = _labels_ever_created(conn)
        if created_so_far >= MAX_LABELS:
            raise LabelLimitError(f"a project can have at most {MAX_LABELS} labels, and "
                                  f"numbers of deleted labels are not reused")
        cursor = conn.execute(
            "INSERT INTO labels(name, norm_name, color, created_by, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (cleaned, normalized, PALETTE[created_so_far % len(PALETTE)], created_by, utc_now()))
        return _as_dict(_get(conn, cursor.lastrowid))


def rename_label(conn: sqlite3.Connection, label_id: int, new_name: str, by: str) -> dict:
    """Give the label a new name and return it as ``{label_id, name, color, n_uses}``.

    The old name is appended to the label's ``renamed_from`` history. The number and the
    colour stay, and every annotation that uses the label shows the new name. A name that
    differs from the old one only in case, accents or spacing is fine (fixing a badly written
    name is what renaming is for), and renaming a label to its current name changes nothing.

    Raises ``LabelInvalidError`` for a bad name, ``LabelNotFoundError`` if there is no such
    label and ``LabelExistsError`` if *another* label already has the name. There is no
    similarity check here, because there is no ``force`` to answer it with.

    ``by`` is the annotator who renames. The history keeps names only (the database has no
    column for who renamed), so it is accepted and not stored.
    """
    cleaned, normalized = _check_name(new_name)
    with write_transaction(conn):
        current = _get(conn, label_id)
        existing = _with_name(conn, normalized)
        if existing is not None and existing["label_id"] != label_id:
            raise LabelExistsError(_as_dict(existing))
        if cleaned != current["name"]:
            old_names = json.loads(current["renamed_from"]) + [current["name"]]
            conn.execute(
                "UPDATE labels SET name = ?, norm_name = ?, renamed_from = ? WHERE label_id = ?",
                (cleaned, normalized, json.dumps(old_names, ensure_ascii=False), label_id))
        return _as_dict(_get(conn, label_id))


def delete_label(conn: sqlite3.Connection, label_id: int) -> None:
    """Delete a label that no annotation uses.

    Raises ``LabelInUseError`` while any annotation row refers to the label, soft-deleted
    ones included, and ``LabelNotFoundError`` if there is no such label. The label's number
    is not given to a later label.
    """
    with write_transaction(conn):
        label = _get(conn, label_id)
        if label["n_uses"]:
            raise LabelInUseError(f"the label {label['name']!r} is used by {label['n_uses']} "
                                  f"annotation(s), deleted ones included")
        conn.execute("DELETE FROM labels WHERE label_id = ?", (label_id,))


def _check_name(name: str) -> tuple[str, str]:
    """Validate a name typed by the user; return ``(name to store, normalised name)``.

    The name to store is the text trimmed, with each run of whitespace inside it squeezed to
    one space. Raises ``LabelInvalidError`` if nothing is left of it, or if what is left is
    longer than 40 characters. A name made only of accent marks also counts as empty: it
    has nothing to compare.
    """
    cleaned = " ".join(name.split())
    normalized = normalize_label(cleaned)
    if not normalized:
        raise LabelInvalidError("a label needs a name")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise LabelInvalidError(f"a label name has at most {MAX_NAME_LENGTH} characters, "
                                f"and this one has {len(cleaned)}")
    return cleaned, normalized


def _near_matches(labels: list[sqlite3.Row], normalized: str) -> list[dict]:
    """The labels whose normalised name is close to ``normalized``, the closest first.

    Closeness is the ``SequenceMatcher`` ratio from the standard library. Labels that are
    equally close keep the order of ``labels`` (the sort is stable).
    """
    scored = [(SequenceMatcher(None, normalized, row["norm_name"]).ratio(), row)
              for row in labels]
    close = [(ratio, row) for ratio, row in scored if ratio >= NEAR_MATCH_RATIO]
    close.sort(key=lambda pair: pair[0], reverse=True)
    return [_as_dict(row) for _, row in close]


def _labels(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every label, with its use count, in the order ``list_labels`` returns.

    One row per label: ``label_id``, ``name``, ``norm_name``, ``color``, ``renamed_from``,
    ``n_uses`` (every annotation row that refers to the label) and ``last_used`` (the latest
    ``updated_at`` among those rows, or NULL). SQLite puts NULL last when sorting downwards,
    so unused labels come after the used ones. The final ``label_id`` makes the order
    certain when two labels were created within the same millisecond.
    """
    return conn.execute(
        "SELECT l.label_id, l.name, l.norm_name, l.color, l.renamed_from, "
        "       COUNT(a.annotation_id) AS n_uses, MAX(a.updated_at) AS last_used "
        "FROM labels AS l LEFT JOIN annotations AS a ON a.label_id = l.label_id "
        "GROUP BY l.label_id "
        "ORDER BY last_used DESC, l.created_at DESC, l.label_id DESC").fetchall()


def _get(conn: sqlite3.Connection, label_id: int) -> sqlite3.Row:
    """The row of one label, as ``_labels`` gives it; ``LabelNotFoundError`` if there is none.

    A project has at most 254 labels, so picking one out of all of them is cheap, and the
    columns and the use count are worked out in one place only.
    """
    for row in _labels(conn):
        if row["label_id"] == label_id:
            return row
    raise LabelNotFoundError(f"there is no label with the number {label_id!r}")


def _with_name(conn: sqlite3.Connection, normalized: str) -> sqlite3.Row | None:
    """The row of the label whose normalised name is ``normalized``, or ``None``."""
    return next((row for row in _labels(conn) if row["norm_name"] == normalized), None)


def _as_dict(row: sqlite3.Row) -> dict:
    """The part of a label row that the rest of the program sees."""
    return {"label_id": row["label_id"], "name": row["name"], "color": row["color"],
            "n_uses": row["n_uses"]}


def _labels_ever_created(conn: sqlite3.Connection) -> int:
    """How many labels the project has ever created, deleted ones included.

    ``label_id`` is an ``AUTOINCREMENT`` column, and for such a column SQLite keeps the highest
    number ever handed out in its ``sqlite_sequence`` table. Every label takes the next number,
    so that number is also the count. The table has no row for ``labels`` before the first
    label is created.
    """
    row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'labels'").fetchone()
    return row["seq"] if row else 0
