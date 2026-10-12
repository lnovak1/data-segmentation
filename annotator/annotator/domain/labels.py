"""Labels: the project's own list of names, and the rules that keep it tidy.

Every annotation carries one label ("Cárie", "Restauração", ...), chosen by the expert from a
list that belongs to the project. The list starts empty and grows as the expert adds labels
while drawing; it is never shared with another project. A project's labels live in its
``LabelCatalog``, and the rules below are its methods and the small functions they use.

Annotations point to a label by its number (``label_id``), never by its name. That is why
renaming a label changes it for every annotation at once, and why the number matters: in the
exported mask images the label's number *is* the pixel value, where 0 is the background and
255 means "ignore". So label numbers must stay between 1 and 254, which is why numbers are
never reused and why there is a limit (see below).

**Names.** A name has 1 to 40 characters once the spaces around it are removed (runs of spaces
inside it are squeezed to one). Two names are the same name when ``normalize_label`` gives the
same text: accents, case and spacing do not count, so "Cárie  Oclusal" and "carie oclusal" are
one label (``LabelExists``). A name that is only *similar* to an existing one, like a typo
("cariess" next to "caries"), is refused with the list of the similar labels (``LabelNearMatch``)
unless the caller insists with ``force=True``; the app turns this into a "Did you mean ...?"
question. A list that drifts into "caries", "Caries" and "cárie" is the main way labels go wrong
over weeks of work, which is why both checks exist. Close names come back closest first, and
names that are equally close come back newest first.

**Colours.** A new label takes the next colour of ``PALETTE``, and the palette starts again
after 20: the colour is ``PALETTE[(label_id - 1) % 20]`` (``label_color``). The colour depends
only on the label's number, and a deleted label's number is not handed out again, so neither is
its turn in the palette.

**Limit.** A project can have 254 labels (``LabelLimit``). Numbers are never reused, so the limit
counts every label ever created: after 254 have been created no number is left, even if some were
deleted. Counting only the labels that exist would let a new label get the number 255 or more,
which cannot be written into a mask. The catalogue keeps that count, ``labels_created``, next to
the labels themselves; the next label's number is always ``labels_created + 1``.

**Renaming** keeps the label's number and colour and appends the old name to its history,
``renamed_from``. **Deleting** is refused (``LabelInUse``) while any annotation refers to the
label, soft-deleted annotations included: they stay in the database with their history. The
annotations are not inside the catalogue, so it cannot count them. The use case counts them (while
it holds the project's lock, so that nobody adds one meanwhile) and passes the number to
``delete(label_id, uses)``. A label with ``uses == 0`` is exactly one that can be deleted.

**The catalogue is an aggregate.** It is the one door to a project's labels: to create, rename or
delete one, a caller loads the catalogue, calls its method and saves it, and the rules above run
inside the method, so no caller can skip one. The labels are kept sorted by number, oldest first.
Which order a *screen* wants, say the labels used most recently first, is a question for a query
and not a rule of the catalogue, so it is not decided here.

A catalogue is made in memory, with no database::

    catalog = LabelCatalog(project_id=None, labels=[], labels_created=0)
    caries = catalog.create("Cárie oclusal", "pai", now)   # Label(label_id=1, color="#e6194b", ..)
    catalog.create("carie  OCLUSAL", "pai", now)           # raises LabelExists
    catalog.rename(caries.label_id, "Cárie proximal")      # the old name goes to renamed_from

``now`` is the moment the label is made, as a ``datetime`` that knows its time zone (UTC). The
domain never reads the clock itself, so the caller says what time it is.
"""

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher

from annotator.domain.errors import (
    InvalidLabelName,
    LabelExists,
    LabelInUse,
    LabelLimit,
    LabelNearMatch,
    UnknownLabel,
)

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


def clean_label_name(name: str) -> tuple[str, str]:
    """Validate a name typed by the user; return ``(name to store, normalised name)``.

    The name to store is the text trimmed, with each run of whitespace inside it squeezed to
    one space. Raises ``InvalidLabelName`` if nothing is left of it, or if what is left is
    longer than 40 characters. A name made only of accent marks also counts as empty: it
    has nothing to compare.
    """
    cleaned = " ".join(name.split())
    normalized = normalize_label(cleaned)
    if not normalized:
        raise InvalidLabelName("a label needs a name")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise InvalidLabelName(f"a label name has at most {MAX_NAME_LENGTH} characters, "
                               f"and this one has {len(cleaned)}")
    return cleaned, normalized


def label_color(label_id: int) -> str:
    """The colour of the label with this number: the palette's, starting again after 20."""
    return PALETTE[(label_id - 1) % len(PALETTE)]


@dataclass
class Label:
    """One label of a project: a number, a name, a colour, and where it came from.

    ``label_id`` is the label's number, 1 to 254, and its pixel value in the exported masks.
    ``name`` is the name as shown, ``norm_name`` the same name normalised (what duplicates are
    compared by) and ``color`` its colour from ``PALETTE``. ``created_by`` is the annotator who
    made it (``None`` when unknown) and ``created_at`` when. ``renamed_from`` lists the names it
    had before, oldest first.

    A label is an entity: it is told apart by its number, and its name can change. It changes
    only through ``LabelCatalog.rename``, which keeps ``norm_name`` and the history in step.
    """

    label_id: int
    name: str
    norm_name: str
    color: str
    created_by: str | None
    created_at: datetime
    renamed_from: list[str] = field(default_factory=list)


@dataclass
class LabelCatalog:
    """The labels of one project, and the rules for adding, renaming and deleting them.

    ``project_id`` is the project's number, or ``None`` for a catalogue not yet saved. ``labels``
    are the project's labels; they are put in order of their number whatever order they come in.
    ``labels_created`` is how many labels the project has ever created, deleted ones included.

    The constructor refuses a catalogue that could hand out a number twice (``ValueError``): two
    labels with one number, or a label numbered higher than ``labels_created`` says was ever
    handed out. A number is a pixel value in the exported masks, and the whole point of the
    numbering is that it never means two things.
    """

    project_id: int | None
    labels: list[Label]
    labels_created: int

    def __post_init__(self) -> None:
        self.labels = sorted(self.labels, key=lambda label: label.label_id)
        repeated = sorted(number for number, count
                          in Counter(label.label_id for label in self.labels).items() if count > 1)
        if repeated:
            raise ValueError(f"more than one label has the number {repeated[0]}")
        if self.labels and self.labels[-1].label_id > self.labels_created:
            raise ValueError(f"labels_created is {self.labels_created}, but the label "
                             f"{self.labels[-1].label_id} exists: a number is handed out only "
                             f"once it has been counted")

    def get(self, label_id: int) -> Label:
        """The label with this number. Raises ``UnknownLabel`` if the project has none.

        A project has at most 254 labels, so picking one out of all of them is cheap, and there
        is no second index to keep in step with the list.
        """
        for label in self.labels:
            if label.label_id == label_id:
                return label
        raise UnknownLabel(label_id)

    def create(self, name: str, created_by: str, now: datetime, *, force: bool = False) -> Label:
        """Add a label to the project and return it.

        ``created_by`` is the annotator's name and ``now`` the moment it is made. The number is
        ``labels_created + 1`` and the colour is the one that number gets. Raises:

        * ``InvalidLabelName`` if the name is empty or has more than 40 characters;
        * ``LabelExists`` if a label with the same normalised name exists (``force`` does not
          override this: two labels with one name would be one label too many);
        * ``LabelNearMatch`` if a label has a similar name, unless ``force`` is true;
        * ``LabelLimit`` if the project has used all 254 label numbers.

        Nothing is changed when an error is raised. The checks are made in this order, so a name
        that is a duplicate is reported as a duplicate even if it is also a near match.
        """
        cleaned, normalized = clean_label_name(name)
        existing = self._with_name(normalized)
        if existing is not None:
            raise LabelExists(existing)
        if not force:
            candidates = self.near_matches(normalized)
            if candidates:
                raise LabelNearMatch(candidates)
        if self.labels_created >= MAX_LABELS:
            raise LabelLimit()

        label_id = self.labels_created + 1
        label = Label(label_id=label_id, name=cleaned, norm_name=normalized,
                      color=label_color(label_id), created_by=created_by, created_at=now)
        self.labels.append(label)     # the new number is the highest, so the list stays in order
        self.labels_created = label_id
        return label

    def rename(self, label_id: int, new_name: str) -> Label:
        """Give the label a new name and return it.

        The old name is appended to the label's ``renamed_from`` history. The number and the
        colour stay, and every annotation that uses the label shows the new name. A name that
        differs from the old one only in case, accents or spacing is fine (fixing a badly written
        name is what renaming is for), and renaming a label to its current name changes nothing.

        Raises ``InvalidLabelName`` for a bad name, ``UnknownLabel`` if there is no such label and
        ``LabelExists`` if *another* label already has the name. There is no similarity check
        here, because there is no ``force`` to answer it with.
        """
        cleaned, normalized = clean_label_name(new_name)
        label = self.get(label_id)
        other = self._with_name(normalized)
        if other is not None and other.label_id != label_id:
            raise LabelExists(other)
        if cleaned != label.name:
            label.renamed_from.append(label.name)
            label.name, label.norm_name = cleaned, normalized
        return label

    def delete(self, label_id: int, uses: int) -> Label:
        """Remove a label that no annotation uses, and return it.

        ``uses`` is how many annotations refer to the label, soft-deleted ones included; the
        caller counts them (see the module docstring). Raises ``LabelInUse`` while ``uses`` is
        more than 0, and ``UnknownLabel`` if there is no such label. The label's number is not
        given to a later label: ``labels_created`` stays as it is.
        """
        label = self.get(label_id)
        if uses > 0:
            raise LabelInUse(f"the label {label.name!r} is used by {uses} annotation(s), "
                             f"deleted ones included")
        self.labels.remove(label)
        return label

    def near_matches(self, normalized: str) -> list[Label]:
        """The labels whose normalised name is close to ``normalized``, the closest first.

        Closeness is the ``SequenceMatcher`` ratio from the standard library, and a label counts
        as close from ``NEAR_MATCH_RATIO`` up. Labels that are equally close come newest first,
        the one with the highest number leading. ``normalized`` is a name that has been through
        ``normalize_label`` (``clean_label_name`` gives one). Nothing is changed.
        """
        scored = [(SequenceMatcher(None, normalized, label.norm_name).ratio(), label)
                  for label in self.labels]
        close = [(ratio, label) for ratio, label in scored if ratio >= NEAR_MATCH_RATIO]
        close.sort(key=lambda pair: (pair[0], pair[1].label_id), reverse=True)
        return [label for _, label in close]

    def _with_name(self, normalized: str) -> Label | None:
        """The label whose normalised name is ``normalized``, or ``None``."""
        return next((label for label in self.labels if label.norm_name == normalized), None)
