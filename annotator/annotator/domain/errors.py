"""Domain errors: the ways a rule of the annotator can be broken, each one a class.

When a request breaks a rule ("that label name is taken", "this image changed since you opened
it"), the domain says so by raising an error named after the rule. The error does not say what
should happen next. That is for the layer above: the web interface turns ``LabelExists`` into an
HTTP answer with the status 409 and the code ``exists``, and a command-line tool could print it
instead. The domain neither knows nor cares what HTTP is.

Every error here is a ``DomainError``, so one ``except DomainError`` catches them all, and a table
of "this error, that answer" can list them one by one. They come in four families::

    labels    InvalidLabelName   the name is empty, or longer than 40 characters
              LabelExists        a label with the same normalised name exists
              LabelNearMatch     the name is very close to existing labels (a typo?)
              LabelLimit         all 254 label numbers of the project have been used
              LabelInUse         annotations still use the label, so it cannot be deleted
              UnknownLabel       there is no label with that number
    projects  InvalidProjectName the name is not 1 to 64 letters, digits, "_" or "-"
              InvalidPath        a path is not a plain path inside the data folder
              InvalidQueueOrder  the queue order names a group twice, or a blank one
              UnknownProject     there is no project with that name
              ProjectExists      a project with that name (ignoring case) exists
              ProjectHasWork     the project has annotations or box decisions: no deleting
    masks     EmptyMask          the drawing has no pixel inside the image
              InvalidMask        the bytes are not a PNG that can be read as a mask
    images    UnknownImage       there is no image with that key
              UnknownAnnotation  there is no annotation with that number
              UnknownBox         there is no reference box with that id
              VersionConflict    the annotation is not at the version the change was based on
              UnresolvedBoxes    an image cannot be finished while boxes are unresolved

(The image errors are for the work on one image: its annotations, their versions and its boxes.)

**The message is a sentence for a person.** ``str(error)`` is written to be read: "the label
'caries' already exists". The web interface sends it as the ``message`` of its answer. An error
that is raised for a fixed reason has a general message of its own (``str(LabelLimit())`` says
that a project can have 254 labels); one that has something to tell says it when it is raised
(``InvalidPath("'../x' goes up")``) or builds it from its details.

**The details are attributes.** What the caller needs in order to answer is kept on the error, not
only in its message: ``VersionConflict(3).current_version``, ``UnresolvedBoxes(ids).box_ids``,
``LabelExists(label).label``. Nobody has to take a number out of a sentence.

**"Unknown" errors are also ``LookupError``.** Asking for something that is not there is a lookup
that fails, so ``UnknownLabel``, ``UnknownProject``, ``UnknownImage``, ``UnknownAnnotation`` and
``UnknownBox`` inherit from both ``DomainError`` and ``LookupError``. They are not ``KeyError``:
``str()`` of a ``KeyError`` shows its message in quotes, and these are read by people.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Only for the type hints below. labels.py imports this module to raise its errors, so a real
    # import here would make each of the two wait for the other to be ready.
    from annotator.domain.labels import Label


class DomainError(Exception):
    """A rule of the annotator was broken. The base of every error in this module.

    ``DomainError()`` carries ``default_message``, the general statement of the rule, and
    ``DomainError("...")`` carries the message it is given. Errors that have details (an id, a
    label) take them as arguments instead and write the message from them.
    """

    default_message = "a rule of the annotator was broken"

    def __init__(self, message: str | None = None):
        super().__init__(self.default_message if message is None else message)


# --------------------------------------------------------------------------- labels


class InvalidLabelName(DomainError):
    """The name is empty, or longer than 40 characters once trimmed."""

    default_message = "a label name has 1 to 40 characters"


class LabelExists(DomainError):
    """A label with the same normalised name exists.

    ``label`` is that label, so that the caller can offer it to the user: "you already have this
    one". Forcing does not get past this error: two labels with one name would be one too many.
    """

    def __init__(self, label: "Label"):
        super().__init__(f"the label {label.name!r} already exists")
        self.label = label


class LabelNearMatch(DomainError):
    """The name is very close to the name of one or more labels, and the caller did not insist.

    ``candidates`` lists them, the closest first. The app turns this into "Did you mean ...?".
    """

    def __init__(self, candidates: "list[Label]"):
        names = ", ".join(repr(candidate.name) for candidate in candidates)
        super().__init__(f"the name is very close to the existing label(s) {names}")
        self.candidates = candidates


class LabelLimit(DomainError):
    """All 254 label numbers of the project have been used."""

    default_message = ("a project can have at most 254 labels, and the numbers of deleted labels "
                       "are not reused")


class LabelInUse(DomainError):
    """Annotations (soft-deleted ones included) still use the label, so it cannot be deleted."""

    default_message = ("the label is still used by annotations, deleted ones included, so it "
                       "cannot be deleted")


class UnknownLabel(DomainError, LookupError):
    """The project has no label with the number that was given. ``label_id`` is that number."""

    def __init__(self, label_id: int):
        super().__init__(f"there is no label with the number {label_id!r}")
        self.label_id = label_id


# --------------------------------------------------------------------------- projects


class InvalidProjectName(DomainError):
    """The name is not 1 to 64 letters (A-Z, a-z), digits, ``_`` or ``-``."""

    default_message = "a project name has 1 to 64 letters (A-Z, a-z), digits, '_' or '-'"


class InvalidPath(DomainError):
    """A path is not a plain path inside the data folder (absolute, with ``..``, hidden, ...)."""

    default_message = ("a path must be written relative to the data folder, with '/', and must "
                       "stay inside it")


class InvalidQueueOrder(DomainError):
    """The queue order names the same group twice, or has a blank name."""

    default_message = "the queue order must list group names, each one once and none blank"


class UnknownProject(DomainError, LookupError):
    """There is no project with the name that was given. ``name`` is that name."""

    def __init__(self, name: str):
        super().__init__(f"there is no project named {name!r}")
        self.name = name


class ProjectExists(DomainError):
    """A project with that name exists, ignoring case. ``name`` is the name that was given."""

    def __init__(self, name: str):
        super().__init__(f"a project named {name!r} already exists (project names are compared "
                         f"ignoring case)")
        self.name = name


class ProjectHasWork(DomainError):
    """The project has annotations (soft-deleted ones too) or box decisions, so it stays."""

    default_message = "the project has annotations or box decisions, so it cannot be deleted"


# --------------------------------------------------------------------------- masks


class EmptyMask(DomainError):
    """The drawing has no pixel inside the image, so there is nothing to save as an annotation."""

    default_message = "the drawing has no pixel inside the image, so there is nothing to save"


class InvalidMask(DomainError):
    """The bytes are not a PNG that can be read as a mask (cut short, damaged, or not a PNG)."""

    default_message = "the mask is not a readable PNG picture"


# --------------------------------------------------------------------------- images


class UnknownImage(DomainError, LookupError):
    """The project has no image with the key that was given. ``key`` is that key."""

    def __init__(self, key: str):
        super().__init__(f"there is no image with the id {key!r} in the project")
        self.key = key


class UnknownAnnotation(DomainError, LookupError):
    """The project has no annotation with the number given. ``annotation_id`` is that number."""

    def __init__(self, annotation_id: int):
        super().__init__(f"there is no annotation with the number {annotation_id!r} in the project")
        self.annotation_id = annotation_id


class UnknownBox(DomainError, LookupError):
    """There is no reference box with the id that was given. ``box_id`` is that id."""

    def __init__(self, box_id: str):
        super().__init__(f"there is no box with the id {box_id!r} in the project")
        self.box_id = box_id


class VersionConflict(DomainError):
    """The annotation is not at the version that the change was based on.

    ``current_version`` is the version it is at now. The caller should load the annotation again
    and decide what to do; nothing was changed.
    """

    def __init__(self, current_version: int):
        super().__init__(f"the annotation is at version {current_version}, not at the version "
                         f"that the change was based on")
        self.current_version = current_version


class UnresolvedBoxes(DomainError):
    """The image cannot be finished: some of its boxes have no annotation and are not marked wrong.

    ``box_ids`` lists them, so that the screen can show the expert which ones are left.
    """

    def __init__(self, box_ids: list[str]):
        super().__init__(f"{len(box_ids)} box(es) of this image have no annotation and are not "
                         f"marked as wrong")
        self.box_ids = list(box_ids)
