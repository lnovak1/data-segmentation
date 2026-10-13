"""Application errors: the ways a use case can fail that the domain cannot know of.

The domain's errors say that a *rule* was broken: a label name is taken, an annotation changed since the
expert opened it (``domain/errors.py``). The errors here are about what surrounds the rules. The
request as a whole has problems that block it (``ProjectProblems``), a project's files cannot be read
(``ProjectBroken``), a picture is gone or cannot be used, a drawing is larger than the picture it was
drawn on. The domain has nothing to say about these: they need the data folder, or are checked before
there is a domain object to ask.

The two families stay apart on purpose. A ``DomainError`` is never an ``ApplicationError`` and the other
way round, so the layer above can keep one table of answers for each (the web interface turns
``ProjectProblems`` into a 409 with the report in the body, and ``CropTooLarge`` into a 422), and a class
that is in neither table is a bug that must show as a failure instead of passing for a mistake of the
client::

    ApplicationError
        ProjectProblems    a request to create or refresh a project has problems; carries the report
        ProjectBroken      a project's images folder cannot be used right now
        ImageFileMissing   the file of a registered image is not in the folder any more
        UnreadableImage    a picture cannot be read (not a PNG or JPEG, cut short, too large to open)
        UnsupportedImage   a picture has more than 8 bits per pixel
        CropTooLarge       a drawing is larger than the display image it was drawn on
        LabelTaken         a label with that name exists (a view of the label, for the screen)
        LabelTooSimilar    the name is close to existing labels (views of them, for the screen)
        ExportFailed       an export could not be written or listed: the disk said no (carries its words)
        UnknownExport      a file that is not one of a project's exports

The later steps of the rebuild add more.

**The message is a sentence for a person**, as with the domain's errors: ``str(error)`` is what the API
sends as the ``message`` of its answer. **The details are attributes**: ``ProjectProblems(report).report``,
``ProjectBroken(name, reason).reason``. The label errors carry *views* (plain dictionaries, ready for
JSON: ``{"label_id", "name", "color", "n_uses"}``) and not domain objects, because they are the
application's answer to a request, and an answer is made of what the screen shows.
"""


class ApplicationError(Exception):
    """A use case could not be carried out. The base of every error in this module.

    ``ApplicationError()`` carries ``default_message``, the general statement of the problem, and
    ``ApplicationError("...")`` carries the message it is given. Errors that have details take them
    as arguments instead and write the message from them.
    """

    default_message = "the request could not be carried out"

    def __init__(self, message: str | None = None):
        super().__init__(self.default_message if message is None else message)


class ProjectProblems(ApplicationError):
    """A request to create or refresh a project has problems, so nothing was done.

    ``report`` is the check report (``views.report_view``): the counts, the ``problems`` that blocked
    the request and the ``warnings`` that did not. The message says how many problems there are and
    shows the first few; the screen shows all of them from the report.
    """

    default_message = "the project has problems that must be fixed first"

    # How many problems the message shows; the report has all of them.
    _SHOWN = 3

    def __init__(self, report: dict):
        problems = report.get("problems", [])
        if problems:
            more = " ..." if len(problems) > self._SHOWN else ""
            noun = "problem" if len(problems) == 1 else "problems"
            message = f"the project has {len(problems)} {noun}: " + "; ".join(problems[:self._SHOWN]) + more
        else:
            message = None
        super().__init__(message)
        self.report = report


class ProjectBroken(ApplicationError):
    """A project's data cannot be used right now: its images folder is gone or cannot be read.

    ``name`` is the project and ``reason`` says what is wrong, in words for a person. The project is
    not lost: the expert's screens report it as broken and the admin can still see it.
    """

    def __init__(self, name: str, reason: str):
        super().__init__(f"the project {name!r} cannot be used: {reason}")
        self.name = name
        self.reason = reason


class ImageFileMissing(ApplicationError):
    """The file of a registered image is not in the folder any more.

    ``path`` is the file as the data folder names it, relative to its root (``tiny/images/img_a.png``) and never
    an absolute path of this computer. The image stays registered, with its work, in case the file comes back.
    """

    def __init__(self, path: str):
        super().__init__(f"the image file {path!r} is not there any more")
        self.path = path


class UnreadableImage(ApplicationError):
    """A picture cannot be read: it is not a PNG or JPEG, it is cut short, it is too large to open safely, or the
    system will not let the file be read."""

    default_message = "the picture cannot be read: it is not a PNG or JPEG that can be opened"


class UnsupportedImage(ApplicationError):
    """A picture has more than 8 bits per pixel, which the program does not show.

    Turning such a picture into 8 bits needs a decision (which range of values to keep) that nobody
    has made, and a wrong guess would show an almost white picture without a word.
    """

    default_message = "only 8-bit pictures are supported"


class CropTooLarge(ApplicationError):
    """A drawing is larger than the display image it was drawn on, so it cannot be real.

    The limit protects the server: a PNG is compressed, and a few kilobytes can decode into gigabytes.
    """

    default_message = "the drawing is larger than the display image it was drawn on"


class LabelTaken(ApplicationError):
    """A label with the same name exists. ``label`` is a view of it: ``{label_id, name, color, n_uses}``."""

    def __init__(self, label: dict):
        super().__init__(f"the label {label['name']!r} already exists")
        self.label = label


class LabelTooSimilar(ApplicationError):
    """The name is very close to existing labels. ``candidates`` are views of them, the closest first."""

    def __init__(self, candidates: list[dict]):
        names = ", ".join(repr(candidate["name"]) for candidate in candidates)
        super().__init__(f"the name is very close to the existing label(s) {names}")
        self.candidates = candidates


class ExportFailed(ApplicationError):
    """An export could not be written, or the folder of the exports could not be read: the disk said no.

    A folder that cannot be written (the permissions of ``./exports`` on the host), a disk that is full, a file
    that cannot be put in place. The message is a sentence for a person and ends with the operating system's own
    reason, without the path it repeats: ``the export could not be written: Permission denied``. Whatever was made
    on the way has been removed, so a failed export leaves nothing behind. The database is never touched by an
    export, so nothing there needs undoing.
    """

    default_message = "the export could not be written"


class UnknownExport(ApplicationError):
    """A file that is not one of the project's exports: its name is not an export's, or no such file is in the
    project's folder.

    ``project`` and ``file`` are what was asked for. The name is quoted in the message as it came (it came from an
    address, and may be anything); no path of this computer is ever in it.
    """

    def __init__(self, project: str, file: str):
        super().__init__(f"there is no export named {file!r} among the exports of the project {project!r}")
        self.project = project
        self.file = file
