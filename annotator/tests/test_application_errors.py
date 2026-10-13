"""Tests for annotator.application.errors: the ways a use case can fail that the domain cannot know of.

The domain's errors say that a rule was broken. These say that something around the rules went
wrong: the request has problems that block it (``ProjectProblems``), the project's files cannot be
read (``ProjectBroken``), a picture is missing or cannot be used, a drawing is too big. As with the
domain's errors, what the outer layers rely on is checked here: every error is an
``ApplicationError`` (one ``except`` clause, or one table, handles them all), the details are
attributes, and the message is a sentence for a person (the API sends ``str(error)`` as the
``message`` of its answer).

Application errors and domain errors are different families on purpose: the interface layer has
one table for each, and a class that is in neither is a bug that must show as a failure.
"""

import pytest

from annotator.application import errors
from annotator.application.errors import (
    ApplicationError,
    BackupFailed,
    CropTooLarge,
    ExportFailed,
    ImageFileMissing,
    LabelTaken,
    LabelTooSimilar,
    ProjectBroken,
    ProjectProblems,
    ServerRunning,
    UnknownBackup,
    UnknownExport,
    UnreadableImage,
    UnsupportedImage,
)
from annotator.domain.errors import DomainError

REPORT = {"name": "tiny", "images": 3, "boxes": 0, "groups": [], "queue_order": [],
          "problems": ["images folder: 'tiny/nowhere' is not a folder in the data folder"],
          "warnings": []}
CARIES = {"label_id": 1, "name": "caries", "color": "#e6194b", "n_uses": 0}
CARIE = {"label_id": 2, "name": "carie", "color": "#3cb44b", "n_uses": 3}


def every_error():
    """One instance of every error class of the module, with details like a real one has."""
    return [
        ProjectProblems(REPORT), ProjectBroken("tiny", "the images folder cannot be read"),
        ImageFileMissing("tiny/images/img_a.png"), UnreadableImage(), UnsupportedImage(),
        CropTooLarge(), LabelTaken(CARIES), LabelTooSimilar([CARIES, CARIE]),
        ExportFailed(), UnknownExport("tiny", "x.json"),
        BackupFailed(), UnknownBackup("manual-20261012-181500Z.dump"), ServerRunning(),
    ]


def test_the_list_above_has_every_error_class_of_the_module():
    # So that a class added to the module without a test here is noticed.
    classes = {value for value in vars(errors).values()
               if isinstance(value, type) and issubclass(value, ApplicationError)}
    assert {type(error) for error in every_error()} == classes - {ApplicationError}


@pytest.mark.parametrize("error", every_error(), ids=lambda error: type(error).__name__)
def test_every_error_is_an_application_error_with_a_message_for_a_person(error):
    assert isinstance(error, ApplicationError) and isinstance(error, Exception)
    assert not isinstance(error, DomainError)                          # the two families stay apart
    message = str(error)
    assert message == message.strip() and len(message.split()) >= 4    # a sentence, not a code
    assert type(error).__name__ not in message                         # and not the class name again
    with pytest.raises(ApplicationError):                              # one except catches all
        raise error


def test_errors_that_name_something_carry_it():
    assert ProjectProblems(REPORT).report is REPORT
    broken = ProjectBroken("tiny", "the images folder cannot be read")
    assert (broken.name, broken.reason) == ("tiny", "the images folder cannot be read")
    assert ImageFileMissing("tiny/images/img_a.png").path == "tiny/images/img_a.png"
    assert LabelTaken(CARIES).label is CARIES
    assert LabelTooSimilar([CARIES, CARIE]).candidates == [CARIES, CARIE]
    unknown = UnknownExport("tiny", "../x")
    assert (unknown.project, unknown.file) == ("tiny", "../x")
    assert UnknownBackup("../x").file == "../x"


def test_the_messages_name_what_they_are_about():
    assert "1 problem" in str(ProjectProblems(REPORT)) and "tiny/nowhere" in str(ProjectProblems(REPORT))
    assert str(ProjectBroken("tiny", "the images folder cannot be read")) == (
        "the project 'tiny' cannot be used: the images folder cannot be read")
    assert "tiny/images/img_a.png" in str(ImageFileMissing("tiny/images/img_a.png"))
    assert str(LabelTaken(CARIES)) == "the label 'caries' already exists"
    assert str(LabelTooSimilar([CARIES, CARIE])) == (
        "the name is very close to the existing label(s) 'caries', 'carie'")
    assert str(UnknownExport("tiny", "x.json")) == (
        "there is no export named 'x.json' among the exports of the project 'tiny'")
    assert str(UnknownBackup("x.dump")) == "there is no backup named 'x.dump' in the backups folder"


def test_project_problems_says_how_many_problems_and_shows_the_first_few():
    many = dict(REPORT, problems=[f"problem {n}" for n in range(1, 8)])
    message = str(ProjectProblems(many))
    assert message.startswith("the project has 7 problems")
    assert "problem 1" in message and "problem 3" in message
    assert "problem 4" not in message and message.endswith("...")          # the rest is in the report
    assert "1 problem:" in str(ProjectProblems(REPORT)) and "problems" not in str(ProjectProblems(REPORT))
    assert str(ProjectProblems(dict(REPORT, problems=[]))) == ProjectProblems.default_message


def test_an_error_without_a_message_says_which_problem_it_is_about():
    assert "PNG" in str(UnreadableImage()) and "JPEG" in str(UnreadableImage())
    assert "8-bit" in str(UnsupportedImage())
    assert "display image" in str(CropTooLarge())
    assert str(ExportFailed()) == "the export could not be written"
    assert str(BackupFailed()) == "the backup could not be made"
    assert "docker compose stop annotator" in str(ServerRunning())          # what to do about it
    assert str(ApplicationError()) == "the request could not be carried out"


def test_a_message_given_when_raising_replaces_the_general_one():
    assert str(CropTooLarge("the drawing is 5000 x 100 pixels, larger than the display image")) == (
        "the drawing is 5000 x 100 pixels, larger than the display image")
    assert str(ExportFailed("the export could not be written: Permission denied")).endswith("Permission denied")
    assert str(BackupFailed("the backup could not be made: pg_dump is not installed")).endswith("is not installed")
    assert str(UnsupportedImage("deep.png has 16 bits per pixel")) == "deep.png has 16 bits per pixel"
