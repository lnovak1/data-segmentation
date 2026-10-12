"""Tests for annotator.domain.errors: the ways a rule can be broken, as classes.

The other domain tests check that the right error is raised at the right moment. These check the
errors themselves, the part that the outer layers rely on: every error is a ``DomainError`` (so
one ``except`` clause, or one table, can handle them all), an ``Unknown...`` error is also a
``LookupError``, the details the caller needs are attributes, and the message is a sentence a
person can read (the API sends ``str(error)`` as the answer's ``message``).
"""

from datetime import datetime, timezone

import pytest

from annotator.domain import errors
from annotator.domain.errors import (
    DomainError,
    EmptyMask,
    InvalidLabelName,
    InvalidMask,
    InvalidPath,
    InvalidProjectName,
    InvalidQueueOrder,
    LabelExists,
    LabelInUse,
    LabelLimit,
    LabelNearMatch,
    ProjectExists,
    ProjectHasWork,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownLabel,
    UnknownProject,
    UnresolvedBoxes,
    VersionConflict,
)
from annotator.domain.labels import Label

NOW = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)
CARIES = Label(1, "caries", "caries", "#e6194b", "pai", NOW)
CARIE = Label(2, "carie", "carie", "#3cb44b", "pai", NOW)


def every_error():
    """One instance of every error class of the module, with details like a real one has."""
    return [
        InvalidLabelName(), LabelExists(CARIES), LabelNearMatch([CARIES, CARIE]), LabelLimit(),
        LabelInUse(), UnknownLabel(9),
        InvalidProjectName(), InvalidPath(), InvalidQueueOrder(), UnknownProject("dev"),
        ProjectExists("dev"), ProjectHasWork(),
        EmptyMask(), InvalidMask(),
        UnknownImage("img_a"), UnknownAnnotation(7), UnknownBox("img_a_b00"), VersionConflict(3),
        UnresolvedBoxes(["img_a_b00", "img_a_b01"]),
    ]


def test_the_list_above_has_every_error_class_of_the_module():
    # So that a class added to the module without a test here is noticed.
    classes = {value for value in vars(errors).values()
               if isinstance(value, type) and issubclass(value, DomainError)}
    assert {type(error) for error in every_error()} == classes - {DomainError}


@pytest.mark.parametrize("error", every_error(), ids=lambda error: type(error).__name__)
def test_every_error_is_a_domain_error_with_a_message_for_a_person(error):
    assert isinstance(error, DomainError) and isinstance(error, Exception)
    message = str(error)
    assert message == message.strip() and len(message.split()) >= 4   # a sentence, not a code
    assert type(error).__name__ not in message                        # and not the class name again
    with pytest.raises(DomainError):                                  # one except catches all
        raise error


@pytest.mark.parametrize("error", [UnknownLabel(9), UnknownProject("dev"), UnknownImage("img_a"),
                                   UnknownAnnotation(7), UnknownBox("img_a_b00")],
                         ids=lambda error: type(error).__name__)
def test_the_unknown_errors_are_also_lookup_errors(error):
    assert isinstance(error, LookupError) and isinstance(error, DomainError)
    # LookupError, not KeyError: str() of a KeyError would put the message in quotes.
    assert not isinstance(error, KeyError)
    assert not str(error).startswith(("'", '"'))


def test_errors_that_name_something_carry_it():
    assert UnknownLabel(9).label_id == 9
    assert UnknownProject("dev").name == "dev"
    assert ProjectExists("dev").name == "dev"
    assert UnknownImage("img_a").key == "img_a"
    assert UnknownAnnotation(7).annotation_id == 7
    assert UnknownBox("img_a_b00").box_id == "img_a_b00"
    assert VersionConflict(3).current_version == 3
    assert UnresolvedBoxes(["img_a_b00", "img_a_b01"]).box_ids == ["img_a_b00", "img_a_b01"]
    assert LabelExists(CARIES).label is CARIES
    assert LabelNearMatch([CARIES, CARIE]).candidates == [CARIES, CARIE]


def test_the_messages_name_what_they_are_about():
    assert str(LabelExists(CARIES)) == "the label 'caries' already exists"
    assert str(LabelNearMatch([CARIES, CARIE])) == (
        "the name is very close to the existing label(s) 'caries', 'carie'")
    assert "'dev'" in str(UnknownProject("dev")) and "'dev'" in str(ProjectExists("dev"))
    assert "already exists" in str(ProjectExists("dev"))
    assert "version 3" in str(VersionConflict(3))
    assert str(UnresolvedBoxes(["img_a_b00", "img_a_b01"])).startswith("2 box(es)")


def test_the_messages_that_the_v1_tests_pin_are_unchanged():
    # (test_annotations.py and test_boxes.py check these two sentences word for word.)
    assert str(UnknownAnnotation(42)) == "there is no annotation with the number 42 in the project"
    assert str(UnknownBox("img_a_b99")) == "there is no box with the id 'img_a_b99' in the project"
    assert str(UnknownImage("img_a")) == "there is no image with the id 'img_a' in the project"
    assert str(UnknownLabel(99)) == "there is no label with the number 99"


def test_an_error_without_a_message_says_which_rule_it_is_about():
    assert "254" in str(LabelLimit())
    assert "1 to 40" in str(InvalidLabelName())
    assert "1 to 64" in str(InvalidProjectName())
    assert "data folder" in str(InvalidPath())
    assert "queue order" in str(InvalidQueueOrder())
    assert "annotations" in str(ProjectHasWork())
    assert "pixel" in str(EmptyMask())
    assert "PNG" in str(InvalidMask())
    assert "used" in str(LabelInUse())
    assert str(DomainError()) == "a rule of the annotator was broken"


def test_a_message_given_when_raising_replaces_the_general_one():
    assert str(InvalidPath("'../x' goes up")) == "'../x' goes up"
    assert str(InvalidLabelName("a label needs a name")) == "a label needs a name"
    assert str(EmptyMask("nothing was drawn")) == "nothing was drawn"
