"""Tests for annotator.application.labels: the project's labels, listed, created, renamed and deleted.

``LabelService`` is the use-case side of the label rules. The rules themselves (what a name may be, when two
names are the same, when they are only close, the numbers, the colours, the limit of 254) belong to the domain's
``LabelCatalog`` and are tested in ``test_domain_labels.py``. What is tested here is what the use case adds:

* it finds the project and takes its lock (the rules shared by every use case are in ``test_application_expert.py``);
* it counts the uses of a label, which the catalogue cannot (annotations are another aggregate), and shows
  every label with its count, the way the iPad reads it: ``{label_id, name, color, n_uses}``;
* it turns the domain's ``LabelExists`` and ``LabelNearMatch`` into ``LabelTaken`` and ``LabelTooSimilar``, which
  carry views of the labels and not domain objects;
* it keeps nothing when a rule refuses the request, and everything when the request is carried out.

The tests are v1's ``test_labels.py`` where v1 tested the rules through its functions, now through the service on
the tiny project, over the fakes (``application_support.py``): creating, near matches, colours and the limit,
listing, renaming, deleting, and projects not sharing labels. v1's last group, about SQLite transactions and
threads, is covered by the real unit of work's tests (``test_infrastructure_unit_of_work.py``).
"""

import json

import pytest

from annotator.application.errors import LabelTaken, LabelTooSimilar
from annotator.domain.errors import (
    InvalidLabelName,
    LabelInUse,
    LabelLimit,
    UnknownLabel,
    UnknownProject,
)
from annotator.domain.labels import PALETTE

from application_support import (  # noqa: F401  (annotating, labels, projects, use_cases and work are fixtures)
    annotating,
    draw,
    labels,
    projects,
    use_cases,
    work,
)
from domain_support import NOW
from fakes import FakeUnitOfWork, clock, data, display, store  # noqa: F401  (pytest fixtures)

pytestmark = pytest.mark.usefixtures("projects")


def names(listed):
    """The names of a list of label views, in order."""
    return [label["name"] for label in listed]


def stored_labels(store):
    """The labels of the project ``tiny`` as the store keeps them: the committed catalogue's."""
    return store.catalogs[store.project("tiny").project_id].labels


# --------------------------------------------------------------------------- listing


def test_a_new_project_has_no_labels(labels):
    assert labels.list("tiny") == []


def test_labels_are_listed_with_the_most_recently_used_first_then_the_newest(labels, annotating, clock):
    alfa, bravo, charlie, delta = (labels.create("tiny", name, "pai") for name in ("alfa", "bravo", "charlie", "delta"))
    clock.advance(3600)
    draw(annotating, charlie["label_id"], 10, 10, 20, 20, image="img_b")                     # 10:00
    clock.advance(-3600)
    draw(annotating, alfa["label_id"], 30, 10, 40, 20, image="img_b")                        # 09:00
    clock.advance(-3600)
    draw(annotating, alfa["label_id"], 50, 10, 60, 20, image="img_b")                        # 08:00: older
    clock.advance(3600)
    draw(annotating, bravo["label_id"], 70, 10, 80, 20, image="img_b")                       # the same moment as alfa

    listed = labels.list("tiny")

    # charlie was used last; alfa and bravo tie, and bravo was created later; delta is unused.
    assert names(listed) == ["charlie", "bravo", "alfa", "delta"]
    assert [label["n_uses"] for label in listed] == [1, 1, 2, 0]
    assert listed[3] == delta                                    # create and list describe a label in the same way


def test_unused_labels_are_listed_newest_first(labels):
    for name in ("alfa", "bravo", "charlie"):
        labels.create("tiny", name, "pai")
    assert names(labels.list("tiny")) == ["charlie", "bravo", "alfa"]


def test_a_soft_deleted_annotation_still_counts_as_a_use(labels, annotating):
    caries = labels.create("tiny", "caries", "pai")
    annotation = draw(annotating, caries["label_id"], 10, 10, 20, 20)
    annotating.delete("tiny", annotation["annotation_id"], annotation["version"], "pai")

    # n_uses == 0 is exactly "the label can be deleted", and a soft-deleted annotation keeps its label.
    assert labels.list("tiny")[0]["n_uses"] == 1


# --------------------------------------------------------------------------- creating


def test_create_returns_the_label_as_the_ipad_reads_it_and_records_who_and_when(labels, store, clock):
    label = labels.create("tiny", "Cárie oclusal", "pai")

    assert label == {"label_id": 1, "name": "Cárie oclusal", "color": PALETTE[0], "n_uses": 0}
    assert list(label) == ["label_id", "name", "color", "n_uses"]
    assert labels.list("tiny") == [label]
    (stored,) = stored_labels(store)
    assert (stored.norm_name, stored.created_by, stored.created_at, stored.renamed_from) == (
        "carie oclusal", "pai", NOW, [])
    json.dumps(label)


def test_the_label_is_made_by_the_annotator_at_the_moment_the_clock_says(labels, store, clock):
    clock.advance(90)
    labels.create("tiny", "alfa", "filho")
    (stored,) = stored_labels(store)
    assert (stored.created_by, stored.created_at) == ("filho", clock.now())


def test_the_name_is_stored_trimmed_with_single_spaces(labels):
    assert labels.create("tiny", "  Cárie \t  oclusal ", "pai")["name"] == "Cárie oclusal"


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41, "\t\n", "́"])
def test_an_invalid_name_is_refused_and_nothing_is_saved(labels, store, bad):
    before = store.copy()
    with pytest.raises(InvalidLabelName):
        labels.create("tiny", bad, "pai")
    assert store.same_as(before)


def test_a_name_of_40_characters_is_accepted(labels):
    assert labels.create("tiny", "x" * 40, "pai")["name"] == "x" * 40
    assert labels.create("tiny", "  " + "y" * 40 + "  ", "pai")["name"] == "y" * 40      # spaces around do not count


def test_the_colours_follow_the_palette_and_start_again_after_twenty(labels):
    made = [labels.create("tiny", f"label {number}", "pai", force=True) for number in range(21)]
    assert [label["color"] for label in made[:20]] == list(PALETTE)
    assert made[20]["color"] == PALETTE[0]


def test_a_deleted_labels_number_and_colour_are_not_reused(labels):
    for name in ("alfa", "bravo", "charlie"):
        last = labels.create("tiny", name, "pai")
    labels.delete("tiny", last["label_id"])

    delta = labels.create("tiny", "delta", "pai")

    # The number is the pixel value in the exported masks, which must never change meaning.
    assert (delta["label_id"], delta["color"]) == (4, PALETTE[3])


def fill_the_catalogue(store, count):
    """Create ``count`` labels in the catalogue of ``tiny`` at once, committed: faster than 254 requests."""
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        catalog = work.labels.get(project.project_id)
        for number in range(count):
            catalog.create(f"label {number}", "pai", NOW, force=True)
        work.labels.save(catalog)
        work.commit()


def test_the_limit_of_254_labels_reaches_the_caller_and_counts_every_label_ever_created(labels, store):
    fill_the_catalogue(store, 254)
    labels.delete("tiny", 1)                                               # 253 labels now, but 254 were created
    before = store.copy()

    with pytest.raises(LabelLimit):
        labels.create("tiny", "one label too many", "pai", force=True)

    assert len(labels.list("tiny")) == 253 and store.same_as(before)


# --------------------------------------------------------------------------- names that are taken or close


def test_a_name_that_is_taken_is_refused_with_a_view_of_the_label_that_has_it(labels, annotating, store):
    carie = labels.create("tiny", "Cárie oclusal", "pai")
    draw(annotating, carie["label_id"], 10, 10, 20, 20)
    draw(annotating, carie["label_id"], 30, 10, 40, 20)
    before = store.copy()

    with pytest.raises(LabelTaken) as taken:
        labels.create("tiny", "carie  OCLUSAL", "pai")

    # The whole label as the screen shows it, so that it can offer "use this one": with its uses.
    assert taken.value.label == {"label_id": 1, "name": "Cárie oclusal", "color": PALETTE[0], "n_uses": 2}
    assert len(labels.list("tiny")) == 1 and store.same_as(before)


@pytest.mark.parametrize("typed", ["CÁRIE OCLUSAL", "  carie oclusal  ", "Cárie\toclusal", "Cárie oclusal",
                                   "Ｃａｒｉｅ oclusal"])
def test_any_way_of_writing_the_same_name_is_taken(labels, typed):
    labels.create("tiny", "Cárie oclusal", "pai")
    with pytest.raises(LabelTaken):
        labels.create("tiny", typed, "pai")


def test_a_name_that_is_close_to_another_needs_force(labels, store):
    caries = labels.create("tiny", "caries", "pai")
    before = store.copy()

    with pytest.raises(LabelTooSimilar) as similar:
        labels.create("tiny", "cariess", "pai")

    assert similar.value.candidates == [caries]
    assert store.same_as(before)                                           # nothing was created
    forced = labels.create("tiny", "cariess", "pai", force=True)
    assert forced["name"] == "cariess"
    assert names(labels.list("tiny")) == ["cariess", "caries"]


def test_the_candidates_are_the_similar_labels_closest_first(labels):
    caries = labels.create("tiny", "caries", "pai")
    carie = labels.create("tiny", "carie", "pai", force=True)               # 0.91 like "caries"
    labels.create("tiny", "restauracao", "pai")                             # nothing like it

    with pytest.raises(LabelTooSimilar) as similar:
        labels.create("tiny", "cariess", "pai")

    # "cariess" is closest to "caries" (0.92), then to "carie" (0.83). The list has the newer label first,
    # so this order comes from the similarity and not from the list.
    assert names(labels.list("tiny"))[1:] == ["carie", "caries"]
    assert similar.value.candidates == [caries, carie]


def test_label_taken_and_too_similar_carry_label_views(labels, annotating):
    caries = labels.create("tiny", "caries", "pai")
    carie = labels.create("tiny", "carie", "pai", force=True)
    draw(annotating, caries["label_id"], 10, 10, 20, 20)

    with pytest.raises(LabelTaken) as taken:
        labels.create("tiny", "Caries", "pai")
    with pytest.raises(LabelTooSimilar) as similar:
        labels.create("tiny", "cariess", "pai")

    shown = {"label_id": 1, "name": "caries", "color": PALETTE[0], "n_uses": 1}
    assert taken.value.label == shown and type(taken.value.label) is dict          # a view, not a Label
    assert similar.value.candidates == [shown, {**carie, "n_uses": 0}]
    for view in (taken.value.label, *similar.value.candidates):
        assert list(view) == ["label_id", "name", "color", "n_uses"]
        json.dumps(view)


def test_force_does_not_get_past_a_name_that_is_taken(labels):
    caries = labels.create("tiny", "caries", "pai")
    with pytest.raises(LabelTaken) as taken:
        labels.create("tiny", "CÁRIES", "pai", force=True)
    assert taken.value.label == caries


def test_a_duplicate_is_reported_as_a_duplicate_and_not_as_a_near_match(labels):
    caries = labels.create("tiny", "caries", "pai")
    labels.create("tiny", "carie", "pai", force=True)                       # also close to "caries"
    with pytest.raises(LabelTaken) as taken:
        labels.create("tiny", "Caries", "pai")
    assert taken.value.label == caries


@pytest.mark.parametrize("existing, typed, is_near", [
    ("abcde", "abcdx", True),             # similarity 0.80, exactly the threshold
    ("abcd", "abcx", False),              # 0.75
    ("caries", "restauracao", False),
    ("Cárie", "CARIES", True),            # compared as normalised names: accents and case ignored
])
def test_how_close_a_name_must_be_to_be_questioned(labels, existing, typed, is_near):
    labels.create("tiny", existing, "pai")
    if is_near:
        with pytest.raises(LabelTooSimilar):
            labels.create("tiny", typed, "pai")
    else:
        labels.create("tiny", typed, "pai")


# --------------------------------------------------------------------------- renaming


def test_rename_returns_the_label_and_keeps_its_number_colour_and_history(labels, store):
    old = labels.create("tiny", "old name", "pai")

    renamed = labels.rename("tiny", old["label_id"], "new name")

    assert renamed == {"label_id": old["label_id"], "name": "new name", "color": old["color"], "n_uses": 0}
    assert names(labels.list("tiny")) == ["new name"]
    assert stored_labels(store)[0].renamed_from == ["old name"]
    labels.rename("tiny", old["label_id"], "newest name")                    # the history keeps growing
    assert stored_labels(store)[0].renamed_from == ["old name", "new name"]


def test_rename_changes_the_name_that_new_labels_are_checked_against(labels):
    old = labels.create("tiny", "old name", "pai")
    labels.rename("tiny", old["label_id"], "Nova Etiqueta")
    with pytest.raises(LabelTaken):
        labels.create("tiny", "nova etiqueta", "pai")
    labels.create("tiny", "old name", "pai")                                 # the old name is free again


def test_rename_can_fix_capitalisation_and_accents(labels, store):
    # "carie" and "Cárie" are the same name once normalised, but that is the label itself and not a
    # duplicate: fixing a name written badly is what renaming is for.
    carie = labels.create("tiny", "carie", "pai")
    assert labels.rename("tiny", carie["label_id"], "Cárie")["name"] == "Cárie"
    assert stored_labels(store)[0].renamed_from == ["carie"]


def test_rename_to_the_name_of_another_label_is_refused_with_a_view_of_that_label(labels, store):
    caries = labels.create("tiny", "caries", "pai")
    other = labels.create("tiny", "restauracao", "pai")
    before = store.copy()

    with pytest.raises(LabelTaken) as taken:
        labels.rename("tiny", other["label_id"], "CÁRIES")

    assert taken.value.label == caries
    assert names(labels.list("tiny")) == ["restauracao", "caries"] and store.same_as(before)


def test_rename_to_the_same_name_changes_nothing(labels, store):
    caries = labels.create("tiny", "caries", "pai")
    before = store.copy()
    assert labels.rename("tiny", caries["label_id"], "  caries ") == caries
    assert store.same_as(before) and stored_labels(store)[0].renamed_from == []


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41])
def test_rename_to_an_invalid_name_is_refused(labels, bad):
    caries = labels.create("tiny", "caries", "pai")
    with pytest.raises(InvalidLabelName):
        labels.rename("tiny", caries["label_id"], bad)
    assert names(labels.list("tiny")) == ["caries"]


def test_renaming_is_seen_by_every_annotation_that_uses_the_label(labels, annotating, work):
    old = labels.create("tiny", "old name", "pai")
    draw(annotating, old["label_id"], 10, 10, 20, 20, image="img_a")
    draw(annotating, old["label_id"], 10, 10, 20, 20, image="img_b")

    renamed = labels.rename("tiny", old["label_id"], "new name")

    assert (renamed["n_uses"], renamed["color"]) == (2, old["color"])          # the answer counts the uses
    # Annotations point at the label by number, so the new name reaches all of them.
    for image in ("img_a", "img_b"):
        assert [a["label_name"] for a in work.image("tiny", image)["annotations"]] == ["new name"]


def test_rename_of_a_label_that_does_not_exist(labels):
    with pytest.raises(UnknownLabel):
        labels.rename("tiny", 99, "name")


# --------------------------------------------------------------------------- deleting


def test_delete_returns_the_label_as_it_was_and_removes_it(labels, annotating):
    used = labels.create("tiny", "caries", "pai")
    unused = labels.create("tiny", "restauracao", "pai")
    draw(annotating, used["label_id"], 10, 10, 20, 20)

    with pytest.raises(LabelInUse):
        labels.delete("tiny", used["label_id"])
    assert sorted(names(labels.list("tiny"))) == ["caries", "restauracao"]

    assert labels.delete("tiny", unused["label_id"]) == unused                 # an unused label can go
    assert names(labels.list("tiny")) == ["caries"]


def test_delete_label_counts_soft_deleted_annotations_as_uses(labels, annotating, store):
    # A soft-deleted annotation stays in the database with its history, so its label has to stay.
    caries = labels.create("tiny", "caries", "pai")
    annotation = draw(annotating, caries["label_id"], 10, 10, 20, 20)
    annotating.delete("tiny", annotation["annotation_id"], annotation["version"], "pai")
    before = store.copy()

    with pytest.raises(LabelInUse):
        labels.delete("tiny", caries["label_id"])

    assert names(labels.list("tiny")) == ["caries"] and store.same_as(before)


def test_a_label_can_go_once_nothing_uses_it_at_all(labels, annotating):
    caries = labels.create("tiny", "caries", "pai")
    restauracao = labels.create("tiny", "restauracao", "pai")
    annotation = draw(annotating, caries["label_id"], 10, 10, 20, 20)
    annotating.update("tiny", annotation["annotation_id"], "pai", base_version=1,
                      label_id=restauracao["label_id"])                      # the drawing moves to another label
    # What counts is the label an annotation has now: the version in its history that had the old one does not hold it.
    assert labels.delete("tiny", caries["label_id"])["name"] == "caries"


def test_delete_of_a_label_that_does_not_exist(labels):
    with pytest.raises(UnknownLabel):
        labels.delete("tiny", 99)


# --------------------------------------------------------------------------- projects


def test_projects_do_not_share_labels(labels):
    in_tiny = labels.create("tiny", "Cárie", "pai")
    assert labels.list("plain") == []

    # The same name in the other project is a new label there, not a duplicate; each project numbers its labels
    # from 1 and starts its palette from the beginning.
    in_plain = labels.create("plain", "Cárie", "pai")
    assert (in_plain["label_id"], in_plain["color"], in_tiny["label_id"]) == (1, PALETTE[0], 1)

    labels.rename("tiny", in_tiny["label_id"], "Cárie oclusal")
    assert names(labels.list("plain")) == ["Cárie"]                            # the rename did not reach it
    labels.delete("tiny", in_tiny["label_id"])
    assert labels.list("tiny") == [] and names(labels.list("plain")) == ["Cárie"]


def test_a_label_used_in_one_project_can_be_deleted_in_the_other(labels, annotating):
    in_tiny = labels.create("tiny", "Cárie", "pai")
    in_plain = labels.create("plain", "Cárie", "pai")
    draw(annotating, in_plain["label_id"], 10, 10, 20, 20, project="plain")

    assert labels.delete("tiny", in_tiny["label_id"])["n_uses"] == 0
    with pytest.raises(LabelInUse):
        labels.delete("plain", in_plain["label_id"])


def test_a_project_that_does_not_exist_has_no_labels_to_ask_for(labels):
    with pytest.raises(UnknownProject):
        labels.list("nowhere")
