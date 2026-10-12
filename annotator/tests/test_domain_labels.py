"""Tests for annotator.domain.labels: the project's label catalogue and the rules that protect it.

The catalogue is plain Python now: a ``LabelCatalog`` is built in memory, its methods are called,
and the tests look at what it holds. There is no database, no connection and no clock (the time
is an argument, ``NOW``), so every test runs in microseconds. These are v1's tests from
``test_labels.py`` with the same names and the same assertions, rewritten for the new objects:

* ``catalog.create(name, created_by, NOW)`` where v1 called ``create_label(conn, name,
  created_by)``, and the answer is a ``Label`` (``label.name``) where v1 gave a dict
  (``label["name"]``);
* ``LabelExists`` and ``LabelNearMatch`` carry ``Label`` objects (``error.label``,
  ``error.candidates``) where v1's carried dicts;
* a deleted label's use count is an argument (``catalog.delete(label_id, uses=1)``): counting the
  annotations that use it needs the database, and the use case does that (see the spec, 4.3);
* the catalogue lists labels by number, oldest first. v1's ``list_labels`` put the most recently
  used first, which is a question for the screens (a query), not a rule of the catalogue.

The tests that were about SQLite (listing by use, soft-deleted annotations as uses, two projects,
transactions and locks) are not here; what they guaranteed moves to the repository tests.

The tests are grouped like the rules: normalising names, creating, near matches, colours and
the limit, renaming, deleting, and the catalogue's own bookkeeping.
"""

import copy
import itertools
from datetime import datetime, timedelta, timezone

import pytest

from annotator.domain.errors import (
    InvalidLabelName,
    LabelExists,
    LabelInUse,
    LabelLimit,
    LabelNearMatch,
    UnknownLabel,
)
from annotator.domain.labels import (
    MAX_LABELS,
    MAX_NAME_LENGTH,
    NEAR_MATCH_RATIO,
    PALETTE,
    Label,
    LabelCatalog,
    clean_label_name,
    label_color,
    normalize_label,
)

# The domain never reads the clock: the moment a label is made is handed in.
NOW = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def catalog():
    """The catalogue of a project that has no labels yet."""
    return LabelCatalog(project_id=None, labels=[], labels_created=0)


def names(labels):
    """The names of a list of labels, in order."""
    return [label.name for label in labels]


def create_254_labels(catalog):
    """Create the most labels a project can have. ``force=True`` skips the near-match check:
    "label 1" and "label 2" look alike, and typing 254 distinct names is not the point."""
    return [catalog.create(f"label {i}", "pai", NOW, force=True) for i in range(254)]


# --------------------------------------------------------------------------- normalising


@pytest.mark.parametrize("typed, expected", [
    ("Cárie Oclusal", "carie oclusal"),
    ("  CARIE   oclusal ", "carie oclusal"),          # case, and spaces trimmed and collapsed
    ("Cárie\toclusal\n", "carie oclusal"),            # any whitespace counts as a space
    ("carie\u00a0oclusal", "carie oclusal"),          # a non-breaking space too
    ("Ca\u0301rie", "carie"),                         # accent typed as a separate mark
    ("ÇÃO", "cao"),
    ("\uff23\uff41\uff52\uff49\uff45", "carie"),      # full-width letters become plain ones
    ("Straße", "strasse"),                            # casefold, which is stronger than lower
    ("", ""),
    ("   ", ""),
])
def test_normalize_label(typed, expected):
    assert normalize_label(typed) == expected


def test_clean_label_name_gives_the_name_to_store_and_the_name_to_compare():
    assert clean_label_name("  Cárie \t  oclusal ") == ("Cárie oclusal", "carie oclusal")
    assert clean_label_name("x" * MAX_NAME_LENGTH) == ("x" * 40, "x" * 40)
    with pytest.raises(InvalidLabelName, match="needs a name"):
        clean_label_name("   ")
    with pytest.raises(InvalidLabelName, match="at most 40 characters"):
        clean_label_name("x" * 41)


# --------------------------------------------------------------------------- creating


def test_new_project_has_no_labels(catalog):
    assert catalog.labels == []
    assert catalog.labels_created == 0


def test_create_label_returns_the_label_and_records_who_and_when(catalog):
    label = catalog.create("Cárie oclusal", "pai", NOW)
    assert label == Label(label_id=1, name="Cárie oclusal", norm_name="carie oclusal",
                          color=PALETTE[0], created_by="pai", created_at=NOW, renamed_from=[])
    assert catalog.labels == [label]   # create and the catalogue describe a label in the same way
    assert catalog.get(1) is label
    assert catalog.labels_created == 1
    assert label.created_at.utcoffset() == timedelta(0)   # the time is UTC, as in all the domain


def test_the_name_is_stored_trimmed_with_single_spaces(catalog):
    assert catalog.create("  Cárie \t  oclusal ", "pai", NOW).name == "Cárie oclusal"


def test_duplicates_detected_case_and_accent_insensitive(catalog):
    label = catalog.create("Cárie oclusal", "pai", NOW)
    with pytest.raises(LabelExists) as e:
        catalog.create("carie  OCLUSAL", "pai", NOW)
    assert e.value.label.label_id == label.label_id
    assert e.value.label == label  # the whole label, so a caller can offer it to the user
    assert len(catalog.labels) == 1


@pytest.mark.parametrize("typed", ["CÁRIE OCLUSAL", "  carie oclusal  ", "Cárie\toclusal",
                                   "Ca\u0301rie oclusal", "\uff23\uff41\uff52\uff49\uff45 oclusal"])
def test_any_way_of_writing_the_same_name_is_a_duplicate(catalog, typed):
    catalog.create("Cárie oclusal", "pai", NOW)
    with pytest.raises(LabelExists):
        catalog.create(typed, "pai", NOW)


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41, "\t\n", "\u00a0", "\u0301"])
def test_invalid_names(catalog, bad):
    with pytest.raises(InvalidLabelName):
        catalog.create(bad, "pai", NOW)
    assert catalog.labels == []
    assert catalog.labels_created == 0   # a refused name does not use up a number


def test_a_name_of_40_characters_is_accepted(catalog):
    assert catalog.create("x" * 40, "pai", NOW).name == "x" * 40
    # The limit is on the trimmed name: spaces around it do not count.
    assert catalog.create("  " + "y" * 40 + "  ", "pai", NOW).name == "y" * 40


# --------------------------------------------------------------------------- near matches


def test_near_match_needs_force(catalog):
    caries = catalog.create("caries", "pai", NOW)
    with pytest.raises(LabelNearMatch) as e:
        catalog.create("cariess", "pai", NOW)
    assert [c.label_id for c in e.value.candidates] == [caries.label_id]
    assert len(catalog.labels) == 1  # nothing was created
    assert catalog.labels_created == 1

    forced = catalog.create("cariess", "pai", NOW, force=True)
    assert forced.name == "cariess"
    assert names(catalog.labels) == ["caries", "cariess"]   # by number: the new one is last


def test_near_match_candidates_are_the_similar_labels_best_first(catalog):
    carie = catalog.create("carie", "pai", NOW)
    caries = catalog.create("caries", "pai", NOW, force=True)    # 0.91 like "carie"
    cariesz = catalog.create("cariesz", "pai", NOW, force=True)  # 0.92 like "caries"
    catalog.create("restauracao", "pai", NOW)                    # nothing like it
    with pytest.raises(LabelNearMatch) as e:
        catalog.create("cariess", "pai", NOW)
    # "cariess" is closest to "caries" (0.92), then to "cariesz" (0.86), then to "carie" (0.83);
    # "restauracao" is not close at all. By number the catalogue holds carie (1), caries (2) and
    # cariesz (3), so the candidates come in the order 2, 3, 1: neither the oldest first nor the
    # newest first. That order can only come from the similarity.
    assert names(catalog.labels) == ["carie", "caries", "cariesz", "restauracao"]
    assert e.value.candidates == [caries, cariesz, carie]
    assert [candidate.label_id for candidate in e.value.candidates] == [2, 3, 1]


def test_near_match_order_does_not_depend_on_the_order_the_labels_were_created():
    # The same three labels created in each of the six possible orders. The closest comes first
    # every time. In four of the six the right answer is neither the order of creation nor its
    # reverse, so a sort that ignored the similarity (and kept the oldest, or the newest, first)
    # would be caught there; the other two are the cases where it would happen to be right.
    for creation_order in itertools.permutations(["carie", "caries", "cariesz"]):
        catalog = LabelCatalog(project_id=None, labels=[], labels_created=0)
        for name in creation_order:
            catalog.create(name, "pai", NOW, force=True)
        assert names(catalog.near_matches("cariess")) == ["caries", "cariesz", "carie"], \
            creation_order


def test_equally_close_candidates_come_newest_first(catalog):
    # Plan decision 4: when two labels are equally like the new name, the newer one (the higher
    # number) comes first. "abcdx" is 0.80 from "abcde", and 0.80 from "abcdf" as well.
    older = catalog.create("abcde", "pai", NOW)
    newer = catalog.create("abcdf", "pai", NOW, force=True)
    assert catalog.near_matches("abcdx") == [newer, older]
    with pytest.raises(LabelNearMatch) as e:
        catalog.create("abcdx", "pai", NOW)
    assert e.value.candidates == [newer, older]


@pytest.mark.parametrize("existing, typed, is_near", [
    ("abcde", "abcdx", True),             # similarity 0.80, exactly the threshold
    ("abcd", "abcx", False),              # 0.75
    ("caries", "restauracao", False),
    ("Cárie", "CARIES", True),            # compared as normalised names: accents, case ignored
])
def test_near_match_threshold(catalog, existing, typed, is_near):
    catalog.create(existing, "pai", NOW)
    if is_near:
        with pytest.raises(LabelNearMatch):
            catalog.create(typed, "pai", NOW)
    else:
        catalog.create(typed, "pai", NOW)


def test_near_matches_takes_a_normalised_name_and_changes_nothing(catalog):
    caries = catalog.create("caries", "pai", NOW)
    assert NEAR_MATCH_RATIO == 0.8
    assert catalog.near_matches("cariess") == [caries]
    assert catalog.near_matches("restauracao") == []
    assert catalog.near_matches("caries") == [caries]   # the same name is the closest there is
    assert len(catalog.labels) == 1


def test_force_does_not_allow_a_duplicate(catalog):
    label = catalog.create("caries", "pai", NOW)
    with pytest.raises(LabelExists) as e:
        catalog.create("CÁRIES", "pai", NOW, force=True)
    assert e.value.label == label


def test_a_duplicate_is_reported_as_a_duplicate_not_as_a_near_match(catalog):
    caries = catalog.create("caries", "pai", NOW)
    catalog.create("carie", "pai", NOW, force=True)  # also close to "caries"
    with pytest.raises(LabelExists) as e:
        catalog.create("Caries", "pai", NOW)
    assert e.value.label == caries


# --------------------------------------------------------------------------- colours, limit


def test_the_palette_is_the_agreed_twenty_colours():
    assert list(PALETTE) == [
        "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
        "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8",
        "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#ff4500",
    ]


def test_colors_cycle_palette(catalog):
    labels = [catalog.create(f"label {i}", "pai", NOW, force=True) for i in range(21)]
    assert [label.color for label in labels[:20]] == list(PALETTE)
    assert labels[0].color == PALETTE[0]
    assert labels[20].color == PALETTE[0]  # the 21st label starts the palette again


def test_the_colour_depends_only_on_the_number():
    assert label_color(1) == PALETTE[0]
    assert label_color(20) == PALETTE[19]
    assert label_color(21) == PALETTE[0]
    assert label_color(254) == PALETTE[(254 - 1) % 20]


def test_label_limit(catalog):
    labels = create_254_labels(catalog)
    assert MAX_LABELS == 254
    assert len(catalog.labels) == 254
    assert labels[-1].label_id == 254
    with pytest.raises(LabelLimit):
        catalog.create("one label too many", "pai", NOW, force=True)
    assert len(catalog.labels) == 254


def test_a_deleted_labels_number_and_colour_are_not_reused(catalog):
    for name in ("alfa", "bravo", "charlie"):
        last = catalog.create(name, "pai", NOW)
    catalog.delete(last.label_id, uses=0)
    delta = catalog.create("delta", "pai", NOW)
    # The colour follows the number of labels ever created, not the number there are now,
    # and the number is the pixel value in the exported masks, which must never change meaning.
    assert delta.label_id == 4
    assert delta.color == PALETTE[3]


def test_the_limit_counts_every_label_ever_created(catalog):
    # A label's number is its pixel value in the exported masks: 1 to 254, since 0 is the
    # background and 255 means "ignore". Numbers are never reused, so after 254 labels have been
    # created no further number fits, even if some of them were deleted again.
    labels = create_254_labels(catalog)
    catalog.delete(labels[0].label_id, uses=0)
    assert len(catalog.labels) == 253
    assert catalog.labels_created == 254
    with pytest.raises(LabelLimit):
        catalog.create("one label too many", "pai", NOW, force=True)


# --------------------------------------------------------------------------- renaming


def test_rename_keeps_history(catalog):
    label = catalog.create("old name", "pai", NOW)
    renamed = catalog.rename(label.label_id, "new name")
    assert renamed == Label(label_id=label.label_id, name="new name", norm_name="new name",
                            color=label.color, created_by="pai", created_at=NOW,
                            renamed_from=["old name"])
    assert names(catalog.labels) == ["new name"]
    assert catalog.get(label.label_id).renamed_from == ["old name"]

    catalog.rename(label.label_id, "newest name")  # the history keeps growing
    assert catalog.get(label.label_id).renamed_from == ["old name", "new name"]


def test_rename_changes_the_name_that_duplicates_are_checked_against(catalog):
    label = catalog.create("old name", "pai", NOW)
    catalog.rename(label.label_id, "Nova Etiqueta")
    with pytest.raises(LabelExists):
        catalog.create("nova etiqueta", "pai", NOW)
    catalog.create("old name", "pai", NOW)   # and the old name is free again


def test_rename_can_fix_capitalisation_and_accents(catalog):
    # "carie" and "Cárie" are the same name once normalised, but that is the label itself,
    # not a duplicate: fixing a name written badly is what renaming is for.
    label = catalog.create("carie", "pai", NOW)
    assert catalog.rename(label.label_id, "Cárie").name == "Cárie"
    assert catalog.get(label.label_id).renamed_from == ["carie"]


def test_rename_to_the_name_of_another_label_is_refused(catalog):
    caries = catalog.create("caries", "pai", NOW)
    other = catalog.create("restauracao", "pai", NOW)
    with pytest.raises(LabelExists) as e:
        catalog.rename(other.label_id, "CÁRIES")
    assert e.value.label == caries
    assert names(catalog.labels) == ["caries", "restauracao"]
    assert catalog.get(other.label_id).renamed_from == []


def test_rename_to_the_same_name_changes_nothing(catalog):
    label = catalog.create("caries", "pai", NOW)
    before = copy.deepcopy(label)   # the catalogue hands out the label itself: keep a picture
    assert catalog.rename(label.label_id, "  caries ") == before
    assert catalog.get(label.label_id) == before
    assert catalog.get(label.label_id).renamed_from == []


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41])
def test_rename_to_an_invalid_name_is_refused(catalog, bad):
    label = catalog.create("caries", "pai", NOW)
    with pytest.raises(InvalidLabelName):
        catalog.rename(label.label_id, bad)
    assert names(catalog.labels) == ["caries"]


def test_rename_unknown_label(catalog):
    with pytest.raises(UnknownLabel):
        catalog.rename(99, "name")


# --------------------------------------------------------------------------- deleting


def test_delete_refused_while_used(catalog):
    used = catalog.create("caries", "pai", NOW)
    unused = catalog.create("restauracao", "pai", NOW)
    with pytest.raises(LabelInUse):
        catalog.delete(used.label_id, uses=1)
    assert sorted(names(catalog.labels)) == ["caries", "restauracao"]

    assert catalog.delete(unused.label_id, uses=0) == unused   # an unused label can go
    assert names(catalog.labels) == ["caries"]


def test_delete_unknown_label(catalog):
    with pytest.raises(UnknownLabel):
        catalog.delete(99, uses=0)


def test_deleting_a_label_keeps_the_count_of_labels_ever_created(catalog):
    first = catalog.create("alfa", "pai", NOW)
    catalog.create("bravo", "pai", NOW)
    catalog.delete(first.label_id, uses=0)
    assert [label.label_id for label in catalog.labels] == [2]
    assert catalog.labels_created == 2          # the number 1 is gone for good
    with pytest.raises(UnknownLabel):
        catalog.get(first.label_id)


# --------------------------------------------------------------------------- the catalogue


def test_get_finds_a_label_by_its_number(catalog):
    first = catalog.create("alfa", "pai", NOW)
    second = catalog.create("bravo", "pai", NOW)
    assert catalog.get(2) is second and catalog.get(1) is first
    with pytest.raises(UnknownLabel, match="no label with the number 3") as e:
        catalog.get(3)
    assert e.value.label_id == 3


def test_the_labels_are_kept_sorted_by_number():
    # Plan decision 4. A catalogue loaded from the database may hand over its labels in any order.
    third = Label(3, "carie", "carie", label_color(3), "pai", NOW)
    first = Label(1, "alfa", "alfa", label_color(1), "pai", NOW)
    fourth = Label(4, "delta", "delta", label_color(4), "pai", NOW)
    catalog = LabelCatalog(project_id=7, labels=[third, fourth, first], labels_created=5)
    assert [label.label_id for label in catalog.labels] == [1, 3, 4]

    created = catalog.create("echo", "pai", NOW)   # numbers 2 and 5 are gone; 5 is not reused
    assert created.label_id == 6 and catalog.labels_created == 6
    assert [label.label_id for label in catalog.labels] == [1, 3, 4, 6]
    catalog.delete(3, uses=0)
    assert [label.label_id for label in catalog.labels] == [1, 4, 6]
    assert catalog.project_id == 7


def test_a_catalogue_that_could_hand_out_a_number_twice_is_refused():
    label = Label(5, "alfa", "alfa", label_color(5), "pai", NOW)
    twin = Label(5, "bravo", "bravo", label_color(5), "pai", NOW)
    with pytest.raises(ValueError, match="more than one label"):
        LabelCatalog(project_id=1, labels=[label, twin], labels_created=5)
    with pytest.raises(ValueError, match="labels_created"):
        LabelCatalog(project_id=1, labels=[label], labels_created=4)   # 5 was never handed out
    LabelCatalog(project_id=1, labels=[label], labels_created=5)       # and this one is consistent
    # Only the highest number counts: label 2 is fine with 4 created, label 5 is not.
    low = Label(2, "bravo", "bravo", label_color(2), "pai", NOW)
    with pytest.raises(ValueError, match="the label 5 exists"):
        LabelCatalog(project_id=1, labels=[label, low], labels_created=4)
