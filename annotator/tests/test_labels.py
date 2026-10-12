"""Tests for annotator.labels: the project's label list and the rules that protect it.

Each test gets ``conn``, an open connection to the ``tiny`` project's database (closed again
when the test ends). ``use_label`` stands in for "the expert drew something and chose this
label": these tests do not depend on annotator.annotations, so the two rows an annotation
needs are written with plain SQL.

The tests are grouped like the rules: normalising names, creating, near matches, colours and
the limit, listing, renaming, deleting, projects not sharing labels, and finally how the
functions behave with transactions (what is committed, what is locked, what happens when two
requests arrive together).
"""

import json
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from annotator.db import DB_FILE, open_db
from annotator.labels import (
    PALETTE,
    LabelExistsError,
    LabelInUseError,
    LabelInvalidError,
    LabelLimitError,
    LabelNearMatchError,
    LabelNotFoundError,
    create_label,
    delete_label,
    list_labels,
    normalize_label,
    rename_label,
)


def names(labels):
    """The names of a list of label dicts, in order."""
    return [label["name"] for label in labels]


def history(conn, label_id):
    """The old names of a label, as stored in ``renamed_from`` (a JSON list of names)."""
    row = conn.execute("SELECT renamed_from FROM labels WHERE label_id = ?",
                       (label_id,)).fetchone()
    return json.loads(row["renamed_from"])


def use_label(conn, label_id, *, image_id="img_a", updated_at="2026-10-11T09:00:00",
              deleted=False):
    """Make one annotation use the label: write the two rows it needs, with plain SQL.

    The rows are committed, as if an earlier request had saved them. ``deleted=True`` writes
    a soft-deleted annotation (the row stays in the table, marked as deleted).
    """
    conn.execute("INSERT OR IGNORE INTO images(image_id, file_name, queue_group, queue_rank) "
                 "VALUES (?, ?, 'test', 0)", (image_id, f"{image_id}.png"))
    conn.execute("INSERT INTO annotations(image_id, label_id, mask_path, area, created_at, "
                 "updated_at, version, deleted) VALUES (?, ?, 'mask.png', 1, ?, ?, 1, ?)",
                 (image_id, label_id, updated_at, updated_at, int(deleted)))
    conn.commit()


def create_254_labels(conn):
    """Create the most labels a project can have. ``force=True`` skips the near-match check:
    "label 1" and "label 2" look alike, and typing 254 distinct names is not the point."""
    return [create_label(conn, f"label {i}", "pai", force=True) for i in range(254)]


# --------------------------------------------------------------------------- normalising


@pytest.mark.parametrize("typed, expected", [
    ("Cárie Oclusal", "carie oclusal"),
    ("  CARIE   oclusal ", "carie oclusal"),          # case, and spaces trimmed and collapsed
    ("Cárie\toclusal\n", "carie oclusal"),            # any whitespace counts as a space
    ("carie oclusal", "carie oclusal"),          # a non-breaking space too
    ("Cárie", "carie"),                         # accent typed as a separate mark
    ("ÇÃO", "cao"),
    ("Ｃａｒｉｅ", "carie"),                           # full-width letters become plain ones
    ("Straße", "strasse"),                            # casefold, which is stronger than lower
    ("", ""),
    ("   ", ""),
])
def test_normalize_label(typed, expected):
    assert normalize_label(typed) == expected


# --------------------------------------------------------------------------- creating


def test_new_project_has_no_labels(conn):
    assert list_labels(conn) == []


def test_create_label_returns_the_label_and_records_who_and_when(conn):
    label = create_label(conn, "Cárie oclusal", "pai")
    assert label == {"label_id": 1, "name": "Cárie oclusal", "color": PALETTE[0], "n_uses": 0}
    assert list_labels(conn) == [label]  # create and list describe a label in the same way

    row = conn.execute("SELECT * FROM labels").fetchone()
    assert (row["norm_name"], row["created_by"], row["renamed_from"]) == (
        "carie oclusal", "pai", "[]")
    created = datetime.fromisoformat(row["created_at"])  # UTC, so it sorts as text
    assert created.utcoffset() == timedelta(0)
    assert abs(datetime.now(timezone.utc) - created) < timedelta(minutes=1)


def test_the_name_is_stored_trimmed_with_single_spaces(conn):
    assert create_label(conn, "  Cárie \t  oclusal ", "pai")["name"] == "Cárie oclusal"


def test_duplicates_detected_case_and_accent_insensitive(conn):
    lab = create_label(conn, "Cárie oclusal", "pai")
    with pytest.raises(LabelExistsError) as e:
        create_label(conn, "carie  OCLUSAL", "pai")
    assert e.value.existing["label_id"] == lab["label_id"]
    assert e.value.existing == lab  # the whole label, so a caller can offer it to the user
    assert len(list_labels(conn)) == 1


@pytest.mark.parametrize("typed", ["CÁRIE OCLUSAL", "  carie oclusal  ", "Cárie\toclusal",
                                   "Cárie oclusal", "Ｃａｒｉｅ oclusal"])
def test_any_way_of_writing_the_same_name_is_a_duplicate(conn, typed):
    create_label(conn, "Cárie oclusal", "pai")
    with pytest.raises(LabelExistsError):
        create_label(conn, typed, "pai")


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41, "\t\n", " ", "́"])
def test_invalid_names(conn, bad):
    with pytest.raises(LabelInvalidError):
        create_label(conn, bad, "pai")
    assert list_labels(conn) == []


def test_a_name_of_40_characters_is_accepted(conn):
    assert create_label(conn, "x" * 40, "pai")["name"] == "x" * 40
    # The limit is on the trimmed name: spaces around it do not count.
    assert create_label(conn, "  " + "y" * 40 + "  ", "pai")["name"] == "y" * 40


# --------------------------------------------------------------------------- near matches


def test_near_match_needs_force(conn):
    caries = create_label(conn, "caries", "pai")
    with pytest.raises(LabelNearMatchError) as e:
        create_label(conn, "cariess", "pai")
    assert [c["label_id"] for c in e.value.candidates] == [caries["label_id"]]
    assert len(list_labels(conn)) == 1  # nothing was created

    forced = create_label(conn, "cariess", "pai", force=True)
    assert forced["name"] == "cariess"
    assert names(list_labels(conn)) == ["cariess", "caries"]


def test_near_match_candidates_are_the_similar_labels_best_first(conn):
    caries = create_label(conn, "caries", "pai")
    carie = create_label(conn, "carie", "pai", force=True)  # 0.91 like "caries"
    create_label(conn, "restauracao", "pai")                # nothing like it
    with pytest.raises(LabelNearMatchError) as e:
        create_label(conn, "cariess", "pai")
    # "cariess" is closest to "caries" (0.92), then to "carie" (0.83). The list of labels has
    # the newer one first, so this order comes from the similarity, not from the list.
    assert names(list_labels(conn))[1:] == ["carie", "caries"]
    assert e.value.candidates == [caries, carie]


@pytest.mark.parametrize("existing, typed, is_near", [
    ("abcde", "abcdx", True),             # similarity 0.80, exactly the threshold
    ("abcd", "abcx", False),              # 0.75
    ("caries", "restauracao", False),
    ("Cárie", "CARIES", True),            # compared as normalised names: accents, case ignored
])
def test_near_match_threshold(conn, existing, typed, is_near):
    create_label(conn, existing, "pai")
    if is_near:
        with pytest.raises(LabelNearMatchError):
            create_label(conn, typed, "pai")
    else:
        create_label(conn, typed, "pai")


def test_force_does_not_allow_a_duplicate(conn):
    lab = create_label(conn, "caries", "pai")
    with pytest.raises(LabelExistsError) as e:
        create_label(conn, "CÁRIES", "pai", force=True)
    assert e.value.existing == lab


def test_a_duplicate_is_reported_as_a_duplicate_not_as_a_near_match(conn):
    caries = create_label(conn, "caries", "pai")
    create_label(conn, "carie", "pai", force=True)  # also close to "caries"
    with pytest.raises(LabelExistsError) as e:
        create_label(conn, "Caries", "pai")
    assert e.value.existing == caries


# --------------------------------------------------------------------------- colours, limit


def test_the_palette_is_the_agreed_twenty_colours():
    assert list(PALETTE) == [
        "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
        "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8",
        "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#ff4500",
    ]


def test_colors_cycle_palette(conn):
    labels = [create_label(conn, f"label {i}", "pai", force=True) for i in range(21)]
    assert [label["color"] for label in labels[:20]] == list(PALETTE)
    assert labels[0]["color"] == PALETTE[0]
    assert labels[20]["color"] == PALETTE[0]  # the 21st label starts the palette again


def test_label_limit(conn):
    labels = create_254_labels(conn)
    assert len(list_labels(conn)) == 254
    assert labels[-1]["label_id"] == 254
    with pytest.raises(LabelLimitError):
        create_label(conn, "one label too many", "pai", force=True)
    assert len(list_labels(conn)) == 254


def test_a_deleted_labels_number_and_colour_are_not_reused(conn):
    for name in ("alfa", "bravo", "charlie"):
        last = create_label(conn, name, "pai")
    delete_label(conn, last["label_id"])
    delta = create_label(conn, "delta", "pai")
    # The colour follows the number of labels ever created, not the number there are now,
    # and the number is the pixel value in the exported masks, which must never change meaning.
    assert delta["label_id"] == 4
    assert delta["color"] == PALETTE[3]


def test_the_limit_counts_every_label_ever_created(conn):
    # A label's number is its pixel value in the exported masks: 1 to 254, since 0 is the
    # background and 255 means "ignore". Numbers are never reused, so after 254 labels have been
    # created no further number fits, even if some of them were deleted again.
    labels = create_254_labels(conn)
    delete_label(conn, labels[0]["label_id"])
    assert len(list_labels(conn)) == 253
    with pytest.raises(LabelLimitError):
        create_label(conn, "one label too many", "pai", force=True)


# --------------------------------------------------------------------------- listing


def test_list_labels_most_recently_used_first_then_newest(conn):
    alfa = create_label(conn, "alfa", "pai")
    bravo = create_label(conn, "bravo", "pai")
    charlie = create_label(conn, "charlie", "pai")
    create_label(conn, "delta", "pai")
    use_label(conn, charlie["label_id"], updated_at="2026-10-11T10:00:00")
    use_label(conn, alfa["label_id"], updated_at="2026-10-11T09:00:00")
    use_label(conn, alfa["label_id"], updated_at="2026-10-11T08:00:00")  # older: changes nothing
    use_label(conn, bravo["label_id"], updated_at="2026-10-11T09:00:00")  # same moment as alfa

    listed = list_labels(conn)
    # charlie was used last; alfa and bravo tie, and bravo was created later; delta is unused.
    assert names(listed) == ["charlie", "bravo", "alfa", "delta"]
    assert [label["n_uses"] for label in listed] == [1, 1, 2, 0]


def test_unused_labels_are_listed_newest_first(conn):
    for name in ("alfa", "bravo", "charlie"):
        create_label(conn, name, "pai")
    assert names(list_labels(conn)) == ["charlie", "bravo", "alfa"]


def test_a_soft_deleted_annotation_still_counts_as_a_use(conn):
    # n_uses == 0 is exactly "delete_label will accept it", and a soft-deleted annotation
    # keeps its label, so it is counted. (The delete tests below check the other half.)
    lab = create_label(conn, "caries", "pai")
    use_label(conn, lab["label_id"], deleted=True)
    assert list_labels(conn)[0]["n_uses"] == 1


# --------------------------------------------------------------------------- renaming


def test_rename_keeps_history(conn):
    lab = create_label(conn, "old name", "pai")
    renamed = rename_label(conn, lab["label_id"], "new name", "pai")
    assert renamed == {"label_id": lab["label_id"], "name": "new name",
                       "color": lab["color"], "n_uses": 0}
    assert names(list_labels(conn)) == ["new name"]
    assert history(conn, lab["label_id"]) == ["old name"]

    rename_label(conn, lab["label_id"], "newest name", "pai")  # the history keeps growing
    assert history(conn, lab["label_id"]) == ["old name", "new name"]


def test_rename_changes_the_name_that_duplicates_are_checked_against(conn):
    lab = create_label(conn, "old name", "pai")
    rename_label(conn, lab["label_id"], "Nova Etiqueta", "pai")
    with pytest.raises(LabelExistsError):
        create_label(conn, "nova etiqueta", "pai")


def test_rename_can_fix_capitalisation_and_accents(conn):
    # "carie" and "Cárie" are the same name once normalised, but that is the label itself,
    # not a duplicate: fixing a name written badly is what renaming is for.
    lab = create_label(conn, "carie", "pai")
    assert rename_label(conn, lab["label_id"], "Cárie", "pai")["name"] == "Cárie"
    assert history(conn, lab["label_id"]) == ["carie"]


def test_rename_to_the_name_of_another_label_is_refused(conn):
    caries = create_label(conn, "caries", "pai")
    other = create_label(conn, "restauracao", "pai")
    with pytest.raises(LabelExistsError) as e:
        rename_label(conn, other["label_id"], "CÁRIES", "pai")
    assert e.value.existing == caries
    assert names(list_labels(conn)) == ["restauracao", "caries"]
    assert history(conn, other["label_id"]) == []


def test_rename_to_the_same_name_changes_nothing(conn):
    lab = create_label(conn, "caries", "pai")
    assert rename_label(conn, lab["label_id"], "  caries ", "pai") == lab
    assert history(conn, lab["label_id"]) == []


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41])
def test_rename_to_an_invalid_name_is_refused(conn, bad):
    lab = create_label(conn, "caries", "pai")
    with pytest.raises(LabelInvalidError):
        rename_label(conn, lab["label_id"], bad, "pai")
    assert names(list_labels(conn)) == ["caries"]


def test_renaming_is_seen_by_every_annotation_that_uses_the_label(conn):
    lab = create_label(conn, "old name", "pai")
    use_label(conn, lab["label_id"], image_id="img_a")
    use_label(conn, lab["label_id"], image_id="img_b")
    renamed = rename_label(conn, lab["label_id"], "new name", "pai")
    assert (renamed["n_uses"], renamed["color"]) == (2, lab["color"])
    # Annotations point at the label by number, so the new name reaches all of them.
    used = conn.execute("SELECT name FROM annotations JOIN labels USING (label_id)")
    assert [row["name"] for row in used] == ["new name", "new name"]


def test_rename_unknown_label(conn):
    with pytest.raises(LabelNotFoundError):
        rename_label(conn, 99, "name", "pai")


# --------------------------------------------------------------------------- deleting


def test_delete_refused_while_used(conn):
    used = create_label(conn, "caries", "pai")
    unused = create_label(conn, "restauracao", "pai")
    use_label(conn, used["label_id"])
    with pytest.raises(LabelInUseError):
        delete_label(conn, used["label_id"])
    assert sorted(names(list_labels(conn))) == ["caries", "restauracao"]

    assert delete_label(conn, unused["label_id"]) is None  # an unused label can go
    assert names(list_labels(conn)) == ["caries"]


def test_delete_is_refused_for_a_soft_deleted_annotation_too(conn):
    # A soft-deleted annotation stays in the table (with its history), so its label stays.
    lab = create_label(conn, "caries", "pai")
    use_label(conn, lab["label_id"], deleted=True)
    with pytest.raises(LabelInUseError):
        delete_label(conn, lab["label_id"])
    assert names(list_labels(conn)) == ["caries"]


def test_delete_unknown_label(conn):
    with pytest.raises(LabelNotFoundError):
        delete_label(conn, 99)


# --------------------------------------------------------------------------- projects


def test_projects_do_not_share_labels(tiny_project, plain_project):
    with closing(open_db(tiny_project)) as tiny, closing(open_db(plain_project)) as plain:
        in_tiny = create_label(tiny, "Cárie", "pai")
        assert list_labels(plain) == []

        # The same name in the other project is a new label there, not a duplicate; each
        # project numbers its labels from 1 and starts its palette from the beginning.
        in_plain = create_label(plain, "Cárie", "pai")
        assert (in_plain["label_id"], in_plain["color"]) == (1, PALETTE[0])
        assert in_tiny["label_id"] == 1

        rename_label(tiny, in_tiny["label_id"], "Cárie oclusal", "pai")
        use_label(plain, in_plain["label_id"])
        assert names(list_labels(plain)) == ["Cárie"]  # the rename did not reach it
        with pytest.raises(LabelInUseError):
            delete_label(plain, in_plain["label_id"])
        delete_label(tiny, in_tiny["label_id"])        # tiny has no annotation using it
        assert list_labels(tiny) == []
        assert names(list_labels(plain)) == ["Cárie"]

    # Two files, one in each project's state folder.
    assert (tiny_project.state_dir / DB_FILE).is_file()
    assert (plain_project.state_dir / DB_FILE).is_file()
    assert tiny_project.state_dir != plain_project.state_dir


# --------------------------------------------------------------------------- transactions


def test_changes_are_committed(tiny_project, conn):
    # A request opens its own connection, so what one connection wrote has to be committed
    # for the next request to see it.
    alfa = create_label(conn, "alfa", "pai")
    bravo = create_label(conn, "bravo", "pai")
    rename_label(conn, alfa["label_id"], "alfa 2", "pai")
    delete_label(conn, bravo["label_id"])
    with closing(open_db(tiny_project)) as second:
        assert names(list_labels(second)) == ["alfa 2"]
        assert history(second, alfa["label_id"]) == ["alfa"]


def test_a_refused_operation_leaves_no_transaction_open(tiny_project, conn):
    caries = create_label(conn, "caries", "pai")
    other = create_label(conn, "restauracao", "pai")
    use_label(conn, caries["label_id"])
    refused = [
        (lambda: create_label(conn, "", "pai"), LabelInvalidError),
        (lambda: create_label(conn, "CARIES", "pai"), LabelExistsError),
        (lambda: create_label(conn, "cariess", "pai"), LabelNearMatchError),
        (lambda: rename_label(conn, other["label_id"], "Caries", "pai"), LabelExistsError),
        (lambda: rename_label(conn, 99, "name", "pai"), LabelNotFoundError),
        (lambda: delete_label(conn, caries["label_id"]), LabelInUseError),
        (lambda: delete_label(conn, 99), LabelNotFoundError),
    ]
    for operation, error in refused:
        with pytest.raises(error):
            operation()
        assert not conn.in_transaction

    # Nothing is left holding the database's write lock: another connection can write at once.
    with closing(open_db(tiny_project)) as second:
        second.execute("PRAGMA busy_timeout = 0")  # fail now instead of waiting for the lock
        create_label(second, "outra etiqueta", "pai")


def test_label_operations_take_part_in_a_transaction_the_caller_has_open(conn):
    lab = create_label(conn, "caries", "pai")
    conn.execute("INSERT INTO images(image_id, file_name, queue_group, queue_rank) "
                 "VALUES ('img_a', 'img_a.png', 'test', 0)")
    conn.execute("INSERT INTO annotations(image_id, label_id, mask_path, area, created_at, "
                 "updated_at, version) VALUES ('img_a', ?, 'm.png', 1, 't', 't', 1)",
                 (lab["label_id"],))
    assert conn.in_transaction  # the caller has written two rows and not committed them yet

    with pytest.raises(LabelInUseError):  # the check sees the caller's own pending rows ...
        delete_label(conn, lab["label_id"])
    assert conn.in_transaction            # ... and the refusal does not throw them away
    assert conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1

    conn.rollback()                       # what happens to the caller's work is up to the caller
    delete_label(conn, lab["label_id"])
    assert list_labels(conn) == []


def test_two_requests_cannot_both_create_the_same_label(tiny_project, conn):
    # Request 1 (the test, on `conn`) is half way through creating "Cárie": it holds the write
    # lock and has inserted the row, but has not committed. Request 2, in another thread and on
    # its own connection, asks for the same name. If it checked for a duplicate before waiting
    # for the lock it would find none, and then fail on the database's UNIQUE rule. It must wait
    # first, then see the label and report it as a duplicate.
    ready, go = threading.Event(), threading.Event()
    outcome = {}

    def request_2():
        second = open_db(tiny_project)  # a connection can only be used by the thread that made it
        try:
            ready.set()
            go.wait(5)
            outcome["label"] = create_label(second, "carie", "pai")
        except Exception as error:  # recorded here, checked by the test below
            outcome["error"] = error
        finally:
            second.close()

    thread = threading.Thread(target=request_2, daemon=True)
    thread.start()
    assert ready.wait(5)

    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO labels(name, norm_name, color, created_at) "
                 "VALUES ('Cárie', 'carie', '#e6194b', 't')")
    go.set()
    time.sleep(0.3)  # long enough for request 2 to run into the lock
    conn.commit()

    thread.join(10)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), LabelExistsError), outcome
    assert outcome["error"].existing["name"] == "Cárie"
    assert names(list_labels(conn)) == ["Cárie"]
