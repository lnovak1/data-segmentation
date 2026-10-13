"""Tests for annotator.application.annotating: the expert's drawings, and the verdicts on reference boxes.

``Annotating`` saves a new drawing (``create``), changes one (``update``), deletes one (``delete``), sets its links
to the boxes by hand (``set_links``), gives back its mask (``mask_png``), and records the expert's verdict on a
box (``decide_box``). The rules of an annotation (the versions, the linking, the soft delete, when a done image goes
back to the queue) are the ``ImageTask``'s, and are tested in ``test_domain_image_task.py``. What is tested here is
what this layer adds, which is mostly about *order* and about the pictures that come with a request:

* **The drawing becomes a mask.** The iPad sends a crop of the display image and the pixel where it starts; the
  use case checks the crop against the size of the display image *before* decoding it, decodes it, and puts it
  in the pixels of the original (``Mask.place``). All of this happens before the project is locked.
* **The same save, twice, is one annotation.** ``client_uuid`` makes saving idempotent, project-wide.
* **What other aggregates must say.** The label has to exist (the catalogue is another aggregate).
* **The answer** is v1's annotation, with the name and colour the label has now.

The tests are v1's ``test_annotations.py`` and the annotation and box parts of ``test_api.py``, through the
service on the tiny project over the fakes (``application_support.py``). The image is 300 x 200 and shown as it is
(scale 1), so a pixel of the display is a pixel of the original; the tests of the scale and of the size limit use
bigger pictures, made the way the admin makes projects (``add_picture_project``). What v1 tested with files (the
mask files, the 8 MB limit of an upload, multipart parsing) is the web layer's or the repositories' now.
"""

import io

import numpy as np
import pytest
from PIL import Image

from annotator.application.errors import CropTooLarge
from annotator.domain.boxes import BoxDecision
from annotator.domain.errors import (
    EmptyMask,
    InvalidMask,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownLabel,
    VersionConflict,
)
from annotator.infrastructure.png_codec import PngMaskCodec

from application_support import (  # noqa: F401  (annotating, carie, labels, projects, use_cases, work: fixtures)
    RecordedUnits,
    UseCases,
    WatchedUnits,
    add_picture_project,
    annotating,
    blank_png,
    carie,
    draw,
    labels,
    png_of,
    projects,
    use_cases,
    work,
)
from fakes import clock, data, display, store  # noqa: F401  (pytest fixtures)

pytestmark = pytest.mark.usefixtures("projects")

ANNOTATION_KEYS = ["annotation_id", "image_id", "label_id", "label_name", "color", "unsure", "deleted", "source",
                   "linked_boxes", "bbox", "area", "version"]
BOX_KEYS = ["box_id", "xmin", "ymin", "xmax", "ymax", "decision", "linked_annotations", "resolved"]


def filled(width, height):
    """The PNG of a drawing that fills a rectangle of this size, as the iPad would send it."""
    return png_of(np.ones((height, width), dtype=bool))


def create(annotating, **changes):
    """``Annotating.create`` with good arguments for the label ``carie`` on ``img_a``, some of them changed."""
    arguments = {"project": "tiny", "key": "img_a", "annotator": "pai", "client_uuid": "u-1",
                 "mask_png": filled(20, 20), "offset_xy": (60, 60), "label_id": 1}
    arguments.update(changes)
    return annotating.create(arguments.pop("project"), arguments.pop("key"), arguments.pop("annotator"), **arguments)


# --------------------------------------------------------------------------- creating


def test_create_answers_with_the_annotation_as_the_screens_show_it(annotating, carie):
    view = draw(annotating, carie["label_id"], 50, 50, 100, 100)

    assert list(view) == ANNOTATION_KEYS
    assert view == {"annotation_id": 1, "image_id": "img_a", "label_id": 1, "label_name": "Cárie",
                    "color": "#e6194b", "unsure": False, "deleted": False, "source": "box",
                    "linked_boxes": ["img_a_b00"], "bbox": [50, 50, 100, 100], "area": 2500, "version": 1}


def test_create_stores_who_when_and_how_much_work_went_into_the_drawing(annotating, carie, store, clock):
    clock.advance(42)

    view = draw(annotating, carie["label_id"], 60, 60, 80, 80, annotator="filho", active_seconds=12.5,
                stroke_count=4, unsure=True, client_uuid="abc")

    (stored,) = store.task("tiny", "img_a").annotations
    assert (stored.annotator, stored.client_uuid, stored.unsure, stored.area, stored.version) == (
        "filho", "abc", True, 400, 1)
    assert (stored.created_at, stored.updated_at) == (clock.now(), clock.now())
    assert (stored.active_seconds, stored.stroke_count) == (12.5, 4)
    assert view["unsure"] is True


def test_the_flag_and_the_effort_have_defaults(annotating, carie, store):
    annotating.create("tiny", "img_a", "pai", client_uuid="u", mask_png=filled(20, 20), offset_xy=(60, 60), label_id=1)
    (stored,) = store.task("tiny", "img_a").annotations
    assert (stored.unsure, stored.active_seconds, stored.stroke_count) == (False, 0.0, 0)


def test_a_new_drawing_is_linked_to_the_box_that_holds_most_of_it(annotating, carie):
    inside = draw(annotating, 1, 55, 55, 95, 95)
    assert (inside["linked_boxes"], inside["source"]) == (["img_a_b00"], "box")

    elsewhere = draw(annotating, 1, 200, 150, 220, 170)            # over no box: something the boxes missed
    assert (elsewhere["linked_boxes"], elsewhere["source"]) == ([], "expert_added")

    mostly_outside = draw(annotating, 1, 90, 50, 140, 100)         # a fifth of it is in img_a_b00: not enough
    assert mostly_outside["linked_boxes"] == []


def test_in_a_project_without_boxes_the_source_is_none(annotating, labels):
    label = labels.create("plain", "Cárie", "pai")
    view = draw(annotating, label["label_id"], 50, 50, 100, 100, project="plain")
    assert (view["source"], view["linked_boxes"]) == (None, [])


def test_the_drawing_is_put_in_the_pixels_of_the_original_image(annotating, labels, use_cases, data):
    # An 8192 x 2000 picture is shown at half size, 4096 x 1000. A blob of 10 x 10 pixels drawn at the display
    # pixel (100, 20) covers 20 x 20 pixels of the original, from (200, 40) on.
    add_picture_project(use_cases, data, "wide", 8192, 2000)
    label = labels.create("wide", "Cárie", "pai")

    view = draw(annotating, label["label_id"], 100, 20, 110, 30, project="wide", image="pic")

    assert (view["bbox"], view["area"]) == ([200, 40, 220, 60], 400)


def test_a_stroke_that_runs_past_the_border_of_the_image_is_clipped_there(annotating, carie):
    corner = draw(annotating, 1, -5, -5, 5, 5)                     # a pen that started outside the picture
    far = draw(annotating, 1, 295, 195, 305, 205)
    assert (corner["bbox"], corner["area"]) == ([0, 0, 5, 5], 25)
    assert (far["bbox"], far["area"]) == ([295, 195, 300, 200], 25)


def test_the_drawing_is_trimmed_to_what_was_drawn(annotating, carie):
    crop = np.zeros((60, 60), dtype=bool)
    crop[20:30, 10:25] = True                                      # a blob inside a larger, mostly empty crop
    view = create(annotating, mask_png=png_of(crop), offset_xy=(100, 100))
    assert (view["bbox"], view["area"]) == ([110, 120, 125, 130], 150)


def test_create_does_not_open_the_image_or_change_its_status(annotating, carie, store):
    draw(annotating, 1, 50, 50, 100, 100)
    task = store.task("tiny", "img_a")
    assert (task.status, task.annotator, task.opened_at) == ("todo", None, None)


def test_a_drawing_on_an_image_that_does_not_exist_is_unknown_image(annotating, carie, store):
    before = store.copy()
    for key in ("img_zz", "img_a.png", "../x"):                     # only registered ids are accepted
        with pytest.raises(UnknownImage):
            create(annotating, key=key)
    assert store.same_as(before)


# --------------------------------------------------------------------------- the same save twice


def test_the_same_client_uuid_returns_the_first_annotation_even_from_another_image(annotating, carie, store):
    first = draw(annotating, 1, 50, 50, 100, 100, image="img_a", client_uuid="u1")
    before = store.copy()

    again = draw(annotating, 1, 10, 10, 30, 30, image="img_c", client_uuid="u1", unsure=True)   # another image

    assert again == first and again["image_id"] == "img_a"
    assert store.same_as(before)                                    # nothing was written
    assert store.task("tiny", "img_c").annotations == []


def test_a_repeated_save_writes_nothing_not_even_a_commit(store, data, clock, display, annotating, carie):
    draw(annotating, 1, 50, 50, 100, 100, client_uuid="u1")
    recorded = RecordedUnits(store)

    draw(UseCases(store, data, clock, display, units=recorded).annotating, 1, 50, 50, 100, 100, client_uuid="u1")

    assert recorded.writing == []                                   # it locked the project and looked, and let it go
    assert any("images.find_by_client_uuid" in calls for calls in recorded.units)


def test_a_repeated_save_adds_no_annotation_and_uses_no_number(annotating, carie, store):
    draw(annotating, 1, 50, 50, 100, 100, client_uuid="u1")
    draw(annotating, 1, 50, 50, 100, 100, client_uuid="u1")         # the answer was lost, so the iPad sent it again

    assert len(store.task("tiny", "img_a").annotations) == 1
    assert draw(annotating, 1, 60, 60, 80, 80, client_uuid="u2")["annotation_id"] == 2     # the next one is number 2


def test_the_repeat_shows_the_annotation_as_it_is_now(annotating, carie):
    draw(annotating, 1, 60, 60, 80, 80, client_uuid="u1")
    edited = annotating.update("tiny", 1, "pai", base_version=1, unsure=True)
    assert draw(annotating, 1, 60, 60, 80, 80, client_uuid="u1") == edited

    deleted = annotating.delete("tiny", 1, 2, "pai")
    assert draw(annotating, 1, 60, 60, 80, 80, client_uuid="u1") == deleted
    assert deleted["deleted"] is True                               # a repeat does not bring a deleted drawing back


def test_the_uuid_is_unique_in_a_project_and_not_across_projects(annotating, labels, carie, store):
    plain_label = labels.create("plain", "Cárie", "pai")
    first = draw(annotating, carie["label_id"], 50, 50, 100, 100, client_uuid="u1")
    second = draw(annotating, plain_label["label_id"], 50, 50, 100, 100, project="plain", client_uuid="u1")

    assert (first["annotation_id"], second["annotation_id"]) == (1, 2)         # two annotations, not one
    assert len(store.task("tiny", "img_a").annotations) == len(store.task("plain", "img_a").annotations) == 1


@pytest.mark.parametrize("client_uuid", ["", "   ", None])
def test_a_save_without_a_client_uuid_is_refused(annotating, carie, store, client_uuid):
    # An empty id would make every such save "the same drawing" as the one before.
    before = store.copy()
    with pytest.raises(ValueError, match="client_uuid"):
        create(annotating, client_uuid=client_uuid)
    assert store.same_as(before)


def test_a_repeat_is_recognised_before_the_label_is_looked_at(annotating, carie):
    first = draw(annotating, 1, 50, 50, 100, 100, client_uuid="u1")
    # v1's order: the uuid is looked up first. A repeat that names a label that is not there is still the same save.
    assert create(annotating, client_uuid="u1", label_id=99, offset_xy=(10, 10)) == first


def test_a_repeat_is_measured_and_placed_like_any_other_drawing_before_it_is_recognised(annotating, carie, store):
    # The size check, the decoding and the placing come before the lock and so before the lookup of the uuid
    # (that is the point: they take no lock). A repeat whose drawing is empty is refused as an empty drawing.
    draw(annotating, 1, 50, 50, 100, 100, client_uuid="u1")
    with pytest.raises(EmptyMask):
        create(annotating, client_uuid="u1", mask_png=blank_png(20, 20))


# --------------------------------------------------------------------------- the label of a drawing


def test_a_label_in_the_body_that_does_not_exist_is_unknown_label(annotating, carie, store):
    before = store.copy()

    with pytest.raises(UnknownLabel) as error:
        draw(annotating, 99, 60, 60, 80, 80)

    assert error.value.label_id == 99
    assert store.same_as(before)                                    # no annotation, and no number used
    assert draw(annotating, 1, 60, 60, 80, 80)["annotation_id"] == 1


def test_a_label_of_another_project_is_not_a_label_here(annotating, carie):
    with pytest.raises(UnknownLabel):                               # label 1 is Cárie of tiny; plain has none
        draw(annotating, carie["label_id"], 50, 50, 100, 100, project="plain")


# --------------------------------------------------------------------------- the size of a drawing


@pytest.mark.parametrize("original, display_size", [
    ((300, 200), (300, 200)),            # shown as it is
    ((5000, 100), (4096, 81)),           # 4096 across; the height 81.92 rounds down to 81
    ((6000, 4000), (4096, 2730)),        # 4096 across; the height 2730.67 rounds down to 2730
])
def test_the_largest_drawing_is_exactly_the_size_of_the_display_image(annotating, labels, use_cases, data,
                                                                     original, display_size):
    add_picture_project(use_cases, data, "sized", *original)
    label = labels.create("sized", "Cárie", "pai")

    def save(width, height, client_uuid):
        # Nothing is drawn on the picture, so a size that is accepted gets as far as "empty".
        return annotating.create("sized", "pic", "pai", client_uuid=client_uuid, mask_png=blank_png(width, height),
                                 offset_xy=(0, 0), label_id=label["label_id"])

    with pytest.raises(EmptyMask):
        save(*display_size, "exactly")                                # the size was accepted: the mask is what is wrong
    with pytest.raises(CropTooLarge):
        save(display_size[0] + 1, display_size[1], "wider")
    with pytest.raises(CropTooLarge):
        save(display_size[0], display_size[1] + 1, "taller")


def test_one_pixel_more_is_crop_too_large(annotating, carie, store):
    before = store.copy()
    for width, height in ((301, 10), (10, 201), (301, 201)):
        with pytest.raises(CropTooLarge) as error:
            create(annotating, mask_png=filled(width, height), offset_xy=(0, 0))
        assert str(error.value) == (f"the drawing is {width} x {height} pixels, "
                                    f"larger than the display image (300 x 200)")
    assert store.same_as(before)


def test_the_whole_image_is_not_too_big_a_drawing(annotating, carie):
    view = create(annotating, mask_png=filled(300, 200), offset_xy=(0, 0))
    assert (view["bbox"], view["area"]) == ([0, 0, 300, 200], 60000)


def test_the_size_limit_follows_the_display_image_of_a_shrunk_picture(annotating, labels, use_cases, data, store):
    # A 20-megapixel picture, 5472 x 3648, is shown at 4096 x 2730. A drawing is made on what is shown, so it cannot
    # be larger than that, although it would fit the original.
    add_picture_project(use_cases, data, "camera", 5472, 3648)
    label = labels.create("camera", "Cárie", "pai")

    def save(width, height, client_uuid):
        return annotating.create("camera", "pic", "pai", client_uuid=client_uuid, mask_png=filled(width, height),
                                 offset_xy=(0, 0), label_id=label["label_id"])

    fits = save(4096, 10, "fits")                                    # the whole width of the display image
    assert fits["bbox"][:3] == [0, 0, 5472]                          # kept at the size of the original
    before = store.copy()
    for width, height in ((4097, 10), (4096, 2731), (5472, 10)):     # the last is the width of the original
        with pytest.raises(CropTooLarge):
            save(width, height, f"{width}x{height}")
    assert store.same_as(before)


def test_a_drawing_that_is_too_large_is_refused_before_it_is_decoded(store, data, clock, display, carie):
    # A PNG is compressed: a few kilobytes can decode into gigabytes, so the size in its header is looked at first.
    codec = PngMaskCodec()
    units = WatchedUnits(store)
    units.watch(codec, "png_size", "decode")
    annotating = UseCases(store, data, clock, display, units=units, codec=codec).annotating

    with pytest.raises(CropTooLarge):
        create(annotating, mask_png=blank_png(5000, 5000), offset_xy=(0, 0))      # 25 million pixels to decode

    assert [name for name, _ in units.calls] == ["png_size"]         # decode was never called


@pytest.mark.parametrize("data_bytes", [b"", b"not a png at all", b"GIF89a" + bytes(100),
                                        b"\x89PNG\r\n\x1a\n" + bytes(30)])
def test_a_mask_that_is_not_a_png_is_invalid_mask(annotating, carie, store, data_bytes):
    before = store.copy()
    with pytest.raises(InvalidMask):
        create(annotating, mask_png=data_bytes)
    assert store.same_as(before)


def test_a_drawing_with_nothing_inside_the_image_is_empty_mask(annotating, carie, store):
    before = store.copy()
    with pytest.raises(EmptyMask):
        create(annotating, mask_png=filled(20, 20), offset_xy=(1000, 1000))              # all outside the picture
    with pytest.raises(EmptyMask):
        create(annotating, mask_png=filled(20, 20), offset_xy=(-100, -100))              # outside on the other side
    with pytest.raises(EmptyMask):
        create(annotating, mask_png=blank_png(20, 20), offset_xy=(60, 60))               # inside, but nothing drawn
    with pytest.raises(EmptyMask):
        create(annotating, mask_png=png_of(np.zeros((20, 20), dtype=bool)), offset_xy=(60, 60))
    assert store.same_as(before)


def test_the_mask_is_read_from_the_alpha_of_the_picture_the_canvas_exports(annotating, carie):
    # The iPad's canvas exports RGBA: opaque where the pencil went, transparent elsewhere. From 128 on counts as drawn.
    crop = np.zeros((20, 20, 4), dtype=np.uint8)
    crop[5:10, 5:10, 3] = 200                                        # opaque enough
    crop[12:15, 12:15, 3] = 100                                      # too transparent
    buffer = io.BytesIO()
    Image.fromarray(crop).save(buffer, format="PNG")

    view = create(annotating, mask_png=buffer.getvalue(), offset_xy=(60, 60))

    assert (view["bbox"], view["area"]) == ([65, 65, 70, 70], 25)


def test_a_black_and_white_picture_of_a_mask_is_read_by_its_brightness(annotating, carie):
    picture = np.zeros((20, 20), dtype=np.uint8)
    picture[5:10, 5:10] = 255                                        # white where drawn, black elsewhere, no alpha
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")

    view = create(annotating, mask_png=buffer.getvalue(), offset_xy=(60, 60))

    assert (view["bbox"], view["area"]) == ([65, 65, 70, 70], 25)


# --------------------------------------------------------------------------- what is done before the lock


def test_the_drawing_is_measured_decoded_and_placed_while_no_unit_of_work_is_open(store, data, clock, display, carie):
    # Spec 4.6: decoding an upload and placing its mask happen before the project is locked. While a drawing is
    # being decoded, the expert's other requests go through.
    codec = PngMaskCodec()
    units = WatchedUnits(store)
    units.watch(codec, "png_size", "decode")
    annotating = UseCases(store, data, clock, display, units=units, codec=codec).annotating

    draw(annotating, 1, 50, 50, 100, 100)

    assert units.calls == [("png_size", 0), ("decode", 0)]
    assert units.open_now == 0


def test_create_reads_the_image_in_one_unit_of_work_and_writes_in_another(store, data, clock, display, carie):
    recorded = RecordedUnits(store)

    draw(UseCases(store, data, clock, display, units=recorded).annotating, 1, 50, 50, 100, 100)

    reading, writing = recorded.units
    assert recorded.writing == [writing]                              # only the second unit of work wrote anything
    assert "projects.lock" not in reading                             # the first one only looked: no lock
    assert writing[0] == "projects.lock"                              # the second locks before it reads anything
    # then the uuid is looked up, and only then the annotation is added, saved and committed
    assert writing.index("projects.lock") < writing.index("images.find_by_client_uuid") < writing.index(
        "images.save") < writing.index("commit")


def test_an_update_with_a_new_drawing_is_decoded_before_the_lock_too(store, data, clock, display, carie):
    codec = PngMaskCodec()
    units = WatchedUnits(store)
    units.watch(codec, "png_size", "decode")
    annotating = UseCases(store, data, clock, display, units=units, codec=codec).annotating
    draw(annotating, 1, 60, 60, 80, 80)
    units.calls.clear()

    annotating.update("tiny", 1, "pai", base_version=1, mask_png=filled(30, 30), offset_xy=(100, 100))

    assert units.calls == [("png_size", 0), ("decode", 0)]


# --------------------------------------------------------------------------- updating


def test_update_changes_only_what_is_given(annotating, labels, carie):
    other = labels.create("tiny", "Restauração", "pai")
    created = draw(annotating, 1, 60, 60, 80, 80)

    relabelled = annotating.update("tiny", 1, "pai", base_version=1, label_id=other["label_id"])
    assert (relabelled["version"], relabelled["label_id"], relabelled["label_name"], relabelled["unsure"]) == (
        2, 2, "Restauração", False)
    assert relabelled["bbox"] == created["bbox"]                      # the drawing did not change

    flagged = annotating.update("tiny", 1, "pai", base_version=2, unsure=True)
    assert (flagged["version"], flagged["unsure"], flagged["label_name"]) == (3, True, "Restauração")

    unflagged = annotating.update("tiny", 1, "pai", base_version=3, unsure=False)
    assert unflagged["unsure"] is False
    # Every accepted call is a version, also one that gives nothing new: it is a request to save.
    assert annotating.update("tiny", 1, "pai", base_version=4)["version"] == 5


def test_updating_with_a_new_drawing_makes_a_new_version(annotating, carie):
    created = draw(annotating, 1, 60, 60, 80, 80)

    updated = annotating.update("tiny", created["annotation_id"], "pai", base_version=1, mask_png=filled(40, 20),
                                offset_xy=(55, 65), active_seconds=8.5, stroke_count=2)

    assert updated["version"] == 2 and updated["bbox"] == [55, 65, 95, 85]
    assert updated["annotation_id"] == created["annotation_id"]
    assert updated["label_id"] == created["label_id"]                 # what was not sent is kept


def test_a_new_drawing_can_move_the_annotation_to_another_box(annotating, carie):
    created = draw(annotating, 1, 55, 55, 95, 95)
    assert created["linked_boxes"] == ["img_a_b00"]

    moved = annotating.update("tiny", 1, "pai", base_version=1, mask_png=filled(40, 40), offset_xy=(155, 55))

    assert (moved["linked_boxes"], moved["source"]) == (["img_a_b01"], "box")


def test_links_set_by_hand_are_kept_when_the_drawing_changes(annotating, carie):
    draw(annotating, 1, 55, 55, 95, 95)                               # linked to img_a_b00 by the program
    annotating.set_links("tiny", 1, 1, ["img_a_b01"], "pai")          # the expert says it belongs to the other box

    redrawn = annotating.update("tiny", 1, "pai", base_version=2, mask_png=filled(40, 40), offset_xy=(55, 55))

    assert redrawn["linked_boxes"] == ["img_a_b01"]                   # drawing it again does not choose the box again


def test_update_adds_up_the_time_and_the_strokes(annotating, carie, store):
    draw(annotating, 1, 60, 60, 80, 80, active_seconds=10.0, stroke_count=3)
    annotating.update("tiny", 1, "pai", base_version=1, unsure=True, active_seconds=2.5, stroke_count=1)
    (stored,) = store.task("tiny", "img_a").annotations
    assert (stored.active_seconds, stored.stroke_count) == (12.5, 4)


@pytest.mark.parametrize("seconds", [-5.0, float("nan"), float("inf")])
def test_time_that_makes_no_sense_counts_as_zero(annotating, carie, store, seconds):
    draw(annotating, 1, 60, 60, 80, 80, active_seconds=10.0, stroke_count=3)
    annotating.update("tiny", 1, "pai", base_version=1, unsure=True, active_seconds=seconds, stroke_count=-4)
    (stored,) = store.task("tiny", "img_a").annotations
    assert (stored.active_seconds, stored.stroke_count) == (10.0, 3)


def test_update_records_who_saved_the_version_and_when(annotating, carie, store, clock):
    draw(annotating, 1, 60, 60, 80, 80, annotator="pai")
    clock.advance(90)
    annotating.update("tiny", 1, "filho", base_version=1, unsure=True)
    (stored,) = store.task("tiny", "img_a").annotations
    assert (stored.annotator, stored.updated_at) == ("pai", clock.now())     # the author stays; the time moves


def test_a_stale_base_version_is_a_version_conflict_that_says_the_current_version(annotating, carie, store):
    draw(annotating, 1, 60, 60, 80, 80)
    annotating.update("tiny", 1, "pai", base_version=1, unsure=True)          # another tab got there first: version 2
    before = store.copy()

    with pytest.raises(VersionConflict) as conflict:
        annotating.update("tiny", 1, "pai", base_version=1, label_id=1)

    assert conflict.value.current_version == 2
    assert store.same_as(before)                                              # nothing was saved


def test_a_request_wrong_in_both_ways_is_a_version_conflict_and_not_an_unknown_label(annotating, labels, carie, store):
    # The version the caller was looking at is looked at first, then the label. A stale tab can still carry a label
    # that was deleted since, and the iPad reconciles on the 409 "version_conflict": it must not be answered with
    # "unknown_label" (422), which the screen would show as a plain error. (v1's order: its _current, then its
    # _require_label.)
    restauracao = labels.create("tiny", "Restauração", "pai")
    draw(annotating, 1, 60, 60, 80, 80)
    annotating.update("tiny", 1, "pai", base_version=1, unsure=True)          # another tab got there first: version 2
    labels.delete("tiny", restauracao["label_id"])                            # and it deleted the label nobody used
    before = store.copy()

    with pytest.raises(VersionConflict) as conflict:
        annotating.update("tiny", 1, "pai", base_version=1, label_id=restauracao["label_id"])   # stale tab, old label

    assert conflict.value.current_version == 2
    assert store.same_as(before)
    with pytest.raises(UnknownLabel):                    # with the right version, the label is what is wrong
        annotating.update("tiny", 1, "pai", base_version=2, label_id=restauracao["label_id"])
    assert store.same_as(before)                         # and nothing was kept of that attempt either


# What an update is refused for when it is wrong in two ways at once: the error of the check that comes first.
# The order is the one v1 had: the offset, the annotation, the drawing (all before the lock), then under the lock
# the version, and only then the label.
UPDATE_CHECKS_IN_ORDER = {
    "an offset that is missing beats everything": (
        lambda annotating: annotating.update("tiny", 99, "pai", base_version=9, mask_png=filled(10, 10), label_id=99),
        ValueError),
    "an annotation that does not exist beats a bad drawing": (
        lambda annotating: annotating.update("tiny", 99, "pai", base_version=1, mask_png=b"nope", offset_xy=(0, 0)),
        UnknownAnnotation),
    "a drawing that is not a png beats a stale version": (
        lambda annotating: annotating.update("tiny", 1, "pai", base_version=9, mask_png=b"nope", offset_xy=(0, 0)),
        InvalidMask),
    "a drawing that is too large beats a stale version": (
        lambda annotating: annotating.update("tiny", 1, "pai", base_version=9, mask_png=filled(301, 10),
                                             offset_xy=(0, 0)), CropTooLarge),
    "a drawing that is empty beats a stale version": (
        lambda annotating: annotating.update("tiny", 1, "pai", base_version=9, mask_png=filled(10, 10),
                                             offset_xy=(400, 0)), EmptyMask),
    "a stale version beats an unknown label": (
        lambda annotating: annotating.update("tiny", 1, "pai", base_version=9, label_id=99), VersionConflict),
    "a stale version beats an unknown label, with a new drawing too": (
        lambda annotating: annotating.update("tiny", 1, "pai", base_version=9, label_id=99, mask_png=filled(10, 10),
                                             offset_xy=(60, 60)), VersionConflict),
    "an unknown label, when nothing else is wrong": (
        lambda annotating: annotating.update("tiny", 1, "pai", base_version=1, label_id=99), UnknownLabel),
}


@pytest.mark.parametrize("case", UPDATE_CHECKS_IN_ORDER)
def test_update_looks_at_what_can_be_wrong_in_a_fixed_order(annotating, carie, store, case):
    draw(annotating, 1, 60, 60, 80, 80)
    call, error = UPDATE_CHECKS_IN_ORDER[case]
    before = store.copy()

    with pytest.raises(error):
        call(annotating)

    assert store.same_as(before)


def test_a_new_drawing_needs_its_offset(annotating, carie, store):
    draw(annotating, 1, 60, 60, 80, 80)
    before = store.copy()
    with pytest.raises(ValueError, match="offset_xy"):
        annotating.update("tiny", 1, "pai", base_version=1, mask_png=filled(10, 10))
    assert store.same_as(before)


def test_update_refuses_what_it_cannot_apply_and_changes_nothing(annotating, work, carie, store):
    first = draw(annotating, 1, 60, 60, 80, 80)
    before = store.copy()
    with pytest.raises(UnknownLabel):
        annotating.update("tiny", 1, "pai", base_version=1, label_id=99)
    with pytest.raises(EmptyMask):
        annotating.update("tiny", 1, "pai", base_version=1, mask_png=filled(10, 10), offset_xy=(400, 0))
    with pytest.raises(InvalidMask):
        annotating.update("tiny", 1, "pai", base_version=1, mask_png=b"nope", offset_xy=(0, 0))
    with pytest.raises(CropTooLarge):
        annotating.update("tiny", 1, "pai", base_version=1, mask_png=filled(301, 10), offset_xy=(0, 0))

    assert store.same_as(before) and work.image("tiny", "img_a")["annotations"] == [first]
    assert annotating.update("tiny", 1, "pai", base_version=1, unsure=True)["version"] == 2    # nothing got in the way


def test_update_places_the_new_drawing_with_the_scale_and_the_size_limit_of_the_image_of_the_annotation(
        annotating, labels, use_cases, data):
    add_picture_project(use_cases, data, "wide", 8192, 2000)             # shown at 4096 x 1000
    label = labels.create("wide", "Cárie", "pai")
    created = draw(annotating, label["label_id"], 100, 20, 110, 30, project="wide", image="pic")

    moved = annotating.update("wide", created["annotation_id"], "pai", base_version=1,
                              mask_png=filled(10, 10), offset_xy=(300, 40))
    assert moved["bbox"] == [600, 80, 620, 100]
    with pytest.raises(CropTooLarge):
        annotating.update("wide", created["annotation_id"], "pai", base_version=2,
                          mask_png=filled(4097, 10), offset_xy=(0, 0))


def test_updating_a_deleted_annotation_keeps_it_deleted(annotating, carie):
    draw(annotating, 1, 60, 60, 80, 80)
    annotating.delete("tiny", 1, 1, "pai")

    updated = annotating.update("tiny", 1, "pai", base_version=2, unsure=True)

    assert (updated["deleted"], updated["version"], updated["unsure"]) == (True, 3, True)


@pytest.mark.parametrize("change", [
    lambda annotating: annotating.update("tiny", 99, "pai", base_version=1, unsure=True),
    lambda annotating: annotating.update("tiny", 99, "pai", base_version=1, mask_png=filled(10, 10), offset_xy=(0, 0)),
    lambda annotating: annotating.delete("tiny", 99, 1, "pai"),
    lambda annotating: annotating.set_links("tiny", 99, 1, [], "pai"),
    lambda annotating: annotating.mask_png("tiny", 99),
], ids=["update", "update with a drawing", "delete", "set_links", "mask_png"])
def test_an_annotation_that_does_not_exist_is_unknown(annotating, carie, store, change):
    draw(annotating, 1, 60, 60, 80, 80)
    before = store.copy()
    with pytest.raises(UnknownAnnotation) as error:
        change(annotating)
    assert error.value.annotation_id == 99
    assert store.same_as(before)


# --------------------------------------------------------------------------- deleting


def test_delete_is_soft_and_answers_with_the_annotation_as_deleted(annotating, carie, store):
    created = draw(annotating, 1, 60, 60, 80, 80)

    deleted = annotating.delete("tiny", created["annotation_id"], 1, "pai")

    assert deleted == {**created, "deleted": True, "version": 2}
    (stored,) = store.task("tiny", "img_a").annotations               # the annotation is still there, with its history
    assert stored.deleted is True


def test_a_deleted_annotation_leaves_the_image_view_and_its_mask_stays(annotating, work, carie):
    created = draw(annotating, 1, 60, 60, 80, 80)
    annotating.delete("tiny", 1, 1, "pai")

    assert work.image("tiny", "img_a")["annotations"] == []
    png, bbox = annotating.mask_png("tiny", created["annotation_id"])
    assert bbox == [60, 60, 80, 80] and PngMaskCodec().decode(png).all()


def test_deleting_the_only_drawing_of_a_box_sends_a_done_image_back_to_in_progress(annotating, work, carie, store):
    draw(annotating, 1, 50, 50, 100, 100)                              # settles img_a_b00
    annotating.decide_box("tiny", "img_a_b01", "wrong_box", None, "pai")
    work.finish("tiny", "img_a", "pai")
    assert work.image("tiny", "img_a")["status"] == "done"

    annotating.delete("tiny", 1, 1, "filho")

    image = work.image("tiny", "img_a")
    assert image["status"] == "in_progress"                            # "Image done" has to confirm it again
    assert [box["resolved"] for box in image["boxes"]] == [False, True]
    assert store.task("tiny", "img_a").annotator == "filho"            # the one who made the change has the image


def test_delete_with_a_stale_version_is_a_version_conflict(annotating, carie, store):
    draw(annotating, 1, 60, 60, 80, 80)
    annotating.update("tiny", 1, "pai", base_version=1, unsure=True)
    before = store.copy()
    with pytest.raises(VersionConflict) as conflict:
        annotating.delete("tiny", 1, 1, "pai")
    assert conflict.value.current_version == 2 and store.same_as(before)


# --------------------------------------------------------------------------- links


def test_set_links_replaces_the_links_and_the_source_follows_them(annotating, carie):
    created = draw(annotating, 1, 200, 150, 220, 170)                   # over no box
    assert created["source"] == "expert_added"

    linked = annotating.set_links("tiny", 1, 1, ["img_a_b01", "img_a_b00", "img_a_b01"], "pai")
    # The order does not matter and an id given twice counts once.
    assert (linked["linked_boxes"], linked["source"], linked["version"]) == (["img_a_b00", "img_a_b01"], "box", 2)
    assert linked["bbox"] == created["bbox"]                            # the drawing is not changed

    unlinked = annotating.set_links("tiny", 1, 2, [], "pai")
    assert (unlinked["linked_boxes"], unlinked["source"], unlinked["version"]) == ([], "expert_added", 3)


def test_set_links_with_a_box_of_another_image_is_unknown_box_and_changes_nothing(annotating, carie, store):
    draw(annotating, 1, 50, 50, 100, 100)
    before = store.copy()

    with pytest.raises(UnknownBox) as error:
        annotating.set_links("tiny", 1, 1, ["img_a_b00", "img_c_b00"], "pai")      # one good id, one of another image

    assert error.value.box_id == "img_c_b00" and store.same_as(before)


def test_set_links_with_a_stale_version_is_a_version_conflict(annotating, carie):
    draw(annotating, 1, 50, 50, 100, 100)
    with pytest.raises(VersionConflict) as conflict:
        annotating.set_links("tiny", 1, 5, [], "pai")
    assert conflict.value.current_version == 1


def test_a_link_set_by_hand_resolves_the_box_it_names(annotating, work, carie):
    draw(annotating, 1, 200, 150, 220, 170)                              # expert_added: no box is settled
    assert [box["resolved"] for box in work.image("tiny", "img_a")["boxes"]] == [False, False]

    annotating.set_links("tiny", 1, 1, ["img_a_b01"], "pai")

    boxes = work.image("tiny", "img_a")["boxes"]
    assert [box["resolved"] for box in boxes] == [False, True] and boxes[1]["linked_annotations"] == [1]


# --------------------------------------------------------------------------- the mask


def test_the_mask_comes_back_as_a_one_bit_png_with_its_box_as_a_list(annotating, carie):
    created = draw(annotating, 1, 60, 60, 80, 90)

    png, bbox = annotating.mask_png("tiny", created["annotation_id"])

    assert bbox == [60, 60, 80, 90] and type(bbox) is list              # for the X-Bbox header: x0, y0, x1, y1
    with Image.open(io.BytesIO(png)) as picture:
        assert (picture.format, picture.mode, picture.size) == ("PNG", "1", (20, 30))
    assert PngMaskCodec().decode(png).shape == (30, 20)


def test_the_mask_is_the_drawing_and_not_the_rectangle_around_it(annotating, carie):
    crop = np.tril(np.ones((20, 20), dtype=bool))                       # a triangle: it touches all four sides
    created = create(annotating, mask_png=png_of(crop), offset_xy=(100, 100))

    png, bbox = annotating.mask_png("tiny", created["annotation_id"])

    assert bbox == [100, 100, 120, 120]
    assert np.array_equal(PngMaskCodec().decode(png), crop)
    assert created["area"] == int(crop.sum())


def test_the_current_mask_follows_the_latest_drawing(annotating, carie):
    draw(annotating, 1, 60, 60, 80, 80)
    annotating.update("tiny", 1, "pai", base_version=1, mask_png=filled(40, 20), offset_xy=(55, 65))

    png, bbox = annotating.mask_png("tiny", 1)

    assert bbox == [55, 65, 95, 85] and PngMaskCodec().decode(png).shape == (20, 40)


def test_a_change_that_does_not_redraw_leaves_the_mask_as_it_is(annotating, labels, carie):
    other = labels.create("tiny", "Restauração", "pai")
    draw(annotating, 1, 60, 60, 80, 80)
    before = annotating.mask_png("tiny", 1)

    annotating.update("tiny", 1, "pai", base_version=1, label_id=other["label_id"])
    annotating.set_links("tiny", 1, 2, [], "pai")

    assert annotating.mask_png("tiny", 1) == before


# --------------------------------------------------------------------------- the verdicts on boxes


def test_decide_box_returns_the_box_views_of_its_image(annotating, carie):
    answer = annotating.decide_box("tiny", "img_a_b01", "wrong_box", "artefact", "pai")

    assert answer == [
        {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100, "decision": None,
         "linked_annotations": [], "resolved": False},
        {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100, "decision": "wrong_box",
         "linked_annotations": [], "resolved": True}]
    assert [list(box) for box in answer] == [BOX_KEYS, BOX_KEYS]
    other_image = annotating.decide_box("tiny", "img_c_b00", "wrong_box", None, "pai")
    assert [box["box_id"] for box in other_image] == ["img_c_b00"]      # the boxes of the image of that box


def test_the_reason_the_annotator_and_the_moment_of_a_verdict_are_kept(annotating, store, clock):
    clock.advance(3)
    annotating.decide_box("tiny", "img_a_b01", "wrong_box", "restoration", "filho")
    verdict = store.task("tiny", "img_a").latest_decisions["img_a_b01"]
    assert verdict == BoxDecision("img_a_b01", "wrong_box", "restoration", "filho", clock.now())


def test_a_flag_can_be_taken_back(annotating, carie):
    annotating.decide_box("tiny", "img_a_b01", "wrong_box", None, "pai")
    cleared = annotating.decide_box("tiny", "img_a_b01", "cleared", None, "pai")
    assert (cleared[1]["decision"], cleared[1]["resolved"]) == ("cleared", False)


def test_taking_the_flag_back_on_a_done_image_sends_it_back_to_in_progress(annotating, work, carie):
    draw(annotating, 1, 50, 50, 100, 100)
    annotating.decide_box("tiny", "img_a_b01", "wrong_box", None, "pai")
    work.finish("tiny", "img_a", "pai")

    annotating.decide_box("tiny", "img_a_b01", "cleared", None, "pai")

    assert work.image("tiny", "img_a")["status"] == "in_progress"


def test_a_box_that_is_not_in_the_project_is_unknown_box(annotating, store):
    before = store.copy()
    with pytest.raises(UnknownBox) as error:
        annotating.decide_box("tiny", "nope", "wrong_box", None, "pai")
    assert error.value.box_id == "nope"
    with pytest.raises(UnknownBox):
        annotating.decide_box("plain", "img_a_b00", "wrong_box", None, "pai")   # a project without boxes has none
    assert store.same_as(before)


def test_a_verdict_that_does_not_exist_is_refused_and_nothing_is_saved(annotating, store):
    before = store.copy()
    with pytest.raises(ValueError, match="decision"):
        annotating.decide_box("tiny", "img_a_b01", "maybe", None, "pai")
    assert store.same_as(before)
