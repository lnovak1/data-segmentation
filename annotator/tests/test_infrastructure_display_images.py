"""Tests for annotator.infrastructure.display_images: the pictures the iPad draws on, made from the originals.

The iPad draws on a canvas, and a canvas has a size limit, so it is not sent the original X-ray but its *display
image*: the original as a PNG, shrunk if it has to be. ``CachedDisplayImages`` makes one for each image the first
time it is asked for, and keeps it in the cache folder. These tests use real pictures in a temporary data
folder and a temporary cache, the synthetic ones of ``annotator.devdata`` and a few made on the spot.

Most tests are v1's ``test_images.py`` display tests with the same names and assertions; what changed is who
asks and how:

* the use case hands over the project and the image (an ``ImageTask``, whose size the database gave) instead of
  a ``ProjectConfig`` and an id, and gets a path back, not the path and the scale (the scale is the task's);
* the picture is kept in ``<cache>/<project_id>/<image_id>-<fingerprint>.png``, where the fingerprint names the
  original *file*: its path in the data folder, its size and its modification time (ruling R34). The numbers alone
  are not enough: a restore of the database rewinds its numbering, so an image registered after a restore can be
  given the numbers of one whose picture is still in the cache. So the picture is made again when it is missing
  **or when the original is not the same file any more**, newer or older (new:
  ``test_the_cache_is_rebuilt_when_the_original_is_newer``,
  ``test_a_reused_image_id_pointing_at_another_file_does_not_get_the_old_picture`` and the tests beside them);
* the errors are the application's: ``ImageFileMissing`` for a file that has gone (v1: ``FileNotFoundError``),
  ``UnsupportedImage`` for a picture with more than 8 bits (v1: ``ProjectError``), and ``UnreadableImage``
  for a file that is not a picture, is cut short or is too large to open (v1: the web layer turned several
  library errors into a 422 where the picture was read). A full disk is still an ``OSError``: it is not the
  picture's fault.

The adapter does not keep its own copy of the fence around paths or of the words about a bad picture: both are the
data folder's (``data_folder.py``, whose tests check the pieces one by one). Here it is checked that they are used
and that nothing of the computer leaks through them: a link that loops, a NUL character and a name that is too
long get fixed sentences with the path relative to the data folder, and a picture is refused by the display in the
very words the scan of a folder used for it.
"""

import os
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotator.application.errors import ApplicationError, ImageFileMissing, UnreadableImage, UnsupportedImage
from annotator.application.ports import DisplayImages
from annotator.devdata import make_dev_files
from annotator.domain.projects import Project
from annotator.infrastructure import display_images
from annotator.infrastructure.data_folder import LocalDataFolder
from annotator.infrastructure.display_images import CachedDisplayImages

from domain_support import NOW, tiny_task
from fakes import FakeDisplayImages
from port_support import assert_has_every_method

# The project the pictures belong to: its folder is tiny/images in the data folder (img_a.png, img_b.png, img_c.jpg).
PROJECT = Project(project_id=1, name="tiny", images_dir="tiny/images", boxes_file=None, queue_file=None,
                  queue_order=(), queue_groups={}, archived=False, created_at=NOW)


def task_of(file_name, width=300, height=200, image_id=1):
    """The image of ``file_name`` as the database knows it: the size stored when it was registered."""
    return replace(tiny_task("img_b", has_boxes=False), image_id=image_id, key=Path(file_name).stem,
                   file_name=file_name, width=width, height=height)


def read_png(path):
    """The mode, size and pixels of a PNG file. The file is closed again before this returns."""
    with Image.open(path) as picture:
        return picture.mode, picture.size, np.asarray(picture)


def is_named_for(path, image_id):
    """Whether ``path`` has the name of a display image of the image ``image_id``: ``<image_id>-<fingerprint>.png``.

    The fingerprint is 16 hexadecimal digits: a number, never a path.
    """
    return re.fullmatch(rf"{image_id}-[0-9a-f]{{16}}\.png", path.name) is not None


@pytest.fixture
def data_root(tmp_path):
    """The data folder, with the tiny dataset in ``tiny/``: images/img_a.png, img_b.png (grey), img_c.jpg (colour)."""
    root = tmp_path / "data"
    make_dev_files(root / "tiny")
    return root


@pytest.fixture
def cache(tmp_path):
    """The cache folder. It does not exist yet: the adapter makes it when it needs it."""
    return tmp_path / "cache"


@pytest.fixture
def adapter(data_root, cache):
    return CachedDisplayImages(data_root, cache)


def put(data_root, pictures, folder="custom"):
    """Save pictures in a folder of their own in the data root; return the project that owns them.

    ``pictures`` maps a file name to a PIL image, and the extension decides the format.
    """
    images = data_root / folder / "images"
    images.mkdir(parents=True)
    for file_name, picture in pictures.items():
        picture.save(images / file_name)
    return replace(PROJECT, name=folder, images_dir=f"{folder}/images")


# --------------------------------------------------------------------------- making and keeping the picture


def test_display_image_cached_with_expected_size(adapter, data_root, cache):
    task = task_of("img_a.png", image_id=7)

    path = adapter.display_png(PROJECT, task)

    assert path.parent == cache / "1" and is_named_for(path, 7)   # <cache>/<project_id>/<image_id>-<fingerprint>.png
    mode, size, pixels = read_png(path)
    assert (mode, size) == ("L", (300, 200))                       # nothing to shrink: size and pixels are kept
    with Image.open(data_root / "tiny" / "images" / "img_a.png") as source:
        assert np.array_equal(pixels, np.asarray(source))

    # It is cached: the second call returns the file it finds, and does not make it again.
    # The stand-in content shows that nothing was rewritten.
    path.write_bytes(b"cached")
    assert adapter.display_png(PROJECT, task) == path
    assert path.read_bytes() == b"cached"

    # And it is made again when it is missing.
    path.unlink()
    assert adapter.display_png(PROJECT, task) == path
    assert read_png(path)[:2] == ("L", (300, 200))
    assert [item.name for item in path.parent.iterdir()] == [path.name]      # no leftovers


def test_the_cache_is_rebuilt_when_the_original_is_newer(adapter, data_root):
    task = task_of("img_a.png")
    original = data_root / "tiny" / "images" / "img_a.png"
    path = adapter.display_png(PROJECT, task)
    assert not (read_png(path)[2] == 77).all()

    # The picture is replaced by another one (the same size), and the file is newer than the display image.
    Image.new("L", (300, 200), 77).save(original)
    later = path.stat().st_mtime_ns + 10 * 10 ** 9
    os.utime(original, ns=(later, later))

    # (Another file, so another fingerprint, so another name: the path of the picture is asked for again.)
    rebuilt = adapter.display_png(PROJECT, task)
    assert (read_png(rebuilt)[2] == 77).all()                       # the new picture, not the old one


def test_the_cache_is_kept_while_the_original_is_the_same_file(adapter, data_root):
    # The name of the display image says which file it was made from (its path, size and modification time), so a
    # file with that name is current, and the time of the display image itself does not matter: here it is made
    # older than the original, which the rule before ruling R34 ("made again when the original is newer") did not let
    # stand.
    task = task_of("img_a.png")
    original = data_root / "tiny" / "images" / "img_a.png"
    path = adapter.display_png(PROJECT, task)
    path.write_bytes(b"cached")                       # a stand-in: if it were made again, it would be a picture
    earlier = original.stat().st_mtime_ns - 3600 * 10 ** 9
    os.utime(path, ns=(earlier, earlier))

    assert adapter.display_png(PROJECT, task) == path
    assert path.read_bytes() == b"cached"


def test_a_reused_image_id_pointing_at_another_file_does_not_get_the_old_picture(adapter, data_root):
    # A restore rewinds the numbering of the database (test_infrastructure_pg_backup.py shows it), and the cache is in a
    # volume of its own that a restore leaves alone. So an image registered after a restore can get the numbers of one
    # whose display image is still in the cache: here project 1, image 7, first the file A, then another file B, older
    # than A's display image. Matched by the numbers and the times, B would be shown A's picture, and the expert would
    # draw on the X-ray of another patient.
    a_picture = adapter.display_png(PROJECT, task_of("img_a.png", image_id=7))
    project = put(data_root, {"other.png": Image.new("L", (300, 200), 77)})       # B: another name, other pixels...
    other = data_root / "custom" / "images" / "other.png"
    older = a_picture.stat().st_mtime_ns - 10 * 10 ** 9                            # ...and older than A's picture
    os.utime(other, ns=(older, older))
    assert project.project_id == PROJECT.project_id

    b_picture = adapter.display_png(project, task_of("other.png", image_id=7))

    assert (read_png(b_picture)[2] == 77).all()                                     # B's pixels, not A's
    assert b_picture != a_picture and b_picture.parent == a_picture.parent


def test_an_original_replaced_by_an_older_file_is_made_again(adapter, data_root):
    # A copy that keeps the time of the file it copies (cp -p, rsync -a, a backup put back) can put an older file where
    # the original was. The file is another one, so its picture is made again, although it is not newer. The picture of
    # the file that was there before is left in the cache (it is only a cache; see the module docstring of the adapter).
    task = task_of("img_a.png")
    original = data_root / "tiny" / "images" / "img_a.png"
    first = adapter.display_png(PROJECT, task)
    Image.new("L", (300, 200), 77).save(original)
    older = original.stat().st_mtime_ns - 3600 * 10 ** 9
    os.utime(original, ns=(older, older))

    second = adapter.display_png(PROJECT, task)

    assert (read_png(second)[2] == 77).all()
    assert sorted(item.name for item in first.parent.iterdir()) == sorted([first.name, second.name])


def test_the_name_of_a_display_image_holds_no_path_of_this_computer(adapter, data_root, tmp_path):
    # The fingerprint is made from the file's path *relative to the data folder*, its size and its time, and it is
    # hashed: the name has the image's number and 16 hexadecimal digits, and nothing of where the data folder is.
    path = adapter.display_png(PROJECT, task_of("img_a.png", image_id=7))

    assert is_named_for(path, 7)
    assert str(tmp_path) not in path.name and "img_a" not in path.name

    # So the same data folder in another place (its files copied with their times) gives the very same name: the
    # place of the folder on this computer is not even part of what is hashed.
    moved = tmp_path / "moved" / "data"
    shutil.copytree(data_root, moved)                              # copy2: the modification times are kept
    elsewhere = CachedDisplayImages(moved, tmp_path / "another-cache")
    assert elsewhere.display_png(PROJECT, task_of("img_a.png", image_id=7)).name == path.name


def test_the_cache_folder_is_made_when_it_is_missing_and_each_project_and_image_has_its_own_file(
        adapter, data_root, cache):
    assert not cache.exists()
    one = adapter.display_png(PROJECT, task_of("img_a.png", image_id=1))
    two = adapter.display_png(PROJECT, task_of("img_b.png", image_id=2))
    elsewhere = adapter.display_png(replace(PROJECT, project_id=2), task_of("img_a.png", image_id=1))

    assert len({one, two, elsewhere}) == 3
    assert (one.parent, two.parent, elsewhere.parent) == (cache / "1", cache / "1", cache / "2")


def test_a_failed_write_leaves_no_half_written_file(adapter, cache, monkeypatch):
    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(display_images.os, "replace", fail)             # the last step: renaming into place
    with pytest.raises(OSError, match="disk full") as error:
        adapter.display_png(PROJECT, task_of("img_a.png"))

    assert not isinstance(error.value, ApplicationError)                # a full disk is not the picture's fault
    # Neither the picture nor the temporary file it was written to.
    assert list((cache / "1").iterdir()) == []


# --------------------------------------------------------------------------- what the picture looks like


def test_a_jpeg_is_shown_as_a_png_with_the_same_pixels(adapter, data_root):
    path = adapter.display_png(PROJECT, task_of("img_c.jpg", image_id=3))

    assert is_named_for(path, 3)                       # a .png, whatever the original was
    mode, size, pixels = read_png(path)
    assert (mode, size) == ("RGB", (300, 200))
    with Image.open(data_root / "tiny" / "images" / "img_c.jpg") as source:
        assert np.array_equal(pixels, np.asarray(source.convert("RGB")))


def test_display_image_mode(adapter, data_root):
    grey = (np.arange(30 * 40) % 251).astype(np.uint8).reshape(30, 40)
    grey_rgb = np.stack([grey, grey, grey], axis=-1)
    colour = np.stack([grey, 255 - grey, grey // 2], axis=-1)
    opaque = np.full((30, 40, 1), 255, dtype=np.uint8)

    pictures = {"l": grey, "rgb_grey": grey_rgb, "rgb_colour": colour,
                "rgba_grey": np.concatenate([grey_rgb, opaque], axis=-1),
                "rgba_colour": np.concatenate([colour, opaque], axis=-1)}
    expected = {
        "l": ("L", grey),
        "rgb_grey": ("L", grey),                   # R = G = B everywhere: one channel is enough
        "rgb_colour": ("RGB", colour),
        "rgba_grey": ("RGB", grey_rgb),            # only L and RGB sources can become L; no alpha
        "rgba_colour": ("RGB", colour),            # no transparency in the display image
    }
    # A grey RGB picture with a single value off by one, in each of the three channels in turn,
    # is not grey: the colour stays.
    for channel, name in enumerate("rgb"):
        almost_grey = grey_rgb.copy()
        almost_grey[5, 7, channel] += 1
        pictures[f"almost_grey_{name}"] = almost_grey
        expected[f"almost_grey_{name}"] = ("RGB", almost_grey)

    project = put(data_root, {f"{key}.png": Image.fromarray(pixels) for key, pixels in pictures.items()})
    for number, (key, (mode, pixels)) in enumerate(expected.items(), start=1):
        shown_mode, size, shown = read_png(adapter.display_png(project, task_of(f"{key}.png", 40, 30, number)))
        assert (shown_mode, size) == (mode, (40, 30)), key
        assert np.array_equal(shown, pixels), key


def test_other_kinds_of_picture_become_grey_or_colour_pictures_too(adapter, data_root):
    palette = Image.new("P", (40, 30), 3)
    palette.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255] + [0] * 756)         # a picture with a palette
    project = put(data_root, {"one_bit.png": Image.new("1", (40, 30), 1), "palette.png": palette,
                              "grey_alpha.png": Image.new("LA", (40, 30), (100, 255))})
    for number, key in enumerate(("one_bit", "palette", "grey_alpha"), start=1):
        mode, size, _ = read_png(adapter.display_png(project, task_of(f"{key}.png", 40, 30, number)))
        assert (mode, size) == ("RGB", (40, 30)), key              # a picture that is not L or RGB is made RGB


def test_big_pictures_are_shrunk_to_the_display_limits(adapter, data_root):
    big = np.full((4000, 5000), 50, dtype=np.uint8)
    big[:, 2500:] = 200                               # dark left half, light right half
    big[3000:, ::2] = 64                              # the bottom quarter: a fine pattern,
    big[3000:, 1::2] = 192                            # columns that alternate 64 and 192
    project = put(data_root, {"big.png": Image.fromarray(big)})

    path = adapter.display_png(project, task_of("big.png", 5000, 4000))

    mode, size, pixels = read_png(path)
    assert (mode, size) == ("L", (4096, 3276))        # 4000 * 0.8192 = 3276.8, rounded down
    assert pixels[100, 100] == 50 and pixels[100, 4000] == 200
    assert pixels[1000, 2040] == 50 and pixels[1000, 2056] == 200   # the edge is where it was

    # Shrinking averages neighbouring pixels, so the fine pattern fades to an even grey (spread
    # of about 14 around 128). A shrink that only picked some of the pixels would keep the full
    # contrast of 64 and show stripes that are not in the picture.
    assert pixels[2600:3200, 100:3900].std() < 32


def test_the_display_image_has_the_size_the_database_says_so_that_masks_and_picture_agree(adapter):
    # The masks are placed with the scale that follows the stored size, so the picture the expert draws on must
    # have the size that follows it too, whatever the file says now.
    path = adapter.display_png(PROJECT, task_of("img_a.png", 150, 100))
    assert read_png(path)[1] == (150, 100)


def test_exif_orientation_is_ignored(adapter, data_root):
    # A JPEG can carry a tag that says "turn me by 90 degrees", and browsers obey it. Masks are
    # drawn on the pixels as stored, so the tag must not be applied to the display image.
    exif = Image.Exif()
    exif[0x0112] = 6                                  # the "orientation" tag: rotate by 90
    project = put(data_root, {})
    sideways = np.zeros((30, 60, 3), dtype=np.uint8)
    sideways[:, :30] = (200, 0, 0)                    # red on the left, blue on the right: a turn would be seen
    sideways[:, 30:] = (0, 0, 200)
    Image.fromarray(sideways).save(data_root / "custom" / "images" / "turned.jpg", exif=exif, quality=95)

    path = adapter.display_png(project, task_of("turned.jpg", 60, 30))

    _, size, pixels = read_png(path)
    assert size == (60, 30)
    assert pixels[15, 5, 0] > 150 and pixels[15, 5, 2] < 80          # the left is still red...
    assert pixels[15, 55, 2] > 150 and pixels[15, 55, 0] < 80        # ...and the right still blue


# --------------------------------------------------------------------------- pictures that cannot be shown


def test_a_picture_with_more_than_8_bits_is_refused_not_shown_wrong(adapter, data_root, cache):
    # Pillow would turn such a picture into an almost white one without a word.
    sixteen_bit = (np.arange(30 * 40, dtype=np.uint16) * 50).reshape(30, 40)
    project = put(data_root, {"deep.png": Image.fromarray(sixteen_bit)})

    with pytest.raises(UnsupportedImage, match="8-bit") as error:
        adapter.display_png(project, task_of("deep.png", 40, 30))

    assert "custom/images/deep.png" in str(error.value)
    assert not cache.exists() or list(cache.rglob("*.png")) == []


@pytest.mark.parametrize("mode, values", [("I", np.arange(30 * 40, dtype=np.int32)),
                                          ("F", np.arange(30 * 40, dtype=np.float32))])
def test_pictures_with_32_bits_are_refused_too(adapter, data_root, mode, values):
    # (a TIFF that is called .png: the format is found by looking inside the file, as the scan of a folder does)
    project = put(data_root, {})
    picture = Image.fromarray(values.reshape(30, 40))             # int32 gives mode I, float32 gives mode F
    assert picture.mode == mode
    picture.save(data_root / "custom" / "images" / "deep.png", format="TIFF")

    with pytest.raises(UnsupportedImage, match="8-bit"):
        adapter.display_png(project, task_of("deep.png", 40, 30))


def test_a_registered_image_whose_file_has_gone_is_a_file_error(adapter, data_root):
    (data_root / "tiny" / "images" / "img_a.png").unlink()

    with pytest.raises(ImageFileMissing, match="img_a.png") as error:
        adapter.display_png(PROJECT, task_of("img_a.png"))

    assert error.value.path == "tiny/images/img_a.png"                  # relative to the data folder, never absolute


def test_a_file_that_has_gone_is_missing_even_when_a_display_image_was_made_before(adapter, data_root):
    adapter.display_png(PROJECT, task_of("img_a.png"))
    (data_root / "tiny" / "images" / "img_a.png").unlink()

    with pytest.raises(ImageFileMissing):
        adapter.display_png(PROJECT, task_of("img_a.png"))


def test_a_folder_that_has_gone_means_the_files_in_it_have_gone(adapter, data_root):
    project = replace(PROJECT, images_dir="tiny/nowhere")
    with pytest.raises(ImageFileMissing, match="tiny/nowhere/img_a.png"):
        adapter.display_png(project, task_of("img_a.png"))


def test_a_file_that_is_not_a_picture_is_unreadable_image(adapter, data_root, cache):
    project = put(data_root, {})
    (data_root / "custom" / "images" / "notes.png").write_bytes(b"this is text, not a picture")

    with pytest.raises(UnreadableImage, match="custom/images/notes.png"):
        adapter.display_png(project, task_of("notes.png"))

    assert not cache.exists() or list(cache.rglob("*.png")) == []


def test_a_picture_that_was_cut_short_is_unreadable_image_and_leaves_nothing_behind(adapter, data_root, cache):
    noise = np.random.default_rng(1).integers(0, 255, (200, 300), dtype=np.uint8)       # a PNG that does not shrink
    project = put(data_root, {"cut.png": Image.fromarray(noise)})
    file = data_root / "custom" / "images" / "cut.png"
    whole = file.read_bytes()
    file.write_bytes(whole[: len(whole) // 2])                 # the header is there, the pixels are not

    with pytest.raises(UnreadableImage, match="custom/images/cut.png"):
        adapter.display_png(project, task_of("cut.png"))

    assert not any(item.is_file() for item in cache.rglob("*"))        # no picture, and no temporary file


def test_a_picture_too_large_to_open_safely_is_unreadable_image(adapter, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)      # a bomb limit that a 300 x 200 picture is far over
    with pytest.raises(UnreadableImage, match="too large"):
        adapter.display_png(PROJECT, task_of("img_a.png"))


def test_the_errors_never_show_the_path_of_this_computer(adapter, data_root, tmp_path, monkeypatch):
    project = put(data_root, {"deep.png": Image.fromarray(np.zeros((30, 40), dtype=np.uint16))})
    (data_root / "custom" / "images" / "notes.png").write_bytes(b"text")
    (data_root / "tiny" / "images" / "img_a.png").unlink()
    (data_root / "tiny" / "images" / "loop.png").symlink_to("loop.png")        # a link to itself: Python says where
    (data_root / "tiny" / "loopdir").symlink_to("loopdir")                    # a folder that is a link to itself
    looping_folder = replace(PROJECT, images_dir="tiny/loopdir")
    errors = []
    for shown_project, file_name in ((project, "deep.png"), (project, "notes.png"), (PROJECT, "img_a.png"),
                                     (PROJECT, "loop.png"), (looping_folder, "img_a.png"),
                                     (PROJECT, "a\x00b.png"), (PROJECT, "x" * 400 + ".png")):
        with pytest.raises(ApplicationError) as error:
            adapter.display_png(shown_project, task_of(file_name, 40, 30))
        errors.append(str(error.value))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(ApplicationError) as error:
        adapter.display_png(PROJECT, task_of("img_b.png"))
    errors.append(str(error.value))

    assert all(str(tmp_path) not in message for message in errors), errors


@pytest.mark.parametrize("how, error_class", [
    ("a file that is a link to itself", ImageFileMissing),
    ("a folder that is a link to itself", ImageFileMissing),
    ("a name with a NUL character in it", ImageFileMissing),
    ("a name that is too long", UnreadableImage),
])
def test_a_path_that_cannot_be_followed_is_a_missing_file_and_a_name_that_is_too_long_is_unreadable(
        adapter, data_root, tmp_path, how, error_class):
    # A link that loops makes Python raise a RuntimeError whose text repeats the absolute path, and a NUL makes it
    # raise a ValueError: neither is quoted. The file cannot be reached, so there is no picture to show. A name that
    # is too long is another matter: the system answers, and what it says ("File name too long") is quoted.
    (data_root / "tiny" / "images" / "loop.png").symlink_to("loop.png")
    (data_root / "tiny" / "loopdir").symlink_to("loopdir")
    project, file_name = {
        "a file that is a link to itself": (PROJECT, "loop.png"),
        "a folder that is a link to itself": (replace(PROJECT, images_dir="tiny/loopdir"), "img_a.png"),
        "a name with a NUL character in it": (PROJECT, "a\x00b.png"),
        "a name that is too long": (PROJECT, "x" * 400 + ".png"),
    }[how]
    shown = f"{project.images_dir}/{file_name}"

    with pytest.raises(error_class) as error:
        adapter.display_png(project, task_of(file_name))

    message = str(error.value)
    if error_class is ImageFileMissing:
        assert error.value.path == shown                                    # relative to the data folder
        assert message == f"the image file {shown!r} is not there any more"
    else:
        assert message.startswith(f"{shown}: ") and "too long" in message
    assert str(tmp_path) not in message


@pytest.mark.parametrize("kind", ["more than 8 bits", "not a picture", "too large to open"])
def test_the_scan_of_a_folder_and_the_display_refuse_a_picture_in_the_same_words(adapter, data_root, monkeypatch, kind):
    # One place says what is wrong with a picture (infrastructure/data_folder.py), so the line the admin read
    # when the folder was scanned is the very sentence the expert is given when the picture is asked for.
    project = put(data_root, {})
    bad = data_root / "custom" / "images" / "bad.png"
    if kind == "more than 8 bits":
        Image.fromarray(np.zeros((30, 40), dtype=np.uint16)).save(bad)
    elif kind == "not a picture":
        bad.write_bytes(b"this is text")
    else:
        Image.new("L", (40, 30)).save(bad)
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    (line,) = LocalDataFolder(data_root).scan_images("custom/images").problems

    with pytest.raises(ApplicationError) as error:
        adapter.display_png(project, task_of("bad.png", 40, 30))

    assert str(error.value) == line


def test_a_link_that_leads_out_of_the_data_folder_is_not_followed(adapter, data_root, tmp_path):
    outside = tmp_path / "outside.png"
    Image.new("L", (300, 200), 9).save(outside)
    (data_root / "tiny" / "images" / "evil.png").symlink_to(outside)

    with pytest.raises(ImageFileMissing, match="evil.png"):
        adapter.display_png(PROJECT, task_of("evil.png"))


def test_a_folder_that_the_text_fence_refuses_is_not_served_even_when_it_exists(adapter, data_root):
    # The first fence looks at the written path (check_data_path): no hidden part, no "..". A project is not made
    # with such a folder, but the adapter does not rely on that, and a folder that is inside the root and hidden is
    # something only this fence refuses (the one that follows links would let it through).
    make_dev_files(data_root / ".hidden")
    for images_dir in (".hidden/images", "tiny/../tiny/images", "tiny//images"):
        with pytest.raises(ImageFileMissing, match="img_a.png"):
            adapter.display_png(replace(PROJECT, images_dir=images_dir), task_of("img_a.png"))


def test_a_link_inside_the_data_folder_is_fine(adapter, data_root):
    (data_root / "tiny" / "images" / "same.png").symlink_to(data_root / "tiny" / "images" / "img_a.png")
    assert read_png(adapter.display_png(PROJECT, task_of("same.png")))[1] == (300, 200)


# --------------------------------------------------------------------------- the port


def test_the_adapter_has_every_method_of_its_port():
    assert_has_every_method(DisplayImages, CachedDisplayImages)


def test_the_fake_display_images_give_a_path_of_the_layout_the_real_ones_use(adapter, cache):
    # The same folder and the same kind of name. The fake has no file to take a fingerprint from, so its fingerprint is
    # a fixed stand-in (FakeDisplayImages.FINGERPRINT): only that part of the name differs.
    fake = FakeDisplayImages(cache)
    task = task_of("img_a.png", image_id=7)

    faked, real = fake.display_png(PROJECT, task), adapter.display_png(PROJECT, task)

    assert faked.parent == real.parent == cache / "1"
    assert is_named_for(faked, 7) and is_named_for(real, 7)
    assert faked.name == f"7-{FakeDisplayImages.FINGERPRINT}.png"
