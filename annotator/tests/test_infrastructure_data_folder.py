"""Tests for annotator.infrastructure.data_folder: the data root on the disk, read through a fence.

``LocalDataFolder`` is the adapter of the ``DataFolder`` port. It lists the folders and JSON files a
person can pick from, reads the keys and sizes of the images in a folder, reads a JSON file, and
says whether a folder can be used. Everything it is asked about is a path relative to the data root
(``tiny/images``), and the first group of tests is about the fence around it: a path that leads out of
the root is refused, however it is written.

The scanning tests carry over what v1 checked of its image folder (``test_images.py``):

* ``sync_looks_only_at_image_files``: only ``.png``, ``.jpg`` and ``.jpeg`` count, in any case; hidden
  files, folders with an image's name and subfolders do not;
* ``the_id_is_the_file_name_without_its_last_extension``;
* ``two_files_with_the_same_name_apart_from_the_extension_are_refused``: now a line of the scan's
  problems, and the creation of the project is refused later, by the use case;
* ``a_picture_with_more_than_8_bits_is_refused_not_shown_wrong``: now noticed at the scan.

The data is made the way the program's tests always make it: ``annotator.devdata.make_dev_files``
writes the tiny dataset (three 300 x 200 pictures, ``boxes.json`` and ``splits.json``) in a folder of
``tmp_path``. The data root of each test is ``tmp_path / "data"``.

The module also holds the pieces that the display images share with this adapter (``resolve_inside``,
``more_than_8_bits``, ``picture_problem``, ``why``): they are written once, here, because this is where the
fence and the rules of the scan are, and ``display_images.py`` imports them so that the two cannot say
different things. Their tests are in the group before the last test, and one thing is pinned all along: no
message that leaves the adapter shows the absolute path of this computer.

The last test drives the project use cases (``ProjectSetup``) over this adapter and real files, with
the fake store: the use cases are tested against a fake data folder everywhere else, and this is where
the fake and the real folder are shown to agree on what the use cases can tell.
"""

import json

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from annotator.application.errors import ProjectProblems
from annotator.application.ports import DataFolder, FolderScan, ImageFile
from annotator.application.projects import ProjectRequest, ProjectSetup
from annotator.devdata import make_dev_files
from annotator.domain.errors import InvalidPath
from annotator.infrastructure.data_folder import (
    PICTURE_ERRORS,
    LocalDataFolder,
    more_than_8_bits,
    picture_problem,
    resolve_inside,
    why,
)

from fakes import FakeQueries, FakeUnitOfWork, clock, store, tiny_data_folder  # noqa: F401  (clock, store: fixtures)
from persistence_support import TINY_QUEUE_ORDER
from port_support import assert_has_every_method


@pytest.fixture
def root(tmp_path):
    """The data root of the test: an empty folder."""
    root = tmp_path / "data"
    root.mkdir()
    return root


@pytest.fixture
def folder(root):
    """The adapter under test, over that root."""
    return LocalDataFolder(root)


def tiny(root, name="tiny"):
    """Write the tiny dataset to ``<root>/<name>``: ``images/`` with three pictures and two JSON files."""
    return make_dev_files(root / name)


def grey(path, size=(40, 30)):
    """Write a small grey picture; the format is chosen by the extension of ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size).save(path)


# --------------------------------------------------------------------------- the listing


def test_listing_shows_image_folders_and_json_files_three_levels_deep(root, folder):
    tiny(root)                                          # tiny/images (3 pictures), tiny/boxes.json, tiny/splits.json
    make_dev_files(root / "plain", with_boxes=False)    # plain/images (3 pictures)
    (root / "top.json").write_text("{}")                # level 1
    grey(root / "a" / "b" / "c" / "x.png")              # a/b/c is level 3: the deepest that is listed
    (root / "a" / "b" / "list.json").write_text("[]")   # a JSON file at level 3
    grey(root / "a" / "b" / "c" / "d" / "y.png")        # a/b/c/d is level 4: too deep
    (root / "a" / "b" / "c" / "inside.json").write_text("{}")   # a file at level 4: too deep
    (root / "notes.txt").write_text("not json, not a picture")

    assert folder.listing() == {
        # only folders that directly hold pictures, with how many; the folders around them are not listed
        "folders": [{"path": "a/b/c", "images": 1},
                    {"path": "plain/images", "images": 3},
                    {"path": "tiny/images", "images": 3}],
        "json_files": ["a/b/list.json", "tiny/boxes.json", "tiny/splits.json", "top.json"],
    }


def test_the_listing_is_sorted_by_path_as_text(root, folder):
    # Sorting a depth-first walk would put "a/x" before "a-b", since "/" sorts after "-". The listing
    # is sorted as text, which is what a person scanning a dropdown expects.
    grey(root / "a" / "x" / "1.png")
    grey(root / "a-b" / "1.png")
    (root / "a" / "z.json").write_text("{}")
    (root / "a-b" / "z.json").write_text("{}")
    assert folder.listing() == {"folders": [{"path": "a-b", "images": 1}, {"path": "a/x", "images": 1}],
                                "json_files": ["a-b/z.json", "a/z.json"]}


def test_hidden_entries_are_skipped(root, folder):
    tiny(root)
    grey(root / ".trash" / "images" / "1.png")             # a hidden folder, and everything in it
    (root / ".trash" / "boxes.json").write_text("{}")
    grey(root / "tiny" / ".cache" / "1.png")                # a hidden folder in a visible one
    (root / ".secrets.json").write_text("{}")               # a hidden file
    (root / "tiny" / "images" / "._img_a.png").write_bytes(b"")   # macOS leaves these beside a picture
    (root / "tiny" / "images" / ".DS_Store").write_bytes(b"")
    assert folder.listing() == {"folders": [{"path": "tiny/images", "images": 3}],
                                "json_files": ["tiny/boxes.json", "tiny/splits.json"]}


def test_the_listing_counts_what_a_scan_would_take_as_images(root, folder):
    images = root / "x" / "images"
    for name in ("a.png", "B.JPG", "c.jpeg"):
        grey(images / name)
    for name in ("notes.txt", "scan.tif", "d.gif"):
        (images / name).write_bytes(b"")
    (images / "folder.png").mkdir()                        # a folder with a picture's name
    assert folder.listing()["folders"] == [{"path": "x/images", "images": 3}]


def test_the_listing_does_not_follow_a_link_out_of_the_root(tmp_path, root, folder):
    tiny(tmp_path, "outside")                              # a dataset beside the root, not in it
    (root / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    tiny(root)
    assert folder.listing() == {"folders": [{"path": "tiny/images", "images": 3}],
                                "json_files": ["tiny/boxes.json", "tiny/splits.json"]}


def test_a_link_that_stays_inside_the_root_is_followed(root, folder):
    tiny(root)
    (root / "alias").symlink_to(root / "tiny", target_is_directory=True)
    assert [f["path"] for f in folder.listing()["folders"]] == ["alias/images", "tiny/images"]
    assert folder.scan_images("alias/images").images[0].key == "img_a"


def test_a_root_that_is_not_there_has_nothing_to_list(tmp_path):
    missing = LocalDataFolder(tmp_path / "nowhere")
    assert missing.listing() == {"folders": [], "json_files": []}
    with pytest.raises(InvalidPath):
        missing.scan_images("tiny/images")


# --------------------------------------------------------------------------- scanning a folder


def test_scan_reads_keys_names_and_sizes(root, folder):
    tiny(root)
    assert folder.scan_images("tiny/images") == FolderScan(
        images=[ImageFile("img_a", "img_a.png", 300, 200),
                ImageFile("img_b", "img_b.png", 300, 200),
                ImageFile("img_c", "img_c.jpg", 300, 200)],     # a JPEG too, and a colour one
        problems=[])
    # A leading "./" is only a way of writing the same path.
    assert folder.scan_images("./tiny/images") == folder.scan_images("tiny/images")


def test_the_key_is_the_file_name_without_its_last_extension(root, folder):
    images = root / "x" / "images"
    grey(images / "scan.v2.png", (40, 30))                  # a dot inside the name
    Image.new("RGB", (60, 30)).save(images / "Radiografia 01.jpeg")    # a space
    grey(images / "UPPER.JPG", (50, 30))                    # a capital extension
    assert [(i.key, i.file_name, i.width, i.height) for i in folder.scan_images("x/images").images] == [
        # sorted by key as text, the codes of the characters: capitals before lower case
        ("Radiografia 01", "Radiografia 01.jpeg", 60, 30),
        ("UPPER", "UPPER.JPG", 50, 30),
        ("scan.v2", "scan.v2.png", 40, 30),
    ]


def test_extensions_count_in_any_case(root, folder):
    images = root / "x" / "images"
    for name in ("a.PNG", "b.Jpg", "c.JPEG", "d.png"):
        grey(images / name)
    for name in ("e.gif", "f.tif", "g.bmp", "notes.txt", "png"):    # not pictures for the program
        (images / name).write_bytes(b"")
    assert [i.file_name for i in folder.scan_images("x/images").images] == ["a.PNG", "b.Jpg", "c.JPEG", "d.png"]


def test_subfolders_are_not_searched(root, folder):
    tiny(root)
    images = root / "tiny" / "images"
    grey(images / "sub" / "inner.png")                      # inside a subfolder: not searched
    (images / "folder.png").mkdir()                         # a folder with a picture's name: not a picture
    for hidden in (".hidden.png", "._img_a.png", ".DS_Store"):
        (images / hidden).write_bytes(b"")                  # hidden files: skipped, not even looked at
    scan = folder.scan_images("tiny/images")
    assert [i.key for i in scan.images] == ["img_a", "img_b", "img_c"]
    assert scan.problems == []


def test_two_files_with_the_same_key_are_a_problem(root, folder):
    tiny(root)
    images = root / "tiny" / "images"
    grey(images / "img_a.jpg")                              # img_a.png is there already
    grey(images / "img_a.jpeg")                             # (not a case-only difference: macOS would see one file)
    scan = folder.scan_images("tiny/images")
    # None of the files can be chosen for the key, so none is offered; the others are not affected.
    assert [i.key for i in scan.images] == ["img_b", "img_c"]
    assert len(scan.problems) == 1
    assert scan.problems[0].startswith("tiny/images:")
    assert "img_a.jpeg and img_a.jpg and img_a.png" in scan.problems[0]
    assert "same image" in scan.problems[0]


def test_a_file_that_is_not_a_picture_is_a_problem(root, folder):
    tiny(root)
    images = root / "tiny" / "images"
    (images / "broken.png").write_text("this is not a picture")
    (images / "empty.jpg").write_bytes(b"")
    scan = folder.scan_images("tiny/images")
    assert [i.key for i in scan.images] == ["img_a", "img_b", "img_c"]       # the rest is still offered
    assert len(scan.problems) == 2
    # One line for each file, in the order of the keys, and each starts with the file it is about.
    assert scan.problems[0].startswith("tiny/images/broken.png:")
    assert scan.problems[1].startswith("tiny/images/empty.jpg:")
    assert all("picture" in line for line in scan.problems)
    assert str(root) not in "".join(scan.problems)          # the lines are for the admin: no absolute paths


def test_a_16_bit_picture_is_a_problem(root, folder):
    tiny(root)
    sixteen_bit = (np.arange(30 * 40, dtype=np.uint16) * 50).reshape(30, 40)
    Image.fromarray(sixteen_bit).save(root / "tiny" / "images" / "deep.png")
    scan = folder.scan_images("tiny/images")
    assert [i.key for i in scan.images] == ["img_a", "img_b", "img_c"]
    assert len(scan.problems) == 1
    assert scan.problems[0].startswith("tiny/images/deep.png:")
    assert "16 bits" in scan.problems[0] and "8-bit" in scan.problems[0]


def test_a_picture_too_large_to_open_safely_is_a_problem(root, folder, monkeypatch):
    tiny(root)
    # Pillow refuses a picture of more than twice MAX_IMAGE_PIXELS (a PNG a few kilobytes long can claim to
    # be gigabytes); the real limit is made small here so that a small picture can show it.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    scan = folder.scan_images("tiny/images")
    assert scan.images == []
    assert len(scan.problems) == 3 and all("too large" in line for line in scan.problems)


def test_a_picture_that_is_a_link_to_outside_the_root_is_a_problem(tmp_path, root, folder):
    tiny(root)
    grey(tmp_path / "elsewhere" / "secret.png")
    (root / "tiny" / "images" / "secret.png").symlink_to(tmp_path / "elsewhere" / "secret.png")
    scan = folder.scan_images("tiny/images")
    assert [i.key for i in scan.images] == ["img_a", "img_b", "img_c"]
    assert len(scan.problems) == 1
    assert scan.problems[0].startswith("tiny/images/secret.png:") and "outside" in scan.problems[0]


def test_a_picture_that_is_a_link_to_itself_is_not_a_file_and_is_left_alone(root, folder):
    # Like a link to nothing: it is no file, so it is no picture, and it is no problem either. The scan does not
    # stumble on it and says nothing about it (so there is no line that could show a path of this computer).
    tiny(root)
    (root / "tiny" / "images" / "loop.png").symlink_to("loop.png")
    scan = folder.scan_images("tiny/images")
    assert [i.key for i in scan.images] == ["img_a", "img_b", "img_c"] and scan.problems == []


def test_an_empty_folder_has_no_images_and_no_problems(root, folder):
    (root / "empty").mkdir()
    assert folder.scan_images("empty") == FolderScan(images=[], problems=[])


# --------------------------------------------------------------------------- the fence around paths


@pytest.mark.parametrize("how", ["dotdot", "absolute", "link"])
def test_paths_outside_the_root_are_refused(tmp_path, root, folder, how):
    # A dataset that lies beside the root, not in it.
    outside = tiny(tmp_path, "outside")
    (root / "link").symlink_to(outside, target_is_directory=True)
    images, boxes = {
        "dotdot": ("../outside/images", "../outside/boxes.json"),
        "absolute": (str(outside / "images"), str(outside / "boxes.json")),
        "link": ("link/images", "link/boxes.json"),             # a link inside the root that leads out of it
    }[how]

    with pytest.raises(InvalidPath):
        folder.scan_images(images)
    with pytest.raises(InvalidPath):
        folder.read_json(boxes)
    # folder_problem does not raise: it says what is wrong, in words.
    assert "not a path inside the data folder" in folder.folder_problem(images)


@pytest.mark.parametrize("path", [".hidden/images", "tiny/./images", "tiny//images", "tiny/images/", "",
                                  "tiny\\images"])
def test_a_path_that_is_not_plainly_written_is_refused(root, folder, path):
    tiny(root)
    with pytest.raises(InvalidPath):
        folder.scan_images(path)
    with pytest.raises(InvalidPath):
        folder.read_json(path)
    assert folder.folder_problem(path)          # a sentence, not None


def test_a_path_the_system_cannot_follow_is_refused_and_does_not_crash(root, folder):
    # Each of these makes the operating system, or Python, raise something other than "no such file":
    # a link that loops (RuntimeError), a NUL character in the name (ValueError), a name too long (OSError).
    (root / "loop_a").symlink_to("loop_b")
    (root / "loop_b").symlink_to("loop_a")
    for path in ("loop_a", "loop_a/images", "tiny/ima\x00ges", "x" * 5000):
        with pytest.raises(InvalidPath) as scanning:
            folder.scan_images(path)
        with pytest.raises(InvalidPath) as reading:
            folder.read_json(path)
        problem = folder.folder_problem(path)
        assert problem
        # These words go to the admin. Python's own for a link that loops ("Symlink loop from '/Users/...'") repeat
        # the path of this computer, so they are never quoted.
        assert str(root) not in "".join((str(scanning.value), str(reading.value), problem))


def test_a_link_that_leads_out_and_back_in_is_judged_by_where_it_ends(tmp_path, root, folder):
    # The link goes through a place outside the root but ends inside it: what counts is the resolved path.
    tiny(root)
    (tmp_path / "bounce").symlink_to(root / "tiny", target_is_directory=True)
    (root / "back").symlink_to(tmp_path / "bounce", target_is_directory=True)
    assert folder.scan_images("back/images").images[0].key == "img_a"


def test_a_path_that_is_not_a_folder_or_not_there_is_refused(root, folder):
    tiny(root)
    with pytest.raises(InvalidPath, match="tiny/nowhere"):
        folder.scan_images("tiny/nowhere")
    with pytest.raises(InvalidPath, match="not a folder"):
        folder.scan_images("tiny/boxes.json")                  # a file
    with pytest.raises(InvalidPath, match="not a file"):
        folder.read_json("tiny/images")                        # a folder
    with pytest.raises(InvalidPath, match="tiny/nowhere.json"):
        folder.read_json("tiny/nowhere.json")
    assert "tiny/nowhere" in folder.folder_problem("tiny/nowhere")
    assert "not a folder" in folder.folder_problem("tiny/boxes.json")


def test_folder_problem_is_none_when_the_folder_can_be_read(root, folder):
    tiny(root)
    (root / "empty").mkdir()
    assert folder.folder_problem("tiny/images") is None
    assert folder.folder_problem("empty") is None              # a folder with nothing in it can be read


def test_folder_problem_names_an_unreadable_folder(root, folder, unreadable):
    tiny(root)
    unreadable(root / "tiny" / "images")
    problem = folder.folder_problem("tiny/images")
    assert "tiny/images" in problem and "Permission denied" in problem
    assert str(root) not in problem
    with pytest.raises(InvalidPath, match="Permission denied"):     # and a scan of it is refused the same way
        folder.scan_images("tiny/images")


# --------------------------------------------------------------------------- reading a JSON file


def test_read_json_gives_the_parsed_file_in_its_order(root, folder):
    tiny(root)
    splits = folder.read_json("tiny/splits.json")
    assert splits == {"test_expert_priority": ["img_c"], "test": ["img_c", "img_a"], "train": ["img_b"]}
    assert list(splits) == ["test_expert_priority", "test", "train"]          # the order of the file
    assert folder.read_json("tiny/boxes.json")["img_a"][0] == {
        "box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100}


@pytest.mark.parametrize("content", [b"{not json", b"", b"\xff\xfe\x00 not utf-8", b"[" * 100_000])
def test_a_json_file_that_cannot_be_read_is_a_value_error_that_names_it(root, folder, content):
    (root / "x").mkdir()
    (root / "x" / "boxes.json").write_bytes(content)
    with pytest.raises(ValueError, match="x/boxes.json cannot be read") as error:
        folder.read_json("x/boxes.json")
    assert str(root) not in str(error.value)                   # the relative path, for the admin


def test_a_json_file_the_system_will_not_open_is_a_value_error(root, folder, unreadable):
    tiny(root)
    unreadable(root / "tiny" / "boxes.json")
    with pytest.raises(ValueError, match="tiny/boxes.json cannot be read: Permission denied"):
        folder.read_json("tiny/boxes.json")


# --------------------------------------------------------------------------- the port


# --------------------------------------------------------------------------- what the display images share


def test_why_gives_the_systems_words_and_never_a_path(tmp_path):
    here = str(tmp_path / "secret" / "x.png")
    assert why(PermissionError(13, "Permission denied", here)) == "Permission denied"       # str() would add the path
    assert why(FileNotFoundError(2, "No such file or directory", here)) == "No such file or directory"
    # What Pillow and Python say without naming a path is quoted as it is.
    assert why(SyntaxError("broken PNG file")) == "broken PNG file"
    assert why(ValueError("embedded null byte")) == "embedded null byte"
    assert why(OSError("image file is truncated (12 bytes not processed)")) == (
        "image file is truncated (12 bytes not processed)")
    # A RecursionError is a kind of RuntimeError, like the error of a link that loops, and says what it is.
    assert why(RecursionError("maximum recursion depth exceeded")) == "maximum recursion depth exceeded"


def test_a_json_file_nested_too_deeply_is_told_as_what_it_is_and_not_as_a_link(root, folder):
    (root / "deep.json").write_bytes(b"[" * 100_000)
    with pytest.raises(ValueError) as error:
        folder.read_json("deep.json")
    assert "recursion" in str(error.value) and "link" not in str(error.value)
    assert str(root) not in str(error.value)


def test_resolve_inside_follows_a_path_and_gives_its_real_place(root):
    tiny(root)
    real = root.resolve()
    assert resolve_inside(real, "tiny/images/img_a.png", shown="a") == real / "tiny" / "images" / "img_a.png"
    assert resolve_inside(real, "tiny/images/../boxes.json", shown="b") == real / "tiny" / "boxes.json"  # up and down
    (root / "alias").symlink_to(root / "tiny", target_is_directory=True)
    assert resolve_inside(real, "alias/boxes.json", shown="c") == real / "tiny" / "boxes.json"          # a link inside


@pytest.mark.parametrize("relative, said", [
    ("../outside", "leads outside it"),                      # up and out
    ("out/secret.png", "leads outside it"),                  # a link that goes out
    ("loop/x.png", "cannot be followed"),                    # a link that loops (RuntimeError)
    ("a\x00b", "cannot be followed"),                         # a NUL character (ValueError)
])
def test_resolve_inside_refuses_in_fixed_words_that_name_the_path_as_given(tmp_path, root, relative, said):
    (tmp_path / "outside").mkdir()
    (root / "out").symlink_to(tmp_path / "outside", target_is_directory=True)
    (root / "loop").symlink_to("loop")

    with pytest.raises(InvalidPath) as error:
        resolve_inside(root.resolve(), relative, shown="what the caller called it")

    assert str(error.value).startswith("'what the caller called it' is not a path inside the data folder: ")
    assert said in str(error.value) and str(tmp_path) not in str(error.value)


@pytest.mark.parametrize("mode, bits", [("I;16", 16), ("I;16L", 16), ("I;16B", 16), ("I", 32), ("F", 32)])
def test_more_than_8_bits_says_so_in_one_sentence(mode, bits):
    assert more_than_8_bits(mode, "tiny/images/deep.png") == (
        f"tiny/images/deep.png: is a {mode} picture, with {bits} bits per pixel; only 8-bit pictures are supported")


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "PA", "RGB", "RGBA", "CMYK", "YCbCr", "HSV", "LAB"])
def test_a_picture_of_8_bits_or_less_is_not_refused_for_its_bits(mode):
    assert more_than_8_bits(mode, "x.png") is None


def test_picture_problem_says_what_is_wrong_in_three_sentences(tmp_path):
    shown = "tiny/images/x.png"
    here = str(tmp_path / "x.png")
    assert picture_problem(Image.DecompressionBombError("Image size exceeds limit"), shown) == (
        "tiny/images/x.png: is too large to open safely")
    assert picture_problem(UnidentifiedImageError(f"cannot identify image file {here!r}"), shown) == (
        "tiny/images/x.png: is not a picture that can be read (a PNG or JPEG)")
    assert picture_problem(OSError("image file is truncated (9 bytes not processed)"), shown) == (
        "tiny/images/x.png: cannot be read as a picture (image file is truncated (9 bytes not processed))")
    assert picture_problem(PermissionError(13, "Permission denied", here), shown) == (
        "tiny/images/x.png: cannot be read as a picture (Permission denied)")
    for error in (UnidentifiedImageError(here), OSError(13, "x", here), SyntaxError("x"), ValueError("x")):
        assert isinstance(error, PICTURE_ERRORS)             # what a caller catches to ask for the sentence


def test_the_local_folder_has_every_method_of_its_port():
    assert_has_every_method(DataFolder, LocalDataFolder)


def test_the_root_is_resolved_once_so_a_link_to_the_root_itself_works(tmp_path):
    # The root may be reached through a link (on macOS /var is one of /private/var); paths are compared
    # with the resolved root, so the folder must not mistake its own root for an outside place.
    real = tmp_path / "real"
    tiny(real)
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    through_the_link = LocalDataFolder(tmp_path / "alias")
    assert through_the_link.scan_images("tiny/images").images[0].key == "img_a"
    assert json.dumps(through_the_link.listing()) == json.dumps(LocalDataFolder(real).listing())


def test_the_project_use_cases_work_over_the_real_folder(root, folder, store, clock):
    tiny(root)
    request = ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json", TINY_QUEUE_ORDER)
    over_the_real_folder = ProjectSetup(lambda: FakeUnitOfWork(store), FakeQueries(store), folder, clock)
    over_the_fake_folder = ProjectSetup(lambda: FakeUnitOfWork(store), FakeQueries(store), tiny_data_folder(), clock)

    # The report is the same whether the dataset is on the disk or in a dictionary.
    report = over_the_real_folder.check(request)
    assert report == over_the_fake_folder.check(request)
    assert (report["images"], report["boxes"], report["problems"]) == (3, 3, [])

    # What the real folder says about a path that is wrong is told in the report, in the form's order.
    spoiled = ProjectRequest("tiny", "../outside", "tiny/nowhere.json", "tiny/images")
    lines = over_the_real_folder.check(spoiled)["problems"]
    assert [line.split(":")[0] for line in lines] == ["images folder", "boxes file", "queue file"]
    assert "goes up" in lines[0] and "is not a file" in lines[1] and "is not a file" in lines[2]
    assert str(root) not in "".join(lines)

    # A box that does not fit the size read from the real picture is a problem.
    boxes = json.loads((root / "tiny" / "boxes.json").read_text())
    boxes["img_a"][0]["xmax"] = 301
    (root / "tiny" / "boxes.json").write_text(json.dumps(boxes))
    assert "outside the image 'img_a', which is 300 x 200 pixels" in over_the_real_folder.check(request)["problems"][0]
    boxes["img_a"][0]["xmax"] = 100
    (root / "tiny" / "boxes.json").write_text(json.dumps(boxes))

    summary = over_the_real_folder.create(request)
    assert (summary["images_total"], summary["boxes_total"]) == (3, 3)
    assert [task.key for task in store.queue_of("tiny")] == ["img_c", "img_a", "img_b"]
    with pytest.raises(ProjectProblems):                           # the name is taken now
        over_the_real_folder.create(request)

    # The folder changes on the disk: img_b goes, a new picture comes, a file is not a picture, and the
    # queue file is made again with img_a and img_c exchanged.
    (root / "tiny" / "images" / "img_b.png").unlink()
    grey(root / "tiny" / "images" / "img_0.png", (40, 30))
    (root / "tiny" / "images" / "broken.png").write_text("this is not a picture")
    (root / "tiny" / "splits.json").write_text(json.dumps(
        {"test_expert_priority": ["img_a"], "test": ["img_c"], "train": ["img_b"]}))

    result = over_the_real_folder.refresh("tiny")

    assert result["added"] == 1 and result["missing"] == 1 and result["requeued"] == 2
    assert len(result["problems"]) == 1 and result["problems"][0].startswith("tiny/images/broken.png:")
    assert [(task.key, task.queue_group, task.queue_rank, task.file_missing) for task in store.queue_of("tiny")] == [
        ("img_a", "test_expert_priority", 0, False), ("img_c", "test", 1, False),
        ("img_b", "train", 2, True), ("img_0", "unqueued", 3, False)]
    assert (store.task("tiny", "img_0").width, store.task("tiny", "img_0").height) == (40, 30)
