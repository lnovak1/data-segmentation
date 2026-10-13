"""Tests for the Home Screen icons: ``annotator/web/icons/`` and ``annotator/scripts/make_icons.py``.

"Add to Home Screen" is how the expert opens the annotator full-screen from an icon, so the icon has
to be where the page says it is, at the size the page says, and Safari has to be able to fetch it
before anybody has logged in. What the tests check:

* the three files exist and are PNG pictures of the right size (180, 192 and 512 pixels);
* the 180 one, which the iPad uses, is a plain opaque square (iOS paints a transparent corner black);
* ``index.html`` names it with ``<link rel="apple-touch-icon">``, and the manifest lists the 192 and
  512 ones, each with the size it really has;
* the server hands all of it out without a login (this test runs the whole app, the ``app`` fixture of
  ``conftest.py``, so it needs the test database);
* the script that draws the icons works, and the committed files are what it draws now.
"""

import importlib.util
import json
import warnings
from html.parser import HTMLParser
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

with warnings.catch_warnings():
    # See tests/conftest.py: the warning is about which package Starlette finds, not about this code.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

ANNOTATOR = Path(__file__).resolve().parent.parent
WEB = ANNOTATOR / "web"
SCRIPT = ANNOTATOR / "scripts" / "make_icons.py"

# file name -> side in pixels
SIZES = {"icon-180.png": 180, "icon-192.png": 192, "icon-512.png": 512}


class LinkFinder(HTMLParser):
    """Collects the attributes of every ``<link>`` of a page, as one dict for each."""

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "link":
            self.links.append(dict(attrs))


def page_links() -> list[dict]:
    finder = LinkFinder()
    finder.feed((WEB / "index.html").read_text(encoding="utf-8"))
    return finder.links


def load_script():
    """The script as a module (it is a file in scripts/, not a package)."""
    spec = importlib.util.spec_from_file_location("make_icons", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- the files


@pytest.mark.parametrize("name, side", SIZES.items())
def test_each_icon_is_a_png_of_the_right_size(name, side):
    with Image.open(WEB / "icons" / name) as icon:
        assert icon.format == "PNG"
        assert icon.size == (side, side)


def test_the_icon_of_the_ipad_has_no_transparency_and_no_rounded_corners():
    # iOS rounds the corners of the Home Screen icon itself, and fills what is transparent with black.
    with Image.open(WEB / "icons" / "icon-180.png") as icon:
        rgba = icon.convert("RGBA")
        assert rgba.getchannel("A").getextrema() == (255, 255)         # nothing is see-through
        corners = [(0, 0), (179, 0), (0, 179), (179, 179)]
        assert len({rgba.getpixel(corner) for corner in corners}) == 1  # all four are the same blue


def test_the_icons_of_the_manifest_are_rounded_with_transparent_corners():
    for name in ("icon-192.png", "icon-512.png"):
        with Image.open(WEB / "icons" / name) as icon:
            assert icon.mode == "RGBA"
            assert icon.getpixel((0, 0))[3] == 0                        # the corner is see-through
            assert icon.getpixel((icon.width // 2, 2))[3] == 255        # the middle of the edge is not


# --------------------------------------------------------------------------- who points at them


def test_the_page_names_the_icon_of_the_home_screen():
    touch_icons = [link for link in page_links() if link.get("rel") == "apple-touch-icon"]

    assert [link["href"] for link in touch_icons] == ["icons/icon-180.png"]
    assert (WEB / touch_icons[0]["href"]).is_file()


def test_the_manifest_lists_the_192_and_512_icons_with_their_real_sizes():
    manifest = json.loads((WEB / "manifest.webmanifest").read_text(encoding="utf-8"))

    by_size = {icon["sizes"]: icon for icon in manifest["icons"]}
    assert sorted(by_size) == ["192x192", "512x512"]
    for sizes, icon in by_size.items():
        assert icon["type"] == "image/png"
        with Image.open(WEB / icon["src"]) as picture:                  # src is relative to web/
            assert f"{picture.width}x{picture.height}" == sizes


def test_the_page_still_links_its_manifest():
    # (the icons live in the manifest too, so a page that lost this link would lose them)
    assert any(link.get("rel") == "manifest" and link.get("href") == "manifest.webmanifest"
               for link in page_links())


# --------------------------------------------------------------------------- the server


def test_the_server_hands_out_the_icons_and_the_manifest_without_a_login(app):
    # Safari fetches them as soon as the page opens, before the passcode has been typed.
    with TestClient(app) as anonymous:
        for name in SIZES:
            answer = anonymous.get(f"/icons/{name}")
            assert answer.status_code == 200, name
            assert answer.headers["content-type"] == "image/png"
            assert answer.content == (WEB / "icons" / name).read_bytes()
        manifest = anonymous.get("/manifest.webmanifest")
        assert manifest.status_code == 200
        assert manifest.json()["icons"]


# --------------------------------------------------------------------------- the script


def test_the_script_writes_the_three_icons(tmp_path, capsys):
    status = load_script().main(["--out", str(tmp_path / "made")])

    assert status == 0
    for name, side in SIZES.items():
        with Image.open(tmp_path / "made" / name) as icon:
            assert icon.size == (side, side)
    printed = capsys.readouterr().out
    assert all(name in printed for name in SIZES)


def test_the_committed_icons_are_what_the_script_draws(tmp_path):
    # Somebody who changes the drawing has to run the script again, or the page keeps the old icons.
    # (The pictures are compared with a little room: another version of Pillow may smooth an edge
    # a shade differently, and that is not a reason to fail.)
    load_script().make_icons(tmp_path)

    for name in SIZES:
        with Image.open(WEB / "icons" / name) as committed, Image.open(tmp_path / name) as drawn:
            difference = ImageChops.difference(committed.convert("RGBA"), drawn.convert("RGBA"))
            average = max(ImageStat.Stat(difference).mean)
            assert average < 2.0, f"{name} is not what make_icons.py draws now: run it again"
