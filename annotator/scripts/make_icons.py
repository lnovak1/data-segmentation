"""Make the Home Screen icons of the annotator: ``annotator/web/icons/icon-*.png``.

"Add to Home Screen" puts an icon on the iPad that opens the annotator full-screen, and the page
(``web/index.html``) and its manifest (``web/manifest.webmanifest``) name the files to use. The icon
is a white tooth on a dark blue square, the blue of the page's top bar. It is drawn with Pillow
alone, so it can be made again, or changed, with one command, from the repository root::

    annotator/.venv/bin/python annotator/scripts/make_icons.py

The files, and what each one is for::

    icon-180.png   180 x 180   the iPad's Home Screen icon (``<link rel="apple-touch-icon">``).
                               A plain square with no rounded corners and no transparency: iOS
                               rounds the corners itself, and would paint a transparent corner black.
    icon-192.png   192 x 192   the icons of the manifest (browsers that install the page as an app):
    icon-512.png   512 x 512   a rounded square, transparent outside the corners.

Each icon is drawn four times larger than it is saved and then made smaller, which is what gives the
edges of the tooth and of the corners their smooth look (Pillow draws shapes without smoothing).
The picture is the same at every size: only the number of pixels changes.

The files are committed, so nobody needs to run this to use the annotator. Run it again only after
changing the drawing here. ``--out DIR`` writes the files somewhere else.
"""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

# annotator/web/icons, next to this script's folder (annotator/scripts): worked out from the place of
# the file, so it is the same wherever the script is run from.
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "web" / "icons"

BLUE = (15, 39, 66)        # #0f2742, the colour of the page's top bar (--topbar in web/app.css)
WHITE = (255, 255, 255)

# file name -> (size in pixels, rounded). Not rounded: the whole square is blue (see the top).
ICONS = {
    "icon-180.png": (180, False),
    "icon-192.png": (192, True),
    "icon-512.png": (512, True),
}

SUPERSAMPLE = 4           # the drawing is made this many times larger, then made smaller
CORNER_RADIUS = 0.2237    # of the icon's size: the roundness of an iOS icon
TOOTH_HEIGHT = 0.60       # of the icon's size
TOOTH_ASPECT = 0.92       # the tooth's width as a share of its height

# The outline of the tooth, in a box of 1 x 1 whose top-left corner is (0, 0): a crown with two
# cusps and a dip between them, narrowing into two roots. Each piece is a cubic Bezier curve, as
# (start, first control, second control, end); each piece starts where the one before it ended, and
# the last ends where the first began. Going round clockwise from the left of the crown.
TOOTH = [
    ((0.06, 0.30), (0.05, 0.12), (0.15, 0.04), (0.27, 0.04)),     # up the left cusp
    ((0.27, 0.04), (0.37, 0.04), (0.43, 0.20), (0.50, 0.20)),     # down into the dip
    ((0.50, 0.20), (0.57, 0.20), (0.63, 0.04), (0.73, 0.04)),     # up the right cusp
    ((0.73, 0.04), (0.85, 0.04), (0.95, 0.12), (0.94, 0.30)),     # down the right cusp
    ((0.94, 0.30), (0.94, 0.52), (0.84, 0.62), (0.82, 0.76)),     # in to the right root
    ((0.82, 0.76), (0.82, 0.90), (0.80, 0.99), (0.71, 0.99)),     # down to its tip
    ((0.71, 0.99), (0.62, 0.99), (0.58, 0.82), (0.50, 0.70)),     # up between the roots
    ((0.50, 0.70), (0.42, 0.82), (0.38, 0.99), (0.29, 0.99)),     # down to the left root's tip
    ((0.29, 0.99), (0.20, 0.99), (0.18, 0.90), (0.18, 0.76)),     # up its outer side
    ((0.18, 0.76), (0.16, 0.62), (0.06, 0.52), (0.06, 0.30)),     # out to the left of the crown
]
CURVE_STEPS = 32          # points along each piece: enough for a smooth outline at any size


def bezier(start, control1, control2, end, steps):
    """Points along a cubic Bezier curve from ``start`` to ``end``, ``steps`` of them, ``end`` last."""
    points = []
    for step in range(1, steps + 1):
        t = step / steps
        a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3
        points.append((a * start[0] + b * control1[0] + c * control2[0] + d * end[0],
                       a * start[1] + b * control1[1] + c * control2[1] + d * end[1]))
    return points


def tooth_outline(left, top, height):
    """The tooth as a polygon of points in pixels: ``height`` tall, with its box's corner at (left, top)."""
    width = height * TOOTH_ASPECT
    points = []
    for start, control1, control2, end in TOOTH:
        points += bezier(start, control1, control2, end, CURVE_STEPS)
    return [(left + u * width, top + v * height) for u, v in points]


def draw_icon(size, rounded):
    """One icon: a ``size`` x ``size`` RGBA picture of the white tooth on the blue square.

    ``rounded`` rounds the corners and leaves them transparent; otherwise the whole square is blue.
    """
    big = size * SUPERSAMPLE
    picture = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    canvas = ImageDraw.Draw(picture)

    if rounded:
        canvas.rounded_rectangle((0, 0, big - 1, big - 1), radius=CORNER_RADIUS * big, fill=BLUE)
    else:
        canvas.rectangle((0, 0, big - 1, big - 1), fill=BLUE)

    height = TOOTH_HEIGHT * big
    width = height * TOOTH_ASPECT
    canvas.polygon(tooth_outline((big - width) / 2, (big - height) / 2, height), fill=WHITE)

    return picture.resize((size, size), Image.LANCZOS)


def make_icons(out):
    """Write every icon of ``ICONS`` into the folder ``out`` (made if it is missing); return the paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (size, rounded) in ICONS.items():
        path = out / name
        icon = draw_icon(size, rounded)
        if not rounded:
            icon = icon.convert("RGB")      # no transparency at all: nothing for iOS to paint black
        icon.save(path, optimize=True)
        written.append(path)
    return written


def main(argv=None):
    """Run the script: make the icons, say where they are, return the exit status."""
    parser = argparse.ArgumentParser(description="Make the Home Screen icons of the annotator.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, metavar="DIR",
                        help=f"folder for the icons (default: {_shown(DEFAULT_OUT)})")
    args = parser.parse_args(argv)

    try:
        written = make_icons(args.out)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    for path in written:
        with Image.open(path) as icon:
            print(f"{_shown(path)}  {icon.width} x {icon.height}")
    return 0


def _shown(path):
    """The path as it is easiest to read: relative to the current folder if it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    sys.exit(main())
