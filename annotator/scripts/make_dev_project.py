"""Make the two practice projects the web page is tried on: ``dev`` and ``dev-plain``.

The real project (CariesXrays) is thousands of large X-rays that are not on every computer, and
nobody should need them to see the annotator work. This script makes two small projects from
the tiny made-up dataset of ``annotator.devdata`` (three 300 x 200 pictures with a pretend lesion
in the middle of each box), in a folder that is only for trying things out::

    annotator/dev-projects/             <- the --root that the server is started with
        data/                           the files the projects read (not a project itself)
            dev/                        images/img_a.png img_b.png img_c.jpg
                                        boxes.json       three boxes, two of them on img_a
                                        splits.json      the priority queue: img_c, img_a, img_b
            dev-plain/                  images/ only: the same three pictures
        dev/project.yaml                the project WITH boxes and the queue of splits.json,
                                        in the order of the real one (test_expert_priority,
                                        test, val, train)
        dev-plain/project.yaml          the project WITHOUT boxes and without a queue: the box
                                        tools stay hidden and the images queue by file name

Two projects, because the page behaves differently with and without boxes (the box overlay,
"Next box", "Wrong box" and the rule that an image is done only when every box is resolved all
exist only in a project that has boxes), and both ways must be tried.

The server creates the rest the first time it starts: ``state/`` (the database and the masks) in
each project and the ``.secret`` that signs the session cookies, all inside ``dev-projects/``.

How to use it, from the repository root::

    annotator/.venv/bin/python annotator/scripts/make_dev_project.py
    annotator/.venv/bin/python -m annotator serve --root annotator/dev-projects --passcode 1234

(the second command is the ``annotator-dev`` entry of ``.claude/launch.json``). Then open
http://localhost:8765 and type the passcode, 1234.

It is safe to run again. A project whose folder exists is skipped and left exactly as it is, with
its annotations, and the output says so; one that is missing is made. To start again from nothing,
delete ``annotator/dev-projects/`` and run the script. The server reads its projects when it
starts, so start it again after this script has made one.
"""

import argparse
import sys
from pathlib import Path

from annotator.devdata import make_dev_files
from annotator.project import ProjectError, create_project

# annotator/dev-projects, next to this script's folder (annotator/scripts). It is worked out from
# the place of the file, not from the folder the script is run in, so it is the same wherever it is run.
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "dev-projects"

# The groups of splits.json in the order they are worked on, as in the real CariesXrays project.
# The dev splits.json has no "val" group on purpose: the queue has to cope with that.
QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]


def make_dev_projects(root: Path) -> list[str]:
    """Make ``dev`` and ``dev-plain`` inside ``root``, except those that exist. Say what was done.

    For each project: if ``<root>/<name>`` exists (a project, or anything else) nothing is touched.
    Otherwise its pictures, and for ``dev`` its boxes and queue file, are written to
    ``<root>/data/<name>/`` with ``make_dev_files``, and the project is made on them with
    ``create_project``, which writes its ``project.yaml``.

    Returns one line for each project, ``"<name>: created ..."`` or ``"<name>: already exists ..."``.
    Raises ``ProjectError`` if a project cannot be made, and ``OSError`` if a folder cannot be written.
    """
    root = Path(root)
    lines = []
    for name, with_boxes in (("dev", True), ("dev-plain", False)):
        if (root / name).exists():
            lines.append(f"{name}: already exists, left as it is")
            continue

        files = make_dev_files(root / "data" / name, with_boxes=with_boxes)
        if with_boxes:
            create_project(root, name, images=files / "images", boxes=files / "boxes.json",
                           queue=files / "splits.json", queue_order=QUEUE_ORDER)
            lines.append(f"{name}: created (images, boxes and the queue of splits.json)")
        else:
            create_project(root, name, images=files / "images")
            lines.append(f"{name}: created (images only: no boxes, no queue)")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Run the script: make the projects, print what was done, return the exit status."""
    parser = argparse.ArgumentParser(
        description="Make the practice projects 'dev' (with boxes and a queue) and 'dev-plain' "
                    "(without), skipping any that exist.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, metavar="DIR",
                        help=f"folder for the projects (default: {_shown(DEFAULT_ROOT)})")
    args = parser.parse_args(argv)

    try:
        for line in make_dev_projects(args.root):
            print(line)
    except (ProjectError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print()
    print("Start the server on them (the 'annotator-dev' entry of .claude/launch.json does this):")
    print(f"  annotator/.venv/bin/python -m annotator serve --root {_shown(args.root)} "
          f"--passcode 1234 --port 8765")
    print("then open http://localhost:8765 and type the passcode, 1234.")
    return 0


def _shown(path: Path) -> str:
    """The path as it is easiest to read: relative to the current folder if it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    sys.exit(main())
