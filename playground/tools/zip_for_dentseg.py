"""Zip the extracted CariesXrays folders into the two archives dentseg's ``extract`` reads (spec §3, Stage A).

dentseg reads only members named exactly ``JPEGImages/<6 digits>.jpg`` and ``Annotations/<6 digits>.xml``.
Python's ``zipfile`` always writes forward slashes, which Windows PowerShell's ``Compress-Archive`` does
not guarantee, hence this script. JPEGs do not compress, so members are stored.

Usage, from playground/:  .venv/Scripts/python.exe tools/zip_for_dentseg.py
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

ARCHIVES = {"JPEGImages": re.compile(r"^\d{6}\.jpg$"), "Annotations": re.compile(r"^\d{6}\.xml$")}


def make_zips(dataset_dir: Path, out_dir: Path) -> dict[str, int]:
    """Write ``JPEGImages.zip`` and ``Annotations.zip`` into ``out_dir``; return the entries per archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for folder, pattern in ARCHIVES.items():
        files = sorted(p for p in (dataset_dir / folder).iterdir() if p.is_file() and pattern.match(p.name))
        with zipfile.ZipFile(out_dir / f"{folder}.zip", "w", zipfile.ZIP_STORED) as z:
            for p in files:
                z.write(p, f"{folder}/{p.name}")
        counts[f"{folder}.zip"] = len(files)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("../data/cariesxrays_src"))
    args = parser.parse_args()
    print(json.dumps(make_zips(args.dataset, args.out)))


if __name__ == "__main__":
    main()
