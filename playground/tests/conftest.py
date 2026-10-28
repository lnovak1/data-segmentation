"""Shared fixtures: the shipped configuration and edited copies of it."""
import configparser
from pathlib import Path

import pytest

from config import load_config

PLAYGROUND = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    """The shipped ``config.cfg``, parsed."""
    return load_config(PLAYGROUND / "config.cfg")


@pytest.fixture
def tmp_cfg(tmp_path):
    """Factory: ``tmp_cfg({section: {key: value}})`` writes an edited copy of ``config.cfg``."""

    def make(edits: dict[str, dict[str, str]]) -> Path:
        parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
        parser.optionxform = str
        parser.read(PLAYGROUND / "config.cfg", encoding="utf-8")
        for section, values in edits.items():
            if not parser.has_section(section):
                parser.add_section(section)
            for key, value in values.items():
                parser.set(section, key, value)
        path = tmp_path / "config.cfg"
        with path.open("w", encoding="utf-8") as f:
            parser.write(f)
        return path

    return make
