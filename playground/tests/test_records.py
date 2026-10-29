import hashlib
import json

import pytest

from records import EPOCH_COLUMNS, INDEX_COLUMNS, STEP_COLUMNS, RunDir, append_index, env_info, sha256_file


def test_csv_header_written_once_and_columns_fixed(tmp_path):
    r = RunDir(tmp_path / "run")
    r.append_epoch(dict.fromkeys(EPOCH_COLUMNS, 1))
    r.append_epoch(dict.fromkeys(EPOCH_COLUMNS, 2))
    lines = (tmp_path / "run/epochs.csv").read_text().splitlines()
    assert lines[0].split(",") == EPOCH_COLUMNS and len(lines) == 3 and r.epochs_logged() == 2


def test_unknown_and_missing_columns_raise(tmp_path):
    r = RunDir(tmp_path / "r")
    with pytest.raises(KeyError, match="bogus"):
        r.append_step({**dict.fromkeys(STEP_COLUMNS, 0), "bogus": 1})
    with pytest.raises(KeyError, match="loss"):
        r.append_step({k: 0 for k in STEP_COLUMNS if k != "loss"})


def test_index_is_append_only(tmp_path):
    for i in range(2):
        append_index(tmp_path, dict.fromkeys(INDEX_COLUMNS, i))
    assert len((tmp_path / "index.csv").read_text().splitlines()) == 3


def test_done_and_failed_markers(tmp_path):
    r = RunDir(tmp_path / "r")
    assert not (tmp_path / "r/DONE.json").exists()
    r.mark_done({"best_val_dice": 0.5})
    assert json.loads((tmp_path / "r/DONE.json").read_text())["best_val_dice"] == 0.5
    r2 = RunDir(tmp_path / "r2")
    r2.mark_failed("non-finite loss", {"step": 7})
    assert json.loads((tmp_path / "r2/FAILED.json").read_text())["context"]["step"] == 7
    assert not (tmp_path / "r2/DONE.json").exists()


def test_config_snapshot_and_hash(tmp_path):
    src = tmp_path / "config.cfg"
    src.write_text("[run]\narms = celo2\n")
    r = RunDir(tmp_path / "r")
    r.write_config(src)
    assert (tmp_path / "r/config.cfg").read_text() == src.read_text()
    assert sha256_file(src) == hashlib.sha256(src.read_bytes()).hexdigest()


def test_failing_command_records_none():
    import sys

    from records import _run
    assert _run([sys.executable, "-c", "print('partial output'); raise SystemExit(1)"]) is None
    assert _run([sys.executable, "-c", "print('ok')"]) == "ok"


def test_env_info_has_versions_and_hashes():
    e = env_info({"theta": "abc"}, {"matmul_precision": "highest"}, {"arm": "celo2"})
    assert {"python", "jax", "jaxlib", "flax", "optax", "celo2-optax"} <= set(e["versions"])
    assert e["sha256"]["theta"] == "abc" and e["flags"]["matmul_precision"] == "highest" and e["optimizer"]["arm"] == "celo2"
    assert e["device"] and e["start_time"]
