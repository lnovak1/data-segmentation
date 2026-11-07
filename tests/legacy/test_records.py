import csv
import hashlib
import json

import pytest

from segstudy.legacy import records
from segstudy.legacy.records import (EPOCH_COLUMNS, INDEX_COLUMNS, STEP_COLUMNS, RunDir, append_index, backup_run, env_info,
                     read_rows, sha256_file, write_csv)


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


def test_a_crash_while_rewriting_a_csv_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "steps.csv"
    write_csv(path, ["a"], [{"a": 1}])

    def crash(self, rows):
        raise OSError("disk full")

    monkeypatch.setattr(csv.DictWriter, "writerows", crash)
    with pytest.raises(OSError, match="disk full"):
        write_csv(path, ["a"], [{"a": 2}])
    assert read_rows(path) == [{"a": "1"}]


def _run_folder(tmp_path):
    run = tmp_path / "run"
    for name in ("checkpoint_best/state.msgpack", "checkpoint_last/state.msgpack", "epochs.csv", "steps.csv"):
        (run / name).parent.mkdir(exist_ok=True, parents=True)
        (run / name).write_text(name)
    return run


def test_backup_copies_records_then_last_then_best(tmp_path, monkeypatch):
    """If the copy stops anywhere, a resume can cope: records ahead of a checkpoint, or a best behind the last."""
    copied, real_copy = [], records.shutil.copyfile

    def copyfile(src, dst):
        copied.append(records.Path(src).relative_to(tmp_path / "run").as_posix())
        return real_copy(src, dst)

    monkeypatch.setattr(records.shutil, "copyfile", copyfile)
    backup_run(_run_folder(tmp_path), tmp_path / "backup")
    assert copied == ["epochs.csv", "steps.csv", "checkpoint_last/state.msgpack", "checkpoint_best/state.msgpack"]
    assert (tmp_path / "backup/checkpoint_best/state.msgpack").read_text() == "checkpoint_best/state.msgpack"


def test_backup_copies_only_what_changed(tmp_path, monkeypatch):
    run = _run_folder(tmp_path)
    backup_run(run, tmp_path / "backup")
    (run / "steps.csv").write_text("a new row")
    copied, real_copy = [], records.shutil.copyfile

    def copyfile(src, dst):
        copied.append(records.Path(src).name)
        return real_copy(src, dst)

    monkeypatch.setattr(records.shutil, "copyfile", copyfile)
    backup_run(run, tmp_path / "backup")
    assert copied == ["steps.csv"]
    assert (tmp_path / "backup/steps.csv").read_text() == "a new row"


def test_backup_files_land_whole(tmp_path, monkeypatch):
    landed, real_replace = [], records.replace_durably

    def replace_durably(tmp, path):
        landed.append(path.name)
        return real_replace(tmp, path)

    monkeypatch.setattr(records, "replace_durably", replace_durably)
    backup_run(_run_folder(tmp_path), tmp_path / "backup")
    assert landed == ["epochs.csv", "steps.csv", "state.msgpack", "state.msgpack"]


def test_backup_skips_a_file_left_half_written(tmp_path):
    run = _run_folder(tmp_path)
    (run / "checkpoint_last/state.msgpack.tmp").write_text("half")
    backup_run(run, tmp_path / "backup")
    assert not (tmp_path / "backup/checkpoint_last/state.msgpack.tmp").exists()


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

    from segstudy.legacy.records import _run
    assert _run([sys.executable, "-c", "print('partial output'); raise SystemExit(1)"]) is None
    assert _run([sys.executable, "-c", "print('ok')"]) == "ok"


def test_env_info_has_versions_and_hashes():
    e = env_info({"theta": "abc"}, {"matmul_precision": "highest"}, {"arm": "celo2"})
    assert {"python", "jax", "jaxlib", "flax", "optax", "celo2-optax"} <= set(e["versions"])
    assert e["sha256"]["theta"] == "abc" and e["flags"]["matmul_precision"] == "highest" and e["optimizer"]["arm"] == "celo2"
    assert e["device"] and e["start_time"]
