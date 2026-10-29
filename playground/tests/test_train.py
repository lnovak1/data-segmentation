import csv
import json
import shutil

import numpy as np
import pytest

import train
from config import RunSpec, load_config
from conftest import tiny_edits
from data import TrainLoader
from train import TrainError, run, run_dir_for

pytestmark = pytest.mark.slow
ADAMW = RunSpec("adamw", 1e-3, 0)


def _epochs(run_dir):
    with (run_dir / "epochs.csv").open(newline="") as f:
        return [int(r["epoch"]) for r in csv.DictReader(f)]


def _steps(run_dir):
    with (run_dir / "steps.csv").open(newline="") as f:
        return [(int(r["step"]), int(r["epoch"]), r["loss"]) for r in csv.DictReader(f)]


def _patch_epoch(monkeypatch, at_epoch, change, after=0):
    """Make ``TrainLoader.epoch(at_epoch)`` misbehave after ``after`` batches.

    ``change``: "interrupt" (KeyboardInterrupt), "error" (RuntimeError) or "nan" (NaN images).
    """
    original = TrainLoader.epoch

    def patched(self, e):
        for i, (images, masks) in enumerate(original(self, e)):
            if e == at_epoch and i == after and change in ("interrupt", "error"):
                raise KeyboardInterrupt if change == "interrupt" else RuntimeError("disk full")
            yield (images * np.nan if e == at_epoch and change == "nan" else images), masks

    monkeypatch.setattr(TrainLoader, "epoch", patched)


def _interrupt(monkeypatch, cfg, cfg_path, data_dir, at_epoch, after=0):
    with monkeypatch.context() as m:
        _patch_epoch(m, at_epoch, "interrupt", after)
        with pytest.raises(KeyboardInterrupt):
            run(cfg, ADAMW, config_path=cfg_path, data_dir=data_dir, device="cpu")


def test_two_epoch_run_writes_every_record(tiny_cfg, tiny_data_dir, cfg_path, tmp_path):
    d = run(tiny_cfg, RunSpec("celo2", 1e-3, 0), config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    for f in ("config.cfg", "env.json", "steps.csv", "epochs.csv", "checkpoint_best", "checkpoint_last",
              "val_per_image.csv", "test_per_image.csv", "val_lesions.csv", "test_lesions.csv",
              "val_summary.json", "test_summary.json", "DONE.json"):
        assert (d / f).exists(), f
    assert d == run_dir_for(tiny_cfg, RunSpec("celo2", 1e-3, 0)) and _epochs(d) == [1, 2]
    assert len(list((d / "predictions_test").glob("*.png"))) == 5
    assert len((tmp_path / "results/index.csv").read_text().splitlines()) == 2
    env = json.loads((d / "env.json").read_text())
    assert env["optimizer"]["arm"] == "celo2" and len(env["sha256"]["images_train.npy"]) == 64
    assert env["optimizer"]["opt_state_mb"] > 0


def test_done_run_is_skipped(tiny_cfg, tiny_data_dir, cfg_path):
    d = run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    mtime = (d / "epochs.csv").stat().st_mtime_ns
    assert run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu") == d
    assert (d / "epochs.csv").stat().st_mtime_ns == mtime


def test_finished_run_with_changed_config_is_refused(tiny_cfg, tiny_data_dir, cfg_path, tmp_cfg):
    run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    edited = tmp_cfg(tiny_edits(train={"epochs": "3"}))
    with pytest.raises(TrainError, match="train.epochs"):
        run(load_config(edited), ADAMW, config_path=edited, data_dir=tiny_data_dir, device="cpu")


def test_resume_after_interruption(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    _interrupt(monkeypatch, tiny_cfg, cfg_path, tiny_data_dir, at_epoch=2)
    d = run_dir_for(tiny_cfg, ADAMW)
    assert _epochs(d) == [1] and not (d / "DONE.json").exists()
    run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    assert _epochs(d) == [1, 2] and (d / "DONE.json").exists()


@pytest.mark.parametrize("at_epoch", [1, 2])
def test_resume_mid_epoch_matches_an_uninterrupted_run(at_epoch, tiny_cfg, tiny_data_dir, cfg_path, tmp_path,
                                                        monkeypatch):
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    ref_cfg_path = ref_dir / "config.cfg"
    shutil.copyfile(cfg_path, ref_cfg_path)
    ref = run(load_config(ref_cfg_path), ADAMW, config_path=ref_cfg_path, data_dir=tiny_data_dir, device="cpu")

    _interrupt(monkeypatch, tiny_cfg, cfg_path, tiny_data_dir, at_epoch=at_epoch, after=2)
    d = run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    assert _steps(d) == _steps(ref) and _epochs(d) == [1, 2]
    assert (d / "checkpoint_last/state.msgpack").read_bytes() == (ref / "checkpoint_last/state.msgpack").read_bytes()


def test_best_checkpoint_survives_interrupt_between_saves(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    dice = iter([0.5, 0.4])  # epoch 1 is the best; epoch 2 is worse

    def scripted(*args, **kwargs):
        d = next(dice)
        scores = {"dice": d, "iou": d, "precision": d, "recall": d}
        return {"micro": dict(scores), "mean": dict(scores)}, 0.1

    monkeypatch.setattr(train, "_validate", scripted)
    real_save, fired = train.save_checkpoint, []

    def flaky(path, *args, **kwargs):
        if path.name == "checkpoint_best" and not fired:
            fired.append(True)
            raise KeyboardInterrupt  # after checkpoint_last(1), before checkpoint_best(1)
        return real_save(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(train, "save_checkpoint", flaky)
        with pytest.raises(KeyboardInterrupt):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    d = run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    done = json.loads((d / "DONE.json").read_text())
    assert done["best_epoch"] == 1 and json.loads((d / "test_summary.json").read_text())["checkpoint_epoch"] == 1


def test_resume_refuses_changed_config(tiny_cfg, tiny_data_dir, cfg_path, tmp_cfg, monkeypatch):
    _interrupt(monkeypatch, tiny_cfg, cfg_path, tiny_data_dir, at_epoch=2)
    edited = tmp_cfg(tiny_edits(train={"epochs": "3"}))
    with pytest.raises(TrainError, match="train.epochs"):
        run(load_config(edited), ADAMW, config_path=edited, data_dir=tiny_data_dir, device="cpu")


def test_resume_allows_changing_only_the_sweep_lists(tiny_cfg, tiny_data_dir, cfg_path, tmp_cfg, monkeypatch):
    _interrupt(monkeypatch, tiny_cfg, cfg_path, tiny_data_dir, at_epoch=2)
    edited = tmp_cfg(tiny_edits(run={"seeds": "0, 1, 2"}, optim__celo2={"lr": "1e-5, 1e-4"}))
    d = run(load_config(edited), ADAMW, config_path=edited, data_dir=tiny_data_dir, device="cpu")
    assert (d / "DONE.json").exists()


def test_snapshot_must_match_the_config_in_memory(tiny_cfg, tiny_data_dir, cfg_path, tmp_cfg):
    tmp_cfg(tiny_edits(train={"epochs": "3"}))  # the file changes after the config was read
    with pytest.raises(TrainError, match="train.epochs"):
        run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")


def test_resume_refuses_changed_data(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    _interrupt(monkeypatch, tiny_cfg, cfg_path, tiny_data_dir, at_epoch=2)
    boxes = json.loads((tiny_data_dir / "boxes.json").read_text())
    boxes["tr0000"][0]["xmax"] += 1
    (tiny_data_dir / "boxes.json").write_text(json.dumps(boxes))
    with pytest.raises(TrainError, match="boxes.json"):
        run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")


def test_any_stop_writes_failed_and_a_later_success_moves_it_aside(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    with monkeypatch.context() as m:
        _patch_epoch(m, 2, "error")
        with pytest.raises(RuntimeError, match="disk full"):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    d = run_dir_for(tiny_cfg, ADAMW)
    assert "disk full" in json.loads((d / "FAILED.json").read_text())["error"]
    run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    assert (d / "DONE.json").exists() and not (d / "FAILED.json").exists()
    assert len(list((d / "failed_attempts").glob("FAILED_*.json"))) == 1


def test_restart_before_any_checkpoint_records_the_new_start(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    # an attempt that stopped before its first checkpoint carried nothing over: env.json must describe the
    # attempt that trains, and the first attempt's env.json stays with its FAILED record
    with monkeypatch.context() as m:
        _patch_epoch(m, 1, "error")
        m.setenv("XLA_FLAGS", "--first_attempt")
        with pytest.raises(RuntimeError, match="disk full"):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    d = run_dir_for(tiny_cfg, ADAMW)
    run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    assert "--first_attempt" not in (json.loads((d / "env.json").read_text())["flags"]["XLA_FLAGS"] or "")
    assert not list(d.glob("env_resume_epoch*.json"))
    attempts = d / "failed_attempts"
    assert json.loads((attempts / "env_1.json").read_text())["flags"]["XLA_FLAGS"] == "--first_attempt"
    assert (attempts / "FAILED_1.json").exists()


def test_restart_before_any_checkpoint_may_change_the_config(tiny_cfg, tiny_data_dir, cfg_path, tmp_cfg, monkeypatch):
    # nothing was carried over, so the config may be fixed (a smaller batch after an out-of-memory stop)
    with monkeypatch.context() as m:
        _patch_epoch(m, 1, "error")
        with pytest.raises(RuntimeError, match="disk full"):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    edited = tmp_cfg(tiny_edits(train={"batch_size": "3"}))
    d = run(load_config(edited), ADAMW, config_path=edited, data_dir=tiny_data_dir, device="cpu")
    assert (d / "DONE.json").exists() and "batch_size = 3" in (d / "config.cfg").read_text()
    assert "batch_size = 2" in (d / "failed_attempts/config_1.cfg").read_text()


def test_a_stop_before_training_replaces_the_earlier_failed_record(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    with monkeypatch.context() as m:
        _patch_epoch(m, 1, "error")
        with pytest.raises(RuntimeError, match="disk full"):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    monkeypatch.setattr(train, "_gpu_available", lambda: False)
    with pytest.raises(TrainError, match="--device cpu"):
        run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="gpu")
    d = run_dir_for(tiny_cfg, ADAMW)
    assert "no GPU visible" in json.loads((d / "FAILED.json").read_text())["error"]
    assert "disk full" in json.loads((d / "failed_attempts/FAILED_1.json").read_text())["error"]


def test_non_finite_loss_writes_failed(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    _patch_epoch(monkeypatch, 2, "nan")
    with pytest.raises(TrainError, match="non-finite"):
        run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    d = run_dir_for(tiny_cfg, ADAMW)
    failed = json.loads((d / "FAILED.json").read_text())
    assert failed["context"]["epoch"] == 2 and failed["context"]["step"] == 4  # 3 steps per epoch
    assert (d / "checkpoint_last").exists() and not (d / "DONE.json").exists()


def test_checkpoint_round_trip_keeps_celo2_state(tiny_cfg, tmp_path):
    import jax
    import jax.numpy as jnp

    from model import init_variables
    from optim import build_optimizer
    from train import load_checkpoint, save_checkpoint

    v = init_variables(jax.random.key(0), (64, 64))
    tx, _ = build_optimizer(tiny_cfg, "celo2", 1e-3, 10)
    state = tx.init(v["params"])
    grads = jax.tree.map(lambda p: jnp.full_like(p, 0.01), v["params"])
    _, state = tx.update(grads, state, v["params"])  # non-trivial optimizer statistics
    save_checkpoint(tmp_path / "ck", v, state, 3)
    back = load_checkpoint(tmp_path / "ck", {"variables": v, "opt_state": tx.init(v["params"])})
    assert back["epoch"] == 3
    same = jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), {"variables": v, "opt_state": state},
                        {"variables": back["variables"], "opt_state": back["opt_state"]})
    assert all(jax.tree.leaves(same))


def test_gpu_required_unless_cpu(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    monkeypatch.setattr(train, "_gpu_available", lambda: False)
    with pytest.raises(TrainError, match="--device cpu"):
        run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="gpu")
