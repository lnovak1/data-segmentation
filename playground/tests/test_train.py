import csv
import json

import numpy as np
import pytest

import train
from config import RunSpec, load_config
from data import TrainLoader
from train import TrainError, run, run_dir_for

pytestmark = pytest.mark.slow
ADAMW = RunSpec("adamw", 1e-3, 0)


def _epochs(run_dir):
    with (run_dir / "epochs.csv").open(newline="") as f:
        return [int(r["epoch"]) for r in csv.DictReader(f)]


def _patch_epoch(monkeypatch, at_epoch, change):
    """Make ``TrainLoader.epoch(at_epoch)`` misbehave: ``change`` is "interrupt" or "nan"."""
    original = TrainLoader.epoch

    def patched(self, e):
        if e == at_epoch and change == "interrupt":
            raise KeyboardInterrupt
        for images, masks in original(self, e):
            yield (images * np.nan if e == at_epoch else images), masks

    monkeypatch.setattr(TrainLoader, "epoch", patched)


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


def test_done_run_is_skipped(tiny_cfg, tiny_data_dir, cfg_path):
    d = run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    mtime = (d / "epochs.csv").stat().st_mtime_ns
    assert run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu") == d
    assert (d / "epochs.csv").stat().st_mtime_ns == mtime


def test_resume_after_interruption(tiny_cfg, tiny_data_dir, cfg_path, monkeypatch):
    with monkeypatch.context() as m:
        _patch_epoch(m, 2, "interrupt")
        with pytest.raises(KeyboardInterrupt):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    d = run_dir_for(tiny_cfg, ADAMW)
    assert _epochs(d) == [1] and not (d / "DONE.json").exists()
    run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    assert _epochs(d) == [1, 2] and (d / "DONE.json").exists()


def test_resume_refuses_changed_config(tiny_cfg, tiny_data_dir, cfg_path, tmp_cfg, monkeypatch):
    with monkeypatch.context() as m:
        _patch_epoch(m, 2, "interrupt")
        with pytest.raises(KeyboardInterrupt):
            run(tiny_cfg, ADAMW, config_path=cfg_path, data_dir=tiny_data_dir, device="cpu")
    edited = tmp_cfg({"model": {"pretrained": "false"}, "data": {"crop": "64"},
                      "train": {"batch_size": "2", "eval_batch_size": "4", "epochs": "3"}})
    with pytest.raises(TrainError, match="train.epochs"):
        run(load_config(edited), ADAMW, config_path=edited, data_dir=tiny_data_dir, device="cpu")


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
