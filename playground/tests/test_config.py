import copy

import pytest

from config import ConfigError, config_diff, expand_runs, load_config, run_diff
from conftest import PLAYGROUND


def test_single_values_become_lists(cfg):
    assert cfg["run"]["arms"] == ["celo2", "adamw"] and cfg["run"]["seeds"] == [0]
    assert cfg["optim.celo2"]["lr"] == [1e-4]
    assert cfg["model"]["encoder_sha256"] == "b1d1d36f298c29c07afa9d5be76d888b01d174824177026613bbd64a26612d19"


def test_empty_encoder_sha256_is_none(tmp_cfg):
    assert load_config(tmp_cfg({"model": {"encoder_sha256": ""}}))["model"]["encoder_sha256"] is None


def test_lists_and_expand_runs(tmp_cfg):
    runs = expand_runs(load_config(tmp_cfg({"optim.celo2": {"lr": "1e-5, 1e-4"}, "run": {"seeds": "0, 1"}})))
    assert [(r.arm, r.lr, r.seed) for r in runs][:2] == [("celo2", 1e-5, 0), ("celo2", 1e-5, 1)]
    assert len(runs) == 6 and runs[0].name == "lr1e-05_seed0"


def test_unknown_key_and_section_raise(tmp_cfg):
    with pytest.raises(ConfigError, match="train.foo"):
        load_config(tmp_cfg({"train": {"foo": "1"}}))
    with pytest.raises(ConfigError, match="bar"):
        load_config(tmp_cfg({"bar": {"x": "1"}}))


def test_paths_resolve_against_config_dir(tmp_cfg, tmp_path, monkeypatch):
    path = tmp_cfg({})
    monkeypatch.chdir(tmp_path.parent)  # CWD elsewhere
    assert load_config(path)["optim.celo2"]["theta"] == path.parent / "celo2" / "theta.state"


def test_apply_xla_flags_adds_determinism_once(cfg, monkeypatch):
    import config
    monkeypatch.setattr(config, "_on_wsl", lambda: False, raising=False)
    monkeypatch.setenv("XLA_FLAGS", "--xla_foo=1")
    config.apply_xla_flags(cfg)
    config.apply_xla_flags(cfg)
    import os
    assert os.environ["XLA_FLAGS"] == "--xla_foo=1 --xla_gpu_deterministic_ops=true"


def test_apply_xla_flags_disables_vmm_once_under_wsl(cfg, monkeypatch):
    import config
    monkeypatch.setattr(config, "_on_wsl", lambda: True, raising=False)
    monkeypatch.setenv("XLA_FLAGS", "--xla_foo=1")
    cfg["train"]["deterministic"] = False  # the allocator flag does not depend on determinism
    config.apply_xla_flags(cfg)
    config.apply_xla_flags(cfg)
    import os
    assert os.environ["XLA_FLAGS"] == "--xla_foo=1 --xla_gpu_experimental_vmm_disabled=true"


def test_run_diff_ignores_the_sweep_lists_but_not_the_run_settings(cfg):
    from config import run_diff
    other = copy.deepcopy(cfg)
    other["run"]["seeds"] = [0, 1, 2]
    other["optim.celo2"]["lr"] = [1e-5, 1e-4]  # this run's own lr is in its folder name
    other["optim.celo2"]["mult_1d"] = 2.0  # the other arm's settings
    for section, key in (("data", "dir"), ("run", "results_dir"), ("optim.celo2", "theta")):
        other[section][key] = other[section][key].parent / "elsewhere"  # paths: identity is checked by hash
    assert run_diff(cfg, other, "adamw") == []
    assert run_diff(cfg, other, "celo2") == ["optim.celo2.mult_1d"]  # its theta path is ignored, not its settings
    other["train"]["epochs"] = 41
    other["optim.adamw"]["weight_decay"] = 0.0
    assert run_diff(cfg, other, "adamw") == ["optim.adamw.weight_decay", "train.epochs"]


def test_config_diff_names_keys(cfg):
    other = copy.deepcopy(cfg)
    other["train"]["epochs"] = 41
    assert config_diff(cfg, other) == ["train.epochs"]


def test_backup_dir_may_be_blank_or_a_path(tmp_cfg, tmp_path):
    assert load_config(tmp_cfg({"run": {"backup_dir": ""}}))["run"]["backup_dir"] is None
    assert load_config(tmp_cfg({"run": {"backup_dir": str(tmp_path / "b")}}))["run"]["backup_dir"] == tmp_path / "b"


def test_a_run_finished_before_backups_existed_still_matches_the_config(cfg):
    snapshot = load_config(PLAYGROUND / "runs/celo2/lr0.0001_seed0/config.cfg")
    assert snapshot["run"]["backup_dir"] is None
    assert run_diff(snapshot, cfg, "celo2") == []
