"""The study config (spec §10): strict parsing, run identity, XLA flags."""

import copy
import os

import pytest
from conftest import REPO

from segstudy import config
from segstudy.config import ConfigError, config_diff, config_sha256, load_config, run_diff, run_identity


def test_shipped_config_matches_spec(cfg):
    assert cfg["train"]["max_steps"] == 12500 and cfg["train"]["eval_every"] == 1250
    assert cfg["train"]["batch_size"] == 8 and cfg["train"]["eval_batch_size"] == 16
    assert cfg["screen"]["lrs"] == [1e-5, 3e-5, 1e-4, 3e-4, 1e-3] and cfg["screen"]["max_extensions"] == 2
    assert cfg["data"]["pool_seed"] == 20261107 and cfg["data"]["pool_size"] == 20000 and cfg["data"]["n_folds"] == 5
    assert cfg["data"]["phash_max_distance"] == 8 and cfg["data"]["feature_min_cosine"] == 0.95
    assert cfg["data"]["flickr_max_id_gap"] == 2_000_000 and cfg["data"]["flickr_min_cosine"] == 0.85
    assert cfg["study"]["manifest"] == REPO / "manifests" / "coco_person_v1.json"
    assert cfg["optim.celo2"]["weight_decay"] == cfg["optim.adamw"]["weight_decay"] == 0.1
    assert cfg["model"]["encoder_sha256"] == "b1d1d36f298c29c07afa9d5be76d888b01d174824177026613bbd64a26612d19"


def test_shipped_config_gives_elo_celo2_its_authors_recipe(cfg):  # D40
    elo = cfg["optim.elo_celo2"]
    assert elo == {
        "weight_decay": 0.1,
        "mult_1d": 20.0,
        "clip_norm": 1.0,
        "bias_correction": True,
        "theta_sha256": "e2d9b3ed9a7454247aaeabe927ae4414904900baf44713a6ee8c6b730399f2cd",
    }


def test_adding_the_third_arm_keeps_the_finished_arms_run_identity(cfg):
    """The Celo2 and AdamW runs of protocol-v1 recorded these fingerprints; a resume or a test evaluation of
    them must still be accepted after ``[optim.elo_celo2]`` joined the config (D39)."""
    assert config_sha256(cfg, "celo2") == "76408782d46c0c5e63c89f5cb9aa743e925fb49a0e96937768aed2587a423e75"
    assert config_sha256(cfg, "adamw") == "3c243c1a89d6c48c57b02678dfced6e37bfa6cfb4011438835166bc82a4c1ffc"
    assert set(run_identity(cfg, "elo_celo2")) & {"optim.celo2", "optim.adamw", "optim.elo_celo2"} == {
        "optim.elo_celo2"
    }


def test_adding_the_fourth_arm_keeps_the_other_arms_run_identity(cfg):
    """The runs of the three finished arms recorded these fingerprints; a resume or a test evaluation of them
    must still be accepted after ``[optim.quant_elo_celo2]`` joined the config (D43)."""
    assert config_sha256(cfg, "celo2") == "76408782d46c0c5e63c89f5cb9aa743e925fb49a0e96937768aed2587a423e75"
    assert config_sha256(cfg, "adamw") == "3c243c1a89d6c48c57b02678dfced6e37bfa6cfb4011438835166bc82a4c1ffc"
    assert config_sha256(cfg, "elo_celo2") == "7fa5592d04851e05bd77332271092023917677a0be091c03e1e5b1aed0d77789"
    optim_sections = {s for s in run_identity(cfg, "quant_elo_celo2") if s.startswith("optim.")}
    assert optim_sections == {"optim.quant_elo_celo2"}


def test_quant_arm_differs_from_elo_celo2_only_in_its_weights_and_layer(cfg):  # D43
    q, e = cfg["optim.quant_elo_celo2"], cfg["optim.elo_celo2"]
    assert {k: v for k, v in q.items() if k != "theta_sha256"} == {k: v for k, v in e.items() if k != "theta_sha256"}
    assert q["theta_sha256"] == "5df17eb2397e827cf608c035b5ca3f39aec1e703a7f18d455fada2bd191b28d6"  # D45
    assert config.ARMS == ("celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")


def test_unknown_key_and_section_raise(tmp_cfg):
    with pytest.raises(ConfigError, match=r"train\.foo"):
        load_config(tmp_cfg({"train": {"foo": "1"}}))
    with pytest.raises(ConfigError, match="bar"):
        load_config(tmp_cfg({"bar": {"x": "1"}}))


def test_wrong_type_and_rules_raise(tmp_cfg):
    with pytest.raises(ConfigError, match=r"train\.max_steps"):
        load_config(tmp_cfg({"train": {"max_steps": "many"}}))
    with pytest.raises(ConfigError, match="eval_every"):
        load_config(tmp_cfg({"train": {"eval_every": "1000"}}))  # 12500 is not a multiple of 1000
    with pytest.raises(ConfigError, match="image_size"):
        load_config(tmp_cfg({"data": {"image_size": "500"}}))
    with pytest.raises(ConfigError, match="matmul_precision"):
        load_config(tmp_cfg({"train": {"matmul_precision": "fast"}}))


def test_paths_resolve_against_the_repository_root(tmp_cfg, tmp_path, monkeypatch):
    path = tmp_cfg({})
    monkeypatch.chdir(tmp_path.parent)
    assert load_config(path)["study"]["manifest"] == tmp_path / "manifests" / "coco_person_v1.json"


def test_identity_ignores_screen_manifest_only_keys_and_the_other_arm(tmp_cfg):
    a = load_config(tmp_cfg({}))
    b = load_config(
        tmp_cfg(
            {
                "screen": {"lrs": "1e-4"},
                "data": {"pool_size": "10", "phash_max_distance": "4"},
                "study": {"manifest": "elsewhere.json"},
                "optim.celo2": {"mult_1d": "2.0"},
            }
        )
    )
    assert config_sha256(a, "adamw") == config_sha256(b, "adamw") and run_diff(a, b, "adamw") == []
    assert run_diff(a, b, "celo2") == ["optim.celo2.mult_1d"]
    c = load_config(tmp_cfg({"train": {"batch_size": "4"}}))
    assert config_sha256(a, "adamw") != config_sha256(c, "adamw") and run_diff(a, c, "adamw") == ["train.batch_size"]
    assert "optim.celo2" not in run_identity(a, "adamw") and "screen" not in run_identity(a, "adamw")


def test_config_diff_names_keys(cfg):
    other = copy.deepcopy(cfg)
    other["train"]["max_steps"] = 41
    assert config_diff(cfg, other) == ["train.max_steps"]


def test_apply_xla_flags_adds_determinism_once(cfg, monkeypatch):
    monkeypatch.setattr(config, "_on_wsl", lambda: False)
    monkeypatch.setenv("XLA_FLAGS", "--xla_foo=1")
    config.apply_xla_flags(cfg)
    config.apply_xla_flags(cfg)
    assert os.environ["XLA_FLAGS"] == "--xla_foo=1 --xla_gpu_deterministic_ops=true"


def test_apply_xla_flags_disables_vmm_once_under_wsl(cfg, monkeypatch):
    monkeypatch.setattr(config, "_on_wsl", lambda: True)
    monkeypatch.setenv("XLA_FLAGS", "--xla_foo=1")
    cfg["train"]["deterministic"] = False  # the allocator flag does not depend on determinism
    config.apply_xla_flags(cfg)
    config.apply_xla_flags(cfg)
    assert os.environ["XLA_FLAGS"] == "--xla_foo=1 --xla_gpu_experimental_vmm_disabled=true"
