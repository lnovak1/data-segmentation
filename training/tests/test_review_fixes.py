"""Regression tests for the final whole-branch review findings (2026-10-17)."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dentseg.sweep_select import LRS, BudgetPlan, Job, final_jobs, replan

REPO = Path(__file__).resolve().parents[2]


# F1 — calibration must not need pre-trained gates
@pytest.mark.parametrize("arm", ["celo2_q2", "celo2_q3", "celo2_mlp"])
def test_calib_jobs_use_untrained_gates(arm, tmp_path, fake_theta, monkeypatch):
    import dentseg.optimizers.celo2 as celo2_module
    from dentseg import sweep_run
    from dentseg.optimizers import build_optimizer

    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    cfg = sweep_run.job_config(Job("calib", arm, 1e-4, 0, 1), tmp_path / "runs", tmp_path / "results", tmp_path)
    assert cfg["optim"]["gate"]["weights"] is None
    build_optimizer(torch.nn.Conv2d(3, 4, 3), cfg["optim"])  # no GateLoadError although gates/ does not exist


# F3 — gate hashes are pinned and enforced; hardware provenance is checked
def write_gate(gates, arm, seed=0):
    from dentseg.gates.quantum.circuit import QuantumGate
    d = gates / arm
    d.mkdir(parents=True, exist_ok=True)
    torch.save(QuantumGate(2, seed=seed).state_dict(), d / "phi.pt")
    import hashlib
    (d / "phi.sha256").write_text(hashlib.sha256((d / "phi.pt").read_bytes()).hexdigest() + "\n")
    return d


def test_gate_hash_pinned_and_enforced(tmp_path, monkeypatch):
    from dentseg import sweep_run
    from dentseg.gates.loading import GateLoadError, build_gate

    monkeypatch.chdir(tmp_path)
    write_gate(Path("gates"), "celo2_q2", seed=0)
    cfg = sweep_run.job_config(Job("screen", "celo2_q2", 1e-4, 0, 2), Path("runs"), Path("results"), tmp_path)
    pinned = json.loads(Path("results/gate_hashes.json").read_text())["celo2_q2"]
    assert cfg["optim"]["gate"]["sha256"] == pinned
    write_gate(Path("gates"), "celo2_q2", seed=1)  # pre-training silently re-run
    cfg = sweep_run.job_config(Job("final", "celo2_q2", 1e-4, 0, 2), Path("runs"), Path("results"), tmp_path)
    with pytest.raises(GateLoadError):
        build_gate(cfg["optim"]["gate"])


def test_hardware_provenance_checked(tmp_path, monkeypatch):
    from dentseg import sweep_run
    from dentseg.gates.quantum.fourier import save_coefficients

    monkeypatch.chdir(tmp_path)
    d = write_gate(Path("gates"), "celo2_q2")
    sha = (d / "phi.sha256").read_text().strip()
    hw = Path("results/quantum_hw/celo2_q2")
    hw.mkdir(parents=True)
    save_coefficients(hw / "fourier_hw.json", torch.zeros(9, dtype=torch.float64), {"source": "dry-run", "phi_sha256": sha})
    with pytest.raises(SystemExit, match="hardware"):
        sweep_run.check_hardware_provenance(Path("results"), "celo2_q2")
    save_coefficients(hw / "fourier_hw.json", torch.zeros(9, dtype=torch.float64), {"source": "hardware", "phi_sha256": "x"})
    with pytest.raises(SystemExit, match="phi"):
        sweep_run.check_hardware_provenance(Path("results"), "celo2_q2")
    save_coefficients(hw / "fourier_hw.json", torch.zeros(9, dtype=torch.float64), {"source": "hardware", "phi_sha256": sha})
    sweep_run.check_hardware_provenance(Path("results"), "celo2_q2")


def test_pretrain_refuses_resume_with_other_settings(synthetic_dataset, tmp_path, fake_theta, monkeypatch):
    import dentseg.optimizers.celo2 as celo2_module
    from dentseg.gates.pretrain import pretrain_gate

    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    cfg = {"kind": "quantum", "n_qubits": 2, "n_layers": 2, "weights": None}
    tiny = dict(crop=32, long_side=128, encoder_weights=None, device="cpu", batch_size=2)
    pretrain_gate(cfg, synthetic_dataset, tmp_path / "g", episodes=1, steps=2, **tiny)
    with pytest.raises(ValueError, match="settings"):
        pretrain_gate(cfg, synthetic_dataset, tmp_path / "g", episodes=2, steps=5, **tiny)


# F4 — the expert labels can never be silently missing
def test_configured_missing_expert_file_raises(tmp_path):
    from dentseg.data.expert import load_expert
    with pytest.raises(FileNotFoundError):
        load_expert(tmp_path / "typo.json", {})


def test_final_requires_expert_export(tmp_path, synthetic_dataset):
    from conftest import write_coco_export

    from dentseg import sweep_run
    cfg = {"eval": {"expert_coco": None, "expert_label_map": {}}}
    with pytest.raises(SystemExit, match="expert"):
        sweep_run.expert_check(cfg, synthetic_dataset, allow_missing=False)
    assert sweep_run.expert_check(cfg, synthetic_dataset, allow_missing=True) == 0
    test_ids = json.loads((synthetic_dataset / "splits.json").read_text())["test"]
    coco = write_coco_export(tmp_path / "e.json", synthetic_dataset, test_ids[:1])
    cfg = {"eval": {"expert_coco": str(coco), "expert_label_map": {"Cárie": "decay"}}}
    assert sweep_run.expert_check(cfg, synthetic_dataset, allow_missing=False) == 1


# F5 — final jobs run seed by seed, q3 last within each seed
def screen_rows(arm, lrs, dice=0.3):
    return [{"stage": "screen", "optimizer": arm, "lr": str(lr), "seed": "0", "best_val_dice": str(dice),
             "total_seconds": "100", "epochs": "20"} for lr in lrs]


def test_final_jobs_seed_major_q3_last():
    plan = BudgetPlan(10, 3, LRS, False, 1.0, (), {})
    rows = sum((screen_rows(a, LRS) for a in ("adamw", "celo2", "celo2_q2", "celo2_q3", "celo2_mlp")), [])
    jobs = final_jobs(plan, rows)
    assert [j.seed for j in jobs] == sorted(j.seed for j in jobs)
    for seed in range(3):
        arms = [j.arm for j in jobs if j.seed == seed]
        assert arms[-1] == "celo2_q3" and set(arms) == {"adamw", "celo2", "celo2_q2", "celo2_q3", "celo2_mlp",
                                                        "celo2_qibm"}


# F6 — no per-step host round-trips in the optimizer step
def test_no_host_sync_in_gated_step(fake_theta, monkeypatch):
    from dentseg.gates.quantum.circuit import QuantumGate
    from dentseg.optimizers.gated_celo2 import GatedCelo2

    p = torch.nn.Parameter(torch.randn(8, 4, 3, 3))
    opt = GatedCelo2([p], lr=1e-3, theta=fake_theta, gate=QuantumGate(2))
    p.grad = torch.randn_like(p)
    opt.step()  # first step may build caches

    def forbid(*a, **k):
        raise AssertionError("host round-trip inside optimizer.step")

    p.grad = torch.randn_like(p)
    for name in ("item", "__float__", "__int__"):
        monkeypatch.setattr(torch.Tensor, name, forbid)
    real_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", forbid)
    opt.step()
    monkeypatch.setattr(torch, "tensor", real_tensor)
    monkeypatch.undo()
    stats = opt.stats()
    assert 0 <= stats["s_mean"] <= 2 and stats["s_std"] >= 0


# F7 — detection AP uses low-threshold components; P/R/F1 stay at 0.5
def test_ap_uses_low_threshold_components():
    from dentseg.data.voc import Box
    from dentseg.evaluate import AP_THRESHOLD, image_detections

    prob = np.zeros((40, 40), np.float32)
    prob[5:15, 5:15] = 0.3   # a real lesion found only at low confidence
    prob[25:35, 25:35] = 0.9
    gts = [Box("g0", 5, 5, 15, 15), Box("g1", 25, 25, 35, 35)]
    det = image_detections(prob, gts)
    assert AP_THRESHOLD == 0.05
    assert det["iou50"]["tp"] == 1 and det["iou50"]["fn"] == 1          # thresholded at 0.5
    assert sum(det["iou50"]["ap_flags"]) == 2 and len(det["iou50"]["ap_scores"]) == 2  # AP sees both


# m1 — test evaluation is idempotent and aggregate keeps one final row per run
def test_test_evaluation_refuses_second_time(trained_run):
    from dentseg.evaluate import evaluate_run
    evaluate_run(trained_run, "test", allow_test=True)
    with pytest.raises(FileExistsError):
        evaluate_run(trained_run, "test", allow_test=True)


def test_final_rows_filtered_and_deduplicated():
    from dentseg.analysis import final_rows
    rows = [{"run_dir": "a", "stage": "final", "box_dice_micro": "0.1"},
            {"run_dir": "a", "stage": "final", "box_dice_micro": "0.2"},
            {"run_dir": "b", "stage": "smoke", "box_dice_micro": "0.3"}]
    assert final_rows(rows) == [{"run_dir": "a", "stage": "final", "box_dice_micro": "0.2"}]


# m2 — the index row is written before DONE.json
def test_index_row_written_before_done(synthetic_dataset, tmp_path, monkeypatch):
    from conftest import _train_synthetic
    real = Path.write_text

    def failing(self, *a, **k):
        if self.name == "DONE.json":
            raise OSError("crash")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", failing)
    with pytest.raises(OSError):
        _train_synthetic(synthetic_dataset, tmp_path)
    with open(tmp_path / "results/index.csv") as f:
        assert len(list(csv.DictReader(f))) == 1


# m3 — replan only uses screen and final rows
def test_replan_ignores_other_stages():
    plan = BudgetPlan(60, 5, LRS, False, 40.0, (), {a: 60.0 for a in ("adamw", "celo2", "celo2_q2", "celo2_q3",
                                                                         "celo2_mlp")})
    smoke = [{"stage": "smoke", "optimizer": "celo2", "total_seconds": str(10 ** 7), "epochs": "1"}]
    assert replan(plan, smoke, pretrain_hours=6).cuts == ()


# m4 — a diverged run stops early and says so
def test_nan_loss_stops_training(synthetic_dataset, tmp_path, monkeypatch):
    import dentseg.train
    from conftest import _train_synthetic

    monkeypatch.setattr(dentseg.train.DiceBCELoss, "forward",
                        lambda self, logits, target, valid=None: logits.sum() * float("nan"))
    run_dir = _train_synthetic(synthetic_dataset, tmp_path, ["train.epochs=3"])
    done = json.loads((run_dir / "DONE.json").read_text())
    assert done["diverged"] is True and done["steps"] == 1
