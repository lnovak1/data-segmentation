"""Tests for the article's tables and statistics (dentseg.analysis) and the aggregate CLI."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats

from dentseg.analysis import (bootstrap_diff_ci, cost_table, final_table, flatness_table, hardware_table,
                              paired_tests, sensitivity_table)
from dentseg.metrics import PixelCounts, dice

REPO = Path(__file__).resolve().parents[2]
ARMS = ["adamw", "celo2", "celo2_q2", "celo2_mlp", "celo2_qibm"]


def test_rows():
    rows = []
    for k, arm in enumerate(ARMS):
        for seed in range(5):
            rows.append({"optimizer": arm, "seed": str(seed), "stage": "final", "run_dir": f"r/{arm}/{seed}",
                         "box_dice_micro": str(0.4 + 0.01 * k + 0.001 * seed), "expert_dice_micro": "",
                         "ap_iou30_box": str(0.3 + 0.01 * k), "ap_iou50_box": str(0.2)})
    return rows


def test_final_table_mean_std():
    table = {r["arm"]: r for r in final_table(test_rows())}
    assert table["celo2"]["n_seeds"] == 5
    assert table["celo2"]["box_dice_micro_mean"] == pytest.approx(0.412)
    assert table["celo2"]["box_dice_micro_std"] == pytest.approx(np.std([0.41 + 0.001 * s for s in range(5)], ddof=1))
    assert np.isnan(table["celo2"]["expert_dice_micro_mean"])


def test_paired_tests_match_scipy_and_skip_missing():
    out = {(r["a"], r["b"]): r for r in paired_tests(test_rows(), "box_dice_micro")}
    r = out[("celo2_q2", "celo2")]
    a = [0.42 + 0.001 * s for s in range(5)]
    b = [0.41 + 0.001 * s for s in range(5)]
    assert r["wilcoxon_p"] == pytest.approx(stats.wilcoxon(a, b, method="exact").pvalue)
    assert r["ttest_p"] == pytest.approx(stats.ttest_rel(a, b).pvalue, nan_ok=True)
    assert r["n_pairs"] == 5 and "0.0625" in r["note"]
    assert "missing" in out[("celo2_q3", "celo2")]["note"]


def test_bootstrap_ci_deterministic_and_covers_truth():
    rng = np.random.default_rng(0)
    a = [PixelCounts(int(t), int(f), int(n), 0) for t, f, n in rng.integers(10, 100, size=(50, 3))]
    b = [PixelCounts(c.tp, c.fp + 5, c.fn, 0) for c in a]
    ci = bootstrap_diff_ci(a, b, n_boot=2000, seed=1)
    assert ci == bootstrap_diff_ci(a, b, n_boot=2000, seed=1)
    point = dice(sum(a, PixelCounts(0, 0, 0, 0))) - dice(sum(b, PixelCounts(0, 0, 0, 0)))
    assert ci[0] <= point <= ci[1] and ci[0] > 0


def build_tree(root: Path) -> dict:
    """A miniature results/runs/gates/quantum_hw tree shaped like a finished study."""
    results, runs, gates = root / "results", root / "runs", root / "gates"
    results.mkdir(parents=True)
    index, tests = [], []
    for k, arm in enumerate(ARMS):
        for lr in (1e-4, 2e-4):
            index.append({"run_dir": f"runs/screen/{arm}/lr{lr}", "stage": "screen", "optimizer": arm, "lr": lr,
                          "weight_decay": 0.1, "seed": 0, "epochs": 2, "best_epoch": 1, "best_val_dice": 0.3 + k / 100,
                          "final_val_dice": 0.3, "total_seconds": 10})
        for seed in range(3):
            run = runs / "final" / arm / f"seed{seed}"
            run.mkdir(parents=True)
            (run / "config.yaml").write_text(yaml.safe_dump({"optim": {"arm": arm}}))
            with (run / "test_per_image.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "label_set", "tp", "fp", "fn", "tn"])
                for img in ("a", "b", "c"):
                    w.writerow([img, "box", 50 + k + seed, 10, 10, 1000])
            (run / "steps.csv").write_text("step,fwd_bwd_ms,opt_step_ms\n1,10,2\n2,11,3\n")
            (run / "system.csv").write_text("epoch,peak_mem_mb,images_per_sec\n0,1000,5\n")
            (run / "epochs.csv").write_text("epoch,val_dice\n0,0.2\n1,0.3\n")
            (run / "flatness.json").write_text(json.dumps({"trace_mean": 10.0 + seed, "trace_sem": 1}))
            if arm.startswith("celo2_") and arm != "celo2_qibm":
                np.savez(run / "gate_hist.npz", **{f"f{p:03d}__encoder.conv1.weight": np.ones(40) for p in (0, 50, 100)})
            tests.append({"run_dir": str(run), "stage": "final", "optimizer": arm, "lr": 1e-4, "weight_decay": 0.1,
                          "seed": seed, "split": "test", "box_dice_micro": 0.4 + k / 100 + seed / 1000,
                          "expert_dice_micro": "", "expert_n_images": 0, "ap_iou30_box": 0.3, "ap_iou50_box": 0.2,
                          "evaluated_at": "now"})
    for name, rows in (("index.csv", index), ("test_index.csv", tests)):
        with (results / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    hw = results / "quantum_hw" / "celo2_q2"
    hw.mkdir(parents=True)
    (hw / "transpile.json").write_text(json.dumps({"backend": "ibm_fez", "physical_qubits": [3, 4], "cz_count": 2,
                                                  "depth": 9}))
    (hw / "calibration.json").write_text(json.dumps({"qubits": {"3": {"t1": 1e-4, "t2": 8e-5, "readout_error": 0.01},
                                                               "4": {"t1": 2e-4, "t2": 9e-5, "readout_error": 0.02}},
                                                    "two_qubit_errors": {"cz[3, 4]": 0.003}}))
    (hw / "job.json").write_text(json.dumps({"job_id": "abc", "backend": "ibm_fez"}))
    (hw / "fourier_hw.json").write_text(json.dumps({"coefficients": [0] * 9, "meta": {"fit": {
        "r2": 0.98, "rmse_vs_reference": 0.03, "coef_l2_distance": 0.05}}}))
    np.save(hw / "grid.npy", np.zeros((256, 2)))
    np.save(hw / "z_hw.npy", np.linspace(-1, 1, 256))
    for arm in ("celo2_q2", "celo2_mlp"):
        (gates / arm).mkdir(parents=True)
        (gates / arm / "pretrain_log.csv").write_text("episode,step,loss,hyper_J,hypergrad_norm,s_mean,s_std\n"
                                                      "0,0,1.0,,,1.0,0.1\n0,1,0.9,-0.1,0.5,1.0,0.1\n")
    (results / "budget_log.json").write_text(json.dumps([{"event": "plan", "plan": {"cuts": []}}]))
    return {"results": results, "runs": runs, "gates": gates}


def test_hardware_table_reads_fit_reports(tmp_path):
    tree = build_tree(tmp_path)
    (row,) = hardware_table([tree["results"] / "quantum_hw" / "celo2_q2"])
    assert row["arm"] == "celo2_q2" and row["cz_count"] == 2 and row["r2"] == 0.98
    assert row["t1_median_us"] == pytest.approx(150.0) and row["cz_error_median"] == 0.003


def test_tables_from_run_dirs(tmp_path):
    tree = build_tree(tmp_path)
    run_dirs = sorted((tree["runs"] / "final").glob("*/*"))
    cost = {r["arm"]: r for r in cost_table(run_dirs)}
    assert cost["celo2"]["opt_step_ms_median"] == 2.5 and cost["celo2"]["peak_mem_mb_max"] == 1000
    flat = {r["arm"]: r for r in flatness_table(run_dirs)}
    assert flat["adamw"]["trace_mean_mean"] == pytest.approx(11.0)
    with open(tree["results"] / "index.csv") as f:
        assert len(sensitivity_table(list(csv.DictReader(f)))) == 10


def test_aggregate_cli_writes_all_outputs(tmp_path):
    tree = build_tree(tmp_path)
    spec = importlib.util.spec_from_file_location("aggregate", REPO / "training/scripts/aggregate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "report"
    module.main(["--results", str(tree["results"]), "--runs", str(tree["runs"]), "--gates", str(tree["gates"]),
                 "--out", str(out)])
    for name in ("final_test.csv", "paired_tests.csv", "bootstrap_ci.csv", "sensitivity.csv", "cost.csv",
                 "flatness.csv", "hardware.csv", "sensitivity.png", "learning_curves.png", "cost.png",
                 "gate_histograms.png", "hardware_vs_sim.png", "pretrain_curves.png", "report.md"):
        assert (out / name).exists(), name
    assert "results/test_index.csv" in (out / "report.md").read_text()
