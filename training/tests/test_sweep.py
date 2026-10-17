"""Tests for the budgeted six-arm sweep (dentseg.sweep_select, dentseg.sweep_run)."""
import json

import pytest

from dentseg import sweep_run
from dentseg.sweep_select import (ARMS, LRS, BudgetError, Job, final_jobs, plan_budget, qibm_source, replan,
                                  run_dir_for, screen_jobs)

ALL = {a: 60.0 for a in ARMS}


def screen_rows(arm, dice_by_lr):
    return [{"stage": "screen", "optimizer": arm, "lr": str(lr), "seed": "0", "best_val_dice": str(d),
             "total_seconds": "100", "epochs": "20"} for lr, d in dice_by_lr.items()]


def celo2_done(best_index=3):
    return screen_rows("celo2", {lr: (0.5 if i == best_index else 0.1) for i, lr in enumerate(LRS)})


def test_plan_fits_without_cuts():
    plan = plan_budget(ALL, pretrain_hours=6)
    assert (plan.epochs, plan.final_seeds, len(plan.screen_lrs), plan.drop_q3, plan.cuts) == (60, 5, 7, False, ())
    assert plan.projected_hours <= 120


def hours_for(epoch_s, cuts_wanted):
    """Find per-epoch seconds such that exactly the wanted cuts are needed (search upward)."""
    for t in range(60, 4000, 5):
        plan = plan_budget({a: float(t) for a in ARMS}, pretrain_hours=6)
        if plan.cuts == cuts_wanted:
            return plan
    raise AssertionError(cuts_wanted)


def test_plan_applies_cuts_in_order():
    p1 = hours_for(None, ("seeds_5_to_3",))
    assert p1.final_seeds == 3 and len(p1.screen_lrs) == 7 and not p1.drop_q3
    p2 = hours_for(None, ("seeds_5_to_3", "screen_7_to_5"))
    assert p2.final_seeds == 3 and len(p2.screen_lrs) == 5 and not p2.drop_q3
    p3 = hours_for(None, ("seeds_5_to_3", "screen_7_to_5", "drop_q3"))
    assert p3.drop_q3 and all(p.epochs >= 30 for p in (p1, p2, p3))


def test_plan_never_cuts_core_arms():
    for t in (60, 600, 1200):
        try:
            plan = plan_budget({a: float(t) for a in ARMS}, pretrain_hours=6)
        except BudgetError:
            continue
        rows = celo2_done() + screen_rows("adamw", {lr: 0.3 for lr in plan.screen_lrs})
        for arm in ("celo2_q2", "celo2_q3", "celo2_mlp"):
            rows += screen_rows(arm, {lr: 0.4 for lr in LRS[2:5]})
        arms = {j.arm for j in final_jobs(plan, rows)}
        assert {"celo2_q2", "celo2_mlp", "celo2_qibm", "celo2", "adamw"} <= arms


def test_budget_error_when_impossible():
    with pytest.raises(BudgetError):
        plan_budget({a: 100000.0 for a in ARMS}, pretrain_hours=6)


def test_gate_screen_neighbours_and_edges():
    plan = plan_budget(ALL, pretrain_hours=6)
    for best, expected in ((3, LRS[2:5]), (0, LRS[0:3]), (6, LRS[4:7])):
        lrs = sorted(j.lr for j in screen_jobs(plan, celo2_done(best), "celo2_q2"))
        assert lrs == sorted(expected)


def test_gate_screen_requires_celo2_done():
    plan = plan_budget(ALL, pretrain_hours=6)
    with pytest.raises(RuntimeError, match="celo2 screen must finish first"):
        screen_jobs(plan, celo2_done()[:3], "celo2_mlp")
    assert len(screen_jobs(plan, [], "celo2")) == 7 and len(screen_jobs(plan, [], "adamw")) == 7


def test_qibm_source_and_lr():
    plan = plan_budget(ALL, pretrain_hours=6)
    rows = celo2_done() + screen_rows("adamw", {lr: 0.3 for lr in LRS})
    rows += screen_rows("celo2_q2", {LRS[2]: 0.40, LRS[3]: 0.45, LRS[4]: 0.41})
    rows += screen_rows("celo2_q3", {LRS[2]: 0.47, LRS[3]: 0.42, LRS[4]: 0.41})
    rows += screen_rows("celo2_mlp", {LRS[2]: 0.40, LRS[3]: 0.40, LRS[4]: 0.41})
    assert qibm_source(rows, plan) == "celo2_q3"
    qibm = [j for j in final_jobs(plan, rows) if j.arm == "celo2_qibm"]
    assert len(qibm) == 5 and {j.lr for j in qibm} == {LRS[2]}
    assert {j.lr for j in final_jobs(plan, rows) if j.arm == "celo2_mlp"} == {LRS[4]}
    assert {j.lr for j in final_jobs(plan, rows) if j.arm == "adamw"} == {LRS[0]}  # all tied → lowest lr
    dropped = replace_drop(plan)
    assert qibm_source(rows, dropped) == "celo2_q2"


def replace_drop(plan):
    from dataclasses import replace
    return replace(plan, drop_q3=True)


def test_replan_applies_next_cut_when_slow():
    plan = plan_budget(ALL, pretrain_hours=6)
    slow = [{"stage": "screen", "optimizer": a, "lr": "1e-4", "seed": "0", "total_seconds": str(20 * 220),
             "epochs": "20", "best_val_dice": "0.1"} for a in ARMS]
    new = replan(plan, slow, pretrain_hours=6)  # 220 s/epoch: 5 seeds do not fit at E=60, 3 seeds do
    assert new.cuts == ("seeds_5_to_3",) and new.final_seeds == 3 and new.epochs == plan.epochs
    with pytest.raises(BudgetError):
        replan(plan, [dict(r, total_seconds=str(20 * 2000)) for r in slow], pretrain_hours=6)


def test_resume_skips_done_and_restarts_partial(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sweep_run, "train", lambda cfg, run_dir, stage: calls.append(run_dir) or
                        (run_dir.mkdir(parents=True, exist_ok=True), (run_dir / "DONE.json").write_text("{}")))
    done = Job("screen", "celo2", LRS[0], 0, 6)
    partial = Job("screen", "celo2", LRS[1], 0, 6)
    d = run_dir_for(tmp_path / "runs", done)
    d.mkdir(parents=True)
    (d / "DONE.json").write_text("{}")
    p = run_dir_for(tmp_path / "runs", partial)
    p.mkdir(parents=True)
    (p / "stale.txt").write_text("x")
    for job in (done, partial):
        sweep_run.run_job(job, runs_dir=tmp_path / "runs", results_dir=tmp_path / "results",
                          data_root=tmp_path / "data")
    assert calls == [p] and not (p / "stale.txt").exists()


def test_job_config_for_qibm_points_at_source(tmp_path):
    hw = tmp_path / "results" / "quantum_hw" / "celo2_q3"
    hw.mkdir(parents=True)
    (hw / "fourier_hw.json").write_text("{}")
    job = Job("final", "celo2_qibm", LRS[3], 1, 60)
    cfg = sweep_run.job_config(job, tmp_path / "runs", tmp_path / "results", tmp_path / "data", qibm_source="celo2_q3")
    assert cfg["optim"]["gate"]["coefficients"].endswith("quantum_hw/celo2_q3/fourier_hw.json")
    assert cfg["optim"]["lr"] == LRS[3] and cfg["optim"]["weight_decay"] == 0.1 and cfg["train"]["seed"] == 1
    assert cfg["train"]["epochs"] == 60 and json.dumps(cfg)
    assert cfg["optim"]["gate"]["sha256"] == json.loads((tmp_path / "results/gate_hashes.json").read_text())[
        "celo2_qibm:celo2_q3"]
