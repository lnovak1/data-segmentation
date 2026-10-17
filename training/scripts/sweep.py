"""The study's budgeted sweep (run from the repository root, on the training PC, in tmux).

    python training/scripts/sweep.py calib                      # 1 epoch per arm: seconds per epoch
    python training/scripts/sweep.py plan --pretrain-hours 6    # choose epochs/cuts within 120 h
    python training/scripts/sweep.py screen                     # celo2, then gate arms, then adamw
    python training/scripts/sweep.py replan --pretrain-hours H  # re-project with measured times
    python training/scripts/sweep.py final                      # final seeds + one test evaluation each
    python training/scripts/sweep.py status

Every command is resumable: finished runs (``DONE.json``) are skipped, an interrupted run is
restarted. The plan lives in ``results/budget_plan.json``; every planning decision and cut
is appended to ``results/budget_log.json``. See :mod:`dentseg.sweep_select` for the rules.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

from dentseg.sweep_run import check_hardware_provenance, expert_check, finish_final_run, job_config, run_job
from dentseg.sweep_select import (ARMS, GATE_ARMS, HW_ARM, BudgetPlan, calib_jobs, final_jobs, plan_budget,
                                  qibm_source, replan, run_dir_for, screen_jobs)


def read_index(results: Path) -> list[dict]:
    path = results / "index.csv"
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def log_budget(results: Path, event: str, plan: BudgetPlan) -> None:
    results.mkdir(parents=True, exist_ok=True)
    (results / "budget_plan.json").write_text(json.dumps(plan.as_dict(), indent=1))
    log_path = results / "budget_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    log.append({"at": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, "plan": plan.as_dict()})
    log_path.write_text(json.dumps(log, indent=1))
    print(f"{event}: E={plan.epochs}, seeds={plan.final_seeds}, screen lrs={len(plan.screen_lrs)}, "
          f"drop_q3={plan.drop_q3}, projected {plan.projected_hours} h, cuts={list(plan.cuts) or 'none'}")


def load_plan(results: Path) -> BudgetPlan:
    path = results / "budget_plan.json"
    if not path.exists():
        raise SystemExit("no budget plan yet: run `sweep.py calib` and `sweep.py plan` first")
    return BudgetPlan.from_dict(json.loads(path.read_text()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["calib", "plan", "screen", "replan", "final", "status"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    parser.add_argument("--pretrain-hours", type=float, default=6.0)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra config overrides")
    parser.add_argument("--no-expert", action="store_true",
                        help="final stage without the expert COCO export (box labels only) — deliberate choice")
    args = parser.parse_args(argv)
    common = dict(runs_dir=args.runs, results_dir=args.results, data_root=args.data, extra=args.set)

    if args.command == "calib":
        for job in calib_jobs():
            run_job(job, **common)
    elif args.command == "plan":
        rows = [r for r in read_index(args.results) if r["stage"] == "calib"]
        seconds = {r["optimizer"]: float(r["total_seconds"]) / max(1, int(r["epochs"])) for r in rows}
        missing = sorted(set(ARMS) - set(seconds))
        if missing:
            raise SystemExit(f"calibration missing for {missing}: run `sweep.py calib`")
        log_budget(args.results, "plan", plan_budget(seconds, args.pretrain_hours))
    elif args.command == "replan":
        rows = read_index(args.results)
        log_budget(args.results, "replan", replan(load_plan(args.results), rows, args.pretrain_hours))
    elif args.command == "screen":
        plan = load_plan(args.results)
        for job in screen_jobs(plan, read_index(args.results), "celo2"):
            run_job(job, **common)
        for arm in GATE_ARMS:
            if arm == "celo2_q3" and plan.drop_q3:
                continue
            for job in screen_jobs(plan, read_index(args.results), arm):
                run_job(job, **common)
        for job in screen_jobs(plan, read_index(args.results), "adamw"):
            run_job(job, **common)
    elif args.command == "final":
        plan = load_plan(args.results)
        rows = read_index(args.results)
        source = qibm_source(rows, plan)
        check_hardware_provenance(args.results, source)
        jobs = final_jobs(plan, rows)
        n_expert = expert_check(job_config(jobs[0], args.runs, args.results, args.data, extra=args.set), args.data,
                                allow_missing=args.no_expert)
        print(f"final stage: {len(jobs)} runs, seed by seed; expert-annotated test images: {n_expert}; "
              f"celo2_qibm uses the hardware gate of {source}")
        for job in jobs:
            if job.seed >= plan.final_seeds or (job.arm == "celo2_q3" and plan.drop_q3):
                continue  # cut by a replan during this stage
            run_dir = run_job(job, qibm_source=source if job.arm == HW_ARM else None, **common)
            finish_final_run(run_dir, args.data)
            new_plan = replan(plan, read_index(args.results), args.pretrain_hours)
            if new_plan.cuts != plan.cuts:
                log_budget(args.results, "replan during final", new_plan)
            plan = new_plan
    elif args.command == "status":
        rows = read_index(args.results)
        used = sum(float(r["total_seconds"]) for r in rows) / 3600
        plan_path = args.results / "budget_plan.json"
        if plan_path.exists():
            plan = load_plan(args.results)
            print(f"projected {plan.projected_hours} h (E={plan.epochs}, seeds={plan.final_seeds}, "
                  f"cuts={list(plan.cuts) or 'none'})")
            planned = [j for j in screen_jobs(plan, rows, "celo2")] + screen_jobs(plan, rows, "adamw")
            done = sum((run_dir_for(args.runs, j) / "DONE.json").exists() for j in planned)
            print(f"screen (celo2 + adamw): {done}/{len(planned)} done")
        print(f"GPU hours used so far: {used:.1f} h over {len(rows)} finished runs")


if __name__ == "__main__":
    main()
