"""Running sweep jobs: build each job's configuration, resume safely, finish final runs.

* :func:`job_config` — the merged configuration of one job: ``configs/base.yaml`` +
  ``configs/optim/<arm>.yaml`` + the job's lr, seed and epochs, weight decay 0.1, and the
  output folders. Gate arms are handled specially:

  - in the **calibration** stage (which runs before gate pre-training) the gate is a fresh,
    untrained one — its cost does not depend on its weights;
  - in every later stage the gate file's SHA-256 is **pinned** in ``results/gate_hashes.json``
    the first time it is used and enforced afterwards, so a gate re-trained between the
    screen and the final stage stops the run instead of silently changing the arm;
  - ``celo2_qibm`` points at the hardware Fourier coefficients of its source arm, also pinned.

* :func:`check_hardware_provenance` — before the final stage, the hardware coefficients
  must come from a real QPU run of exactly the pinned circuit weights.
* :func:`expert_check` — the expert masks are the primary segmentation result, so the final
  stage refuses to start without the annotator's COCO export unless explicitly allowed.
* :func:`run_job` — skip a job whose folder has ``DONE.json``; delete an unfinished folder
  (a crash mid-run) and train it again from scratch.
* :func:`finish_final_run` — the single test-set evaluation of a final run, then the
  flatness diagnostic; both skipped if already present, so a resumed sweep never evaluates
  the test set twice.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from dentseg.config import load_config
from dentseg.data.expert import load_expert
from dentseg.data.splits import load_splits
from dentseg.evaluate import evaluate_run
from dentseg.flatness import flatness_for_run
from dentseg.sweep_select import GATE_ARMS, HW_ARM, WD, Job, run_dir_for
from dentseg.train import resolve_device, train

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_hash(results_dir: Path, key: str, path: Path) -> str:
    """The SHA-256 pinned for ``key`` in ``results/gate_hashes.json`` (pinning ``path`` on first use)."""
    pins_path = Path(results_dir) / "gate_hashes.json"
    pins = json.loads(pins_path.read_text()) if pins_path.exists() else {}
    if key not in pins:
        if not Path(path).is_file():
            raise SystemExit(f"{path} is missing: pre-train the gate / run the hardware job first")
        pins[key] = _sha256(path)
        pins_path.parent.mkdir(parents=True, exist_ok=True)
        pins_path.write_text(json.dumps(pins, indent=1))
    return pins[key]


def hw_coefficients_path(results_dir: Path, source: str) -> Path:
    return Path(results_dir) / "quantum_hw" / source / "fourier_hw.json"


def job_config(job: Job, runs_dir: Path, results_dir: Path, data_root: Path, qibm_source: str | None = None,
               extra: list[str] | tuple = ()) -> dict:
    """The full configuration of ``job`` (see the module docstring for the gate rules)."""
    overrides = [f"optim.lr={job.lr!r}", f"optim.weight_decay={WD}", f"train.seed={job.seed}",
                 f"train.epochs={job.epochs}", f"data.root={data_root}", f"output.runs_dir={runs_dir}",
                 f"output.results_dir={results_dir}", *extra]
    if job.arm in GATE_ARMS and job.stage == "calib":
        overrides.append("optim.gate.weights=null")
    if job.arm == HW_ARM:
        if qibm_source is None:
            raise ValueError("celo2_qibm needs its source arm")
        coefficients = hw_coefficients_path(results_dir, qibm_source)
        overrides += [f"optim.gate.coefficients={coefficients}",
                      f"optim.gate.sha256={pin_hash(results_dir, f'{HW_ARM}:{qibm_source}', coefficients)}"]
    cfg = load_config(CONFIGS / "base.yaml", CONFIGS / "optim" / f"{job.arm}.yaml", overrides)
    if job.arm in GATE_ARMS and job.stage != "calib":
        cfg["optim"]["gate"]["sha256"] = pin_hash(results_dir, job.arm, Path(cfg["optim"]["gate"]["weights"]))
    return cfg


def check_hardware_provenance(results_dir: Path, source: str) -> None:
    """Refuse hardware coefficients that are not from a real QPU run of the pinned gate weights."""
    path = hw_coefficients_path(results_dir, source)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `run_ibm_gate.py --arm {source}` before the final stage")
    meta = json.loads(path.read_text()).get("meta", {})
    if meta.get("source") != "hardware":
        raise SystemExit(f"{path} is not from IBM hardware (source: {meta.get('source')!r})")
    pins_path = Path(results_dir) / "gate_hashes.json"
    pins = json.loads(pins_path.read_text()) if pins_path.exists() else {}
    expected = pins.get(source) or (Path("gates") / source / "phi.sha256").read_text().strip()
    if meta.get("phi_sha256") != expected:
        raise SystemExit(f"{path} was measured for gate weights (phi sha256 {meta.get('phi_sha256')}) "
                         f"different from the pinned {source} weights ({expected})")


def expert_check(cfg: dict, data_root: Path, allow_missing: bool = False) -> int:
    """Number of expert-annotated *test* images; refuse a missing export unless ``allow_missing``."""
    coco = (cfg.get("eval") or {}).get("expert_coco")
    if not coco:
        if allow_missing:
            return 0
        raise SystemExit("eval.expert_coco is not set: the final stage needs the annotator's COCO export "
                         "(set it with --set eval.expert_coco=<file>, or pass --no-expert deliberately)")
    expert = load_expert(Path(coco), cfg["eval"].get("expert_label_map") or {})
    return len(set(expert.done_ids) & set(load_splits(Path(data_root))["test"]))


def run_job(job: Job, runs_dir: Path, results_dir: Path, data_root: Path, qibm_source: str | None = None,
            extra: list[str] | tuple = ()) -> Path:
    """Train ``job`` unless already done; restart it from scratch if a previous attempt was cut short."""
    run_dir = run_dir_for(runs_dir, job)
    if (run_dir / "DONE.json").exists():
        return run_dir
    cfg = job_config(job, runs_dir, results_dir, data_root, qibm_source, extra)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    train(cfg, run_dir, job.stage)
    return run_dir


def finish_final_run(run_dir: Path, data_root: Path) -> None:
    """Evaluate on test once (``allow_test=True``) and compute the flatness diagnostic once."""
    if not (run_dir / "best.pt").exists():  # a diverged run never produced a checkpoint
        print(f"skipping test evaluation of {run_dir}: no best.pt (see DONE.json)")
        return
    if not (run_dir / "test_summary.json").exists():
        evaluate_run(run_dir, "test", allow_test=True)
    if not (run_dir / "flatness.json").exists():
        flatness_for_run(run_dir, data_root, resolve_device("auto"))
