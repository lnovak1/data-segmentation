"""Measure a pre-trained quantum gate on IBM hardware (run from the repository root).

    python training/scripts/run_ibm_gate.py --arm celo2_q2 --dry-run      # offline rehearsal
    python training/scripts/run_ibm_gate.py --arm celo2_q2                # real QPU (asks first)

The dry run transpiles for a fake Heron backend and executes the logical circuit on a local
statevector simulator, writing ``results/quantum_hw/<arm>-dryrun/``. The real run uses the
IBM Quantum account the user saved beforehand (``QiskitRuntimeService.save_account``; see
``training/docs/ibm_quantum.md``), prints how many circuit executions it will spend, and
submits only after the user types ``yes``. Results go to ``results/quantum_hw/<arm>/`` and
are never overwritten without ``--force``. Run it inside ``tmux``: Open Plan queues can take
hours. If the session drops after submission, collect the same job (no new QPU time) with

    python training/scripts/run_ibm_gate.py --arm celo2_q2 --job-id <id from job.json>
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dentseg.gates.quantum.fourier import angle_grid
from dentseg.gates.quantum.ibm import RESILIENCE_LEVEL, SHOTS, run_gate_on_backend


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=["celo2_q2", "celo2_q3"])
    parser.add_argument("--gates", type=Path, default=Path("gates"))
    parser.add_argument("--out", type=Path, default=Path("results/quantum_hw"))
    parser.add_argument("--backend", help="IBM backend name; default: the least busy operational QPU")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="measure again even if results exist")
    parser.add_argument("--job-id", help="collect an already-submitted job instead of submitting a new one")
    args = parser.parse_args(argv)
    arm_dir = args.gates / args.arm
    n_qubits = int(args.arm[-1])

    if args.dry_run:
        from qiskit.primitives import StatevectorEstimator
        try:
            from qiskit_ibm_runtime.fake_provider import FakeFez as FakeHeron
        except ImportError:  # pragma: no cover - older/newer runtime
            from qiskit_ibm_runtime.fake_provider import FakeTorino as FakeHeron
        out = run_gate_on_backend(arm_dir, args.out / f"{args.arm}-dryrun", estimator=StatevectorEstimator(),
                                  backend=FakeHeron(), force=args.force, execute_isa=False)
        print(f"dry run written to {out}")
        return

    from qiskit_ibm_runtime import QiskitRuntimeService
    from qiskit_ibm_runtime import EstimatorV2 as Estimator  # runtime 0.45, pinned for pennylane-qiskit

    service = QiskitRuntimeService()
    if args.job_id:
        job = service.job(args.job_id)
        out = run_gate_on_backend(arm_dir, args.out / args.arm, estimator=None, backend=job.backend(), job=job)
        print(f"collected job {args.job_id}; results written to {out}")
        return
    backend = service.backend(args.backend) if args.backend else service.least_busy(operational=True, simulator=False)
    executions = len(angle_grid(n_qubits)) * SHOTS
    print(f"About to submit {args.arm} to {backend.name}: {len(angle_grid(n_qubits))} circuits × {SHOTS} shots = "
          f"{executions:,} executions (resilience_level={RESILIENCE_LEVEL}). This spends QPU minutes.")
    if input("Type 'yes' to submit: ").strip().lower() != "yes":
        print("Not submitted.")
        return
    estimator = Estimator(mode=backend)
    estimator.options.default_shots = SHOTS
    estimator.options.resilience_level = RESILIENCE_LEVEL
    out = run_gate_on_backend(arm_dir, args.out / args.arm, estimator=estimator, backend=backend, force=args.force)
    print(f"hardware results written to {out}")


if __name__ == "__main__":
    main()
