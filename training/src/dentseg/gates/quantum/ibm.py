"""Run the trained gate circuit on an IBM quantum processor and fit its Fourier form.

Why not run the gate on the QPU during training
-----------------------------------------------
The gate is evaluated for ~14 million weight elements at every training step. A QPU call
costs seconds of queueing and hundreds of shots per circuit, so live per-step execution is
impossible at any budget. But once pre-trained, the gate is a **fixed function** of its 2–3
input angles, and that function is an exact trigonometric polynomial with 3^d coefficients
(:mod:`dentseg.gates.quantum.fourier`). So we *measure the function* on the chip — on a grid
of 256 (2 qubits) or 512 (3 qubits) input points — fit the coefficients by least squares,
and train with the hardware-measured function (arm ``celo2_qibm``). The article states this
precisely: the gate is hardware-*measured*, not hardware-executed per step.

What this module does (spec 2026-10-17 §6)
------------------------------------------
1. :func:`build_ansatz` — the same circuit as :class:`~dentseg.gates.quantum.circuit.QuantumGate`
   in Qiskit, with the inputs as free ``Parameter`` s; :func:`bind_weights` fixes the trained φ.
2. :func:`transpile_for` — compile to the backend's instruction set (ISA) with
   ``generate_preset_pass_manager(optimization_level=2, seed_transpiler=0)`` and report the
   physical qubits, the two-qubit (CZ) count and the depth. The CNOT chain maps onto IBM's
   heavy-hex lattice without SWAPs: 2(n−1) CZs.
3. :func:`calibration_snapshot` — T1, T2, readout and CZ errors of the chosen qubits, read
   from ``backend.target`` at run time, so the article reports the device as it was.
4. :func:`run_gate_on_backend` — one PUB (one ISA circuit, all grid points as parameter
   bindings, observable Z on qubit 0 mapped to the physical layout), 1,024 shots per point
   and ``resilience_level=1`` (TREX: twirled readout-error mitigation, van den Berg et al.
   2022; gate errors remain and show up in the fidelity numbers). It then fits the
   coefficients and writes everything needed to reproduce and audit the run.

Budget: 256·1024 + 512·1024 ≈ 0.8M executions ≈ 1.5 + 3 min of QPU time on Heron, inside the
free Open Plan's 10 minutes per 28 days.

Credentials are never handled here: ``QiskitRuntimeService()`` (in the command-line script)
reads the account the user saved on their machine with ``QiskitRuntimeService.save_account``.
"""
from __future__ import annotations

import datetime as dt
import json
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

from dentseg.gates.quantum.fourier import (FourierGate, angle_grid, fit_coefficients, fit_report, load_coefficients,
                                           save_coefficients)

SHOTS = 1024
RESILIENCE_LEVEL = 1


def build_ansatz(n_qubits: int, n_layers: int = 2) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """The gate circuit with free input angles ``a`` and weights ``phi`` (flattened as ``(layer, qubit, 2)``)."""
    a = ParameterVector("a", n_qubits)
    phi = ParameterVector("phi", n_layers * n_qubits * 2)
    qc = QuantumCircuit(n_qubits, name=f"gate_q{n_qubits}")
    for k in range(n_qubits):
        qc.ry(a[k], k)
    for layer in range(n_layers):
        for k in range(n_qubits):
            base = (layer * n_qubits + k) * 2
            qc.ry(phi[base], k)
            qc.rz(phi[base + 1], k)
        for k in range(n_qubits - 2, -1, -1):
            qc.cx(k + 1, k)
    return qc, a, phi


def bind_weights(circuit: QuantumCircuit, phi_params: ParameterVector, phi: torch.Tensor) -> QuantumCircuit:
    """Fix the trained weights; the input angles stay free parameters."""
    values = phi.detach().double().reshape(-1).tolist()
    return circuit.assign_parameters(dict(zip(phi_params, values)))


def z0_observable(n_qubits: int) -> SparsePauliOp:
    """Z on qubit 0 (Qiskit strings are little-endian: qubit 0 is the rightmost letter)."""
    return SparsePauliOp("I" * (n_qubits - 1) + "Z")


def transpile_for(backend, circuit: QuantumCircuit) -> tuple[QuantumCircuit, dict]:
    """ISA circuit for ``backend`` plus a report of its layout and cost."""
    pm = generate_preset_pass_manager(optimization_level=2, backend=backend, seed_transpiler=0)
    isa = pm.run(circuit)
    ops = {k: int(v) for k, v in isa.count_ops().items()}
    report = {"backend": backend.name, "physical_qubits": [int(q) for q in isa.layout.final_index_layout()],
              "cz_count": ops.get("cz", 0) + ops.get("ecr", 0) + ops.get("cx", 0), "depth": int(isa.depth()),
              "ops": ops}
    return isa, report


def calibration_snapshot(backend, physical_qubits: list[int]) -> dict:
    """T1/T2 (s), readout error, and two-qubit gate error on the edges between ``physical_qubits``."""
    target = backend.target
    qubits = {}
    for q in physical_qubits:
        props = target.qubit_properties[q] if target.qubit_properties else None
        measure = target["measure"].get((q,)) if "measure" in target else None
        qubits[str(q)] = {"t1": getattr(props, "t1", None), "t2": getattr(props, "t2", None),
                          "readout_error": getattr(measure, "error", None)}
    edges = {}
    for name in ("cz", "ecr", "cx"):
        if name in target:
            for qargs, inst in target[name].items():
                if qargs and set(qargs) <= set(physical_qubits):
                    edges[f"{name}{list(qargs)}"] = getattr(inst, "error", None)
    return {"taken_at": dt.datetime.now(dt.timezone.utc).isoformat(), "backend": backend.name,
            "qubits": qubits, "two_qubit_errors": edges}


def make_pub(circuit: QuantumCircuit, observable: SparsePauliOp, grid: np.ndarray) -> tuple:
    """One Estimator PUB: the circuit, the observable mapped to its layout, and all grid points."""
    if circuit.layout is not None:
        observable = observable.apply_layout(circuit.layout)
    return circuit, observable, np.asarray(grid, dtype=float)


def _versions() -> dict:
    out = {}
    for pkg in ("qiskit", "qiskit-ibm-runtime", "dentseg"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def run_gate_on_backend(arm_dir: Path, out_dir: Path, *, estimator, backend, force: bool = False,
                        execute_isa: bool = True, job=None) -> Path:
    """Measure the trained gate of ``arm_dir`` on ``backend`` over the angle grid and fit its Fourier form.

    QPU minutes are scarce, so a submission is never repeated by accident:

    * finished results (``z_hw.npy``) are never overwritten without ``force``;
    * ``job.json`` (with the job id) is written *before* waiting for the result, and while it
      exists without results a new submission is refused — pass the existing job (``job=``,
      e.g. ``QiskitRuntimeService().job(job_id)``) to collect it instead;
    * with ``force``, the previous ``job.json`` is archived as ``job-<UTC>.json``, so the ids of
      every job that spent QPU time stay on record.

    ``execute_isa=False`` (dry runs with a local simulator) still transpiles for the report but
    executes the logical circuit, because a statevector of the backend's 156 physical qubits
    cannot be simulated.
    """
    arm_dir, out_dir = Path(arm_dir), Path(out_dir)
    job_path = out_dir / "job.json"
    if (out_dir / "z_hw.npy").exists() and not force:
        raise FileExistsError(f"{out_dir} already holds hardware results; pass force=True to measure again")
    if job_path.exists() and job is None and not force:
        previous = json.loads(job_path.read_text()).get("job_id")
        raise FileExistsError(f"job {previous} was already submitted from {out_dir}; collect it with "
                              f"--job-id {previous} instead of submitting again (or pass force=True)")
    out_dir.mkdir(parents=True, exist_ok=True)
    if force and job_path.exists():
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        job_path.rename(out_dir / f"job-{stamp}Z.json")
    phi = torch.load(arm_dir / "phi.pt", map_location="cpu", weights_only=True)["phi"]
    n_layers, n_qubits = int(phi.shape[0]), int(phi.shape[1])
    grid = angle_grid(n_qubits).numpy()

    if job is None:
        circuit, _, phi_params = build_ansatz(n_qubits, n_layers)
        bound = bind_weights(circuit, phi_params, phi)
        isa, report = transpile_for(backend, bound)
        with (out_dir / "isa_circuit.qpy").open("wb") as f:
            qpy.dump(isa, f)
        (out_dir / "circuit.txt").write_text(str(bound.draw(output="text")) + "\n\nISA:\n" +
                                             str(isa.draw(output="text", idle_wires=False)))
        (out_dir / "transpile.json").write_text(json.dumps(report, indent=1))
        (out_dir / "calibration.json").write_text(json.dumps(calibration_snapshot(backend, report["physical_qubits"]),
                                                             indent=1, default=str))
        np.save(out_dir / "grid.npy", grid)
        submitted = dt.datetime.now(dt.timezone.utc).isoformat()
        job = estimator.run([make_pub(isa if execute_isa else bound, z0_observable(n_qubits), grid)])
        job_id = job.job_id() if hasattr(job, "job_id") else None
        job_path.write_text(json.dumps({"job_id": job_id, "backend": backend.name, "submitted_at": submitted,
                                        "executed": "isa" if execute_isa else "logical", "shots": SHOTS,
                                        "resilience_level": RESILIENCE_LEVEL, "versions": _versions()}, indent=1))
    job_id = job.job_id() if hasattr(job, "job_id") else None
    data = job.result()[0].data
    z_hw, z_std = np.asarray(data.evs, dtype=float), np.asarray(data.stds, dtype=float)
    np.save(out_dir / "z_hw.npy", z_hw)
    np.save(out_dir / "z_std.npy", z_std)
    job_info = json.loads(job_path.read_text()) if job_path.exists() else {"job_id": job_id, "backend": backend.name}
    job_info["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    job_path.write_text(json.dumps(job_info, indent=1))

    grid_t = torch.from_numpy(grid)
    sim_coeffs, _ = load_coefficients(arm_dir / "fourier_sim.json")
    z_sim = FourierGate(sim_coeffs)(grid_t)
    hw_coeffs = fit_coefficients(grid_t, torch.from_numpy(z_hw))
    report_fit = fit_report(grid_t, torch.from_numpy(z_hw), hw_coeffs, z_reference=z_sim, coeffs_reference=sim_coeffs)
    executed = job_info.get("executed", "isa" if execute_isa else "logical")
    on_real_qpu = executed == "isa" and not backend.name.startswith("fake")
    save_coefficients(out_dir / "fourier_hw.json", hw_coeffs,
                      {"source": "hardware" if on_real_qpu else f"simulated ({executed} circuit, {backend.name})",
                       "backend": backend.name, "job_id": job_id, "fit": report_fit,
                       "phi_sha256": (arm_dir / "phi.sha256").read_text().strip()
                       if (arm_dir / "phi.sha256").exists() else None})
    return out_dir
