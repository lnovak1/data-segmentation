"""Tests for the IBM hardware path, all offline (dentseg.gates.quantum.ibm)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.ibm
pytest.importorskip("qiskit")
from qiskit.primitives import StatevectorEstimator  # noqa: E402

from dentseg.gates.quantum import ibm  # noqa: E402
from dentseg.gates.quantum.circuit import QuantumGate  # noqa: E402
from dentseg.gates.quantum.fourier import angle_grid, fit_coefficients, save_coefficients  # noqa: E402


def heron():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    return FakeFez()


def trained_gate(n, seed=2):
    g = QuantumGate(n, seed=seed)
    with torch.no_grad():
        g.phi.copy_(torch.randn(g.phi.shape, generator=torch.Generator().manual_seed(seed)))
    return g


def make_arm_dir(tmp_path, n):
    arm = tmp_path / "gates" / f"celo2_q{n}"
    arm.mkdir(parents=True)
    g = trained_gate(n)
    torch.save(g.state_dict(), arm / "phi.pt")
    grid = angle_grid(n)
    save_coefficients(arm / "fourier_sim.json", fit_coefficients(grid, g.double()(grid).detach()), {})
    return arm


@pytest.mark.parametrize("n", [2, 3])
def test_qiskit_ansatz_equals_simulator(n):
    gate = trained_gate(n)
    circuit, inputs, phi = ibm.build_ansatz(n)
    bound = ibm.bind_weights(circuit, phi, gate.phi.detach())
    angles = (np.random.default_rng(0).random((64, n)) * 2 - 1) * np.pi
    evs = StatevectorEstimator().run([(bound, ibm.z0_observable(n), angles)]).result()[0].data.evs
    np.testing.assert_allclose(evs, gate(torch.tensor(angles)).detach().numpy(), atol=1e-6)


@pytest.mark.parametrize("n", [2, 3])
def test_chain_needs_no_swaps_on_heron(n):
    circuit, _, phi = ibm.build_ansatz(n)
    isa, report = ibm.transpile_for(heron(), ibm.bind_weights(circuit, phi, trained_gate(n).phi.detach()))
    assert report["cz_count"] == 2 * (n - 1) and "swap" not in report["ops"]
    assert len(report["physical_qubits"]) == n


def test_dry_run_end_to_end(tmp_path):
    arm = make_arm_dir(tmp_path, 2)
    out = ibm.run_gate_on_backend(arm, tmp_path / "hw", estimator=StatevectorEstimator(), backend=heron(),
                                  execute_isa=False)
    for name in ("isa_circuit.qpy", "circuit.txt", "transpile.json", "calibration.json", "grid.npy", "z_hw.npy",
                 "z_std.npy", "job.json", "fourier_hw.json"):
        assert (out / name).exists(), name
    fit = json.loads((out / "fourier_hw.json").read_text())["meta"]["fit"]
    assert fit["r2"] > 0.999999 and fit["coef_l2_distance"] < 1e-6
    cal = json.loads((out / "calibration.json").read_text())
    assert set(cal["qubits"]) == {str(q) for q in json.loads((out / "transpile.json").read_text())["physical_qubits"]}


def test_refuses_overwrite_without_force(tmp_path):
    arm = make_arm_dir(tmp_path, 2)
    kwargs = dict(estimator=StatevectorEstimator(), backend=heron(), execute_isa=False)
    ibm.run_gate_on_backend(arm, tmp_path / "hw", **kwargs)
    with pytest.raises(FileExistsError):
        ibm.run_gate_on_backend(arm, tmp_path / "hw", **kwargs)
    ibm.run_gate_on_backend(arm, tmp_path / "hw", force=True, **kwargs)


def test_no_token_handling():
    assert "token" not in Path(ibm.__file__).read_text().lower()


class InterruptedEstimator:
    """Submits like an estimator, but the session drops while waiting for the result."""

    class Job:
        def job_id(self):
            return "job-123"

        def result(self):
            raise KeyboardInterrupt

    def run(self, pubs):
        return self.Job()


def test_interrupted_submission_is_never_resent(tmp_path):
    arm = make_arm_dir(tmp_path, 2)
    out = tmp_path / "hw"
    with pytest.raises(KeyboardInterrupt):
        ibm.run_gate_on_backend(arm, out, estimator=InterruptedEstimator(), backend=heron(), execute_isa=False)
    assert json.loads((out / "job.json").read_text())["job_id"] == "job-123"
    with pytest.raises(FileExistsError, match="job-123"):
        ibm.run_gate_on_backend(arm, out, estimator=StatevectorEstimator(), backend=heron(), execute_isa=False)


def test_resume_collects_an_existing_job(tmp_path):
    arm = make_arm_dir(tmp_path, 2)
    out = tmp_path / "hw"
    with pytest.raises(KeyboardInterrupt):
        ibm.run_gate_on_backend(arm, out, estimator=InterruptedEstimator(), backend=heron(), execute_isa=False)
    circuit, _, phi = ibm.build_ansatz(2)
    bound = ibm.bind_weights(circuit, phi, torch.load(arm / "phi.pt", weights_only=True)["phi"])
    finished = StatevectorEstimator().run([ibm.make_pub(bound, ibm.z0_observable(2), angle_grid(2).numpy())])
    ibm.run_gate_on_backend(arm, out, estimator=None, backend=heron(), execute_isa=False, job=finished)
    assert json.loads((out / "fourier_hw.json").read_text())["meta"]["fit"]["r2"] > 0.999999


def test_force_archives_previous_job_record(tmp_path):
    arm = make_arm_dir(tmp_path, 2)
    out = tmp_path / "hw"
    kwargs = dict(estimator=StatevectorEstimator(), backend=heron(), execute_isa=False)
    ibm.run_gate_on_backend(arm, out, **kwargs)
    ibm.run_gate_on_backend(arm, out, force=True, **kwargs)
    assert len(list(out.glob("job-*.json"))) == 1 and (out / "job.json").exists()


def test_isa_circuit_on_small_backend_matches_simulator(tmp_path):
    """Executes the transpiled (ISA) circuit, so apply_layout and parameter order are exercised offline."""
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    arm = make_arm_dir(tmp_path, 3)
    out = ibm.run_gate_on_backend(arm, tmp_path / "hw", estimator=StatevectorEstimator(), backend=FakeManilaV2(),
                                  execute_isa=True)
    meta = json.loads((out / "fourier_hw.json").read_text())["meta"]
    assert meta["fit"]["r2"] > 0.999999 and meta["fit"]["coef_l2_distance"] < 1e-6
    assert meta["source"] != "hardware"  # a fake backend is never labelled as real hardware
