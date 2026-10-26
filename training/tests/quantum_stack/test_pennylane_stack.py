"""The quantum software stack: PennyLane with its Qiskit plugin, on the pinned Qiskit versions."""
import numpy as np
import pytest

pytestmark = pytest.mark.ibm
import pennylane as qml  # noqa: E402 — a hard dependency of the quantum extra


def iqp_kernel(dev, n=3, shots=None):
    pattern = [[k, k + 1] for k in range(n - 1)]

    def fmap(x):
        qml.IQPEmbedding(x, wires=range(n), n_repeats=2, pattern=pattern)

    @qml.qnode(dev)
    def kernel(x, c):
        fmap(x)
        qml.adjoint(fmap)(c)
        return qml.probs(wires=range(n))

    return qml.set_shots(kernel, shots=shots) if shots else kernel


def test_qiskit_aer_device_matches_exact_kernel():
    x, c = np.random.default_rng(0).uniform(-0.5, 0.5, (2, 3))
    exact = float(iqp_kernel(qml.device("default.qubit", wires=3))(x, c)[0])
    shots = 20000
    aer = float(iqp_kernel(qml.device("qiskit.aer", wires=3), shots=shots)(x, c)[0])
    assert abs(aer - exact) < 4 * np.sqrt(exact * (1 - exact) / shots) + 1e-3


def test_noise_model_from_ibm_backend_lowers_fidelity():
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeFez

    x = np.random.default_rng(1).uniform(-0.5, 0.5, 3)
    noisy = qml.device("qiskit.aer", wires=3, noise_model=NoiseModel.from_backend(FakeFez()))
    assert float(iqp_kernel(noisy, shots=20000)(x, x)[0]) < 0.995  # k(x, x) = 1 without noise


def test_pinned_versions():
    import pennylane_qiskit
    import qiskit
    import qiskit_ibm_runtime

    assert (qml.__version__, pennylane_qiskit.__version__) == ("0.45.1", "0.45.0")
    assert (qiskit.__version__, qiskit_ibm_runtime.__version__) == ("2.3.0", "0.45.1")
