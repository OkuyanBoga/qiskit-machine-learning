# This code is part of a Qiskit project.
#
# (C) Copyright UKRI-STFC (Hartree Centre) 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Quantum samples with different preparations and a common qubit count."""

import unittest
from unittest.mock import patch
from test import QiskitMachineLearningTestCase

import numpy as np
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_machine_learning import optionals
from qiskit_machine_learning.exceptions import QiskitMachineLearningError
from qiskit_machine_learning.neural_networks import EstimatorQNN, SamplerQNN


class TestQuantumInputs(QiskitMachineLearningTestCase):
    """Compare batches of quantum inputs with independent Qiskit calculations."""

    def setUp(self):
        super().setUp()
        a, b = Parameter("a"), Parameter("b")
        first = QuantumCircuit(2)
        first.ry(a, 0)
        second = QuantumCircuit(2)
        second.ry(a, 1)
        second.rx(b, 0)
        second.cx(0, 1)
        bound = QuantumCircuit(2)
        bound.x(1)
        vector = Statevector.from_label("0r")
        mixed = DensityMatrix(np.diag([0.7, 0.3, 0, 0])).evolve(
            second.assign_parameters([0.1, 0.5])
        )
        self.samples = [
            (first, [0.2]),
            (second, {b: 1.0, a: 0.1}),
            bound,
            vector,
            mixed,
        ]
        self.states = [
            Statevector(first.assign_parameters([0.2])),
            Statevector(second.assign_parameters([0.1, 1.0])),
            Statevector(bound),
            vector,
            mixed,
        ]
        self.weight = Parameter("w")
        self.ansatz = QuantumCircuit(2)
        self.ansatz.ry(self.weight, 0)
        self.ansatz.rx(self.weight, 1)

    def test_qnn_batch(self):
        """Apply the same weights after each preparation, including a mixed state."""
        ops = [SparsePauliOp("IZ"), SparsePauliOp("ZI")]
        estimator = EstimatorQNN(circuit=self.ansatz, weight_params=[self.weight], observables=ops)
        sampler = SamplerQNN(circuit=self.ansatz, weight_params=[self.weight])

        def reference(w):
            circuit = self.ansatz.assign_parameters([w])
            states = [state.evolve(circuit) for state in self.states]
            means = [[state.expectation_value(op).real for op in ops] for state in states]
            return np.array(means), np.array([state.probabilities() for state in states])

        w, eps = 0.42, 1e-5
        for i, qnn in enumerate((estimator, sampler)):
            with self.subTest(qnn=type(qnn).__name__):
                np.testing.assert_allclose(
                    qnn.forward(self.samples, [w]), reference(w)[i], atol=1e-8
                )
                inputs, weights = qnn.backward(self.samples, [w])
                self.assertIsNone(inputs)
                expected = (reference(w + eps)[i] - reference(w - eps)[i]) / (2 * eps)
                np.testing.assert_allclose(weights, expected[..., None], atol=1e-8)
        self.assertEqual([item[0].num_parameters for item in self.samples[:2]], [1, 2])

    @unittest.skipUnless(optionals.HAS_SPARSE, "requires sparse")
    def test_sparse_sampler(self):
        """Recombine the mixture before returning one sparse row per sample."""
        sampler = SamplerQNN(circuit=QuantumCircuit(2), sparse=True)
        result = sampler.forward(self.samples[-2:], None)
        np.testing.assert_allclose(result.todense(), [s.probabilities() for s in self.states[-2:]])

    @unittest.skipUnless(optionals.HAS_TORCH, "requires PyTorch")
    def test_torch_connector(self):
        """Check the weight gradient when the caller reuses a batch."""
        from qiskit_machine_learning.connectors import TorchConnector

        for cls in (EstimatorQNN, SamplerQNN):
            with self.subTest(qnn=cls.__name__):
                qnn = cls(circuit=self.ansatz, weight_params=[self.weight])
                model = TorchConnector(qnn, initial_weights=np.array([0.4]))
                batch = self.samples.copy()
                output = model(batch)
                np.testing.assert_allclose(
                    output.detach().numpy(), qnn.forward(batch, [0.4]), atol=1e-6
                )
                self.assertEqual(model(batch[0]).shape, output.shape[1:])
                self.assertEqual(model(batch[:1]).shape, output[:1].shape)
                _, jacobian = qnn.backward(batch, [0.4])
                batch.clear()
                output[:, 0].sum().backward()
                np.testing.assert_allclose(
                    model.weight.grad.numpy(), jacobian[:, 0].sum(axis=0), atol=1e-6
                )

    def test_pass_manager(self):
        """Only the second preparation needs routing between nonadjacent physical qubits."""
        backend = GenericBackendV2(3, coupling_map=[[0, 1], [1, 0], [1, 2], [2, 1]], seed=8)
        manager = generate_preset_pass_manager(
            backend=backend,
            initial_layout=[2, 0],
            optimization_level=1,
            seed_transpiler=8,
        )
        batch = self.samples[:2]
        for cls, options in (
            (EstimatorQNN, {"observables": [SparsePauliOp("IZ"), SparsePauliOp("ZI")]}),
            (EstimatorQNN, {}),
            (SamplerQNN, {}),
        ):
            with self.subTest(qnn=cls.__name__, options=options):
                args = dict(circuit=self.ansatz, weight_params=[self.weight], **options)
                reference = cls(**args)
                qnn = cls(**args, pass_manager=manager)
                primitive = qnn.sampler if isinstance(qnn, SamplerQNN) else qnn.estimator
                with patch.object(primitive, "run", wraps=primitive.run) as run:
                    actual = qnn.forward(batch, [0.4])
                    _, gradient = qnn.backward(batch, [0.4])
                for call in run.call_args_list:
                    for circuit, *_ in call.args[0]:
                        self.assertEqual(circuit.num_qubits, backend.num_qubits)
                        self.assertIsNotNone(circuit.layout)
                np.testing.assert_allclose(actual, reference.forward(batch, [0.4]), atol=1e-8)
                np.testing.assert_allclose(gradient, reference.backward(batch, [0.4])[1], atol=1e-8)

    def test_same_name_preparations(self):
        """Cache entries must distinguish the definitions of two identically named gates."""
        circuit = QuantumCircuit(1)
        circuit.ry(self.weight, 0)
        qnn = EstimatorQNN(circuit=circuit, weight_params=[self.weight])
        for composite in (True, False):
            samples = []
            for pauli in ("X", "Z"):
                if composite:
                    block = QuantumCircuit(1, name="block")
                    block.pauli(pauli, [0])
                    gate = block.to_gate()
                else:
                    gate = PauliEvolutionGate(SparsePauliOp(pauli), time=np.pi / 2)
                sample = QuantumCircuit(1)
                sample.append(gate, [0])
                samples.append(sample)
            _, weights = qnn.backward(samples, [np.pi / 2])
            np.testing.assert_allclose(weights.ravel(), [1, -1])

    def test_unitary_inputs(self):
        """Changing entries hidden by NumPy's display limit must change the gradient."""
        matrix = np.eye(64)
        first = QuantumCircuit(6)
        first.x(4)
        second = first.copy()
        first.unitary(matrix, range(6))
        swapped = matrix.copy()
        swapped[[16, 17]] = matrix[[17, 16]]
        second.unitary(swapped, range(6))
        circuit = QuantumCircuit(6)
        circuit.ry(self.weight, 0)
        qnn = EstimatorQNN(circuit=circuit, weight_params=[self.weight])
        _, weights = qnn.backward([first, second], [np.pi / 2])
        np.testing.assert_allclose(weights.ravel(), [1, -1])

    def test_invalid_inputs(self):
        """Reject mismatched widths, incomplete preparations and ambiguous feature binding."""
        unbound = self.samples[0][0]
        measured = QuantumCircuit(2)
        measured.measure_all()
        qnn = EstimatorQNN(circuit=QuantumCircuit(2))
        for bad in (
            unbound,
            measured,
            Statevector([0, 0, 0, 0]),
            QuantumCircuit(3),
            [0.1],
        ):
            with self.subTest(sample=bad):
                with self.assertRaises(QiskitMachineLearningError):
                    qnn.forward([self.samples[2], bad], None)
        with self.assertRaisesRegex(QiskitMachineLearningError, "input_params"):
            SamplerQNN(circuit=unbound, input_params=list(unbound.parameters)).forward(
                self.samples, None
            )
