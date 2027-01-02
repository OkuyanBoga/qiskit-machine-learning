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

"""Numerical checks for empirical V-information and training-set selection."""

from unittest import TestCase

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import Statevector

from qiskit_machine_learning.neural_networks import EstimatorQNN, SamplerQNN
from qiskit_machine_learning.utils.v_information import (
    null_circuit,
    pointwise_information,
    select_subset,
)


class TestVInformation(TestCase):
    """Use small distributions with known log ratios."""

    def test_log_of_mean(self):
        """Zero ensemble members are valid when the mean is positive."""
        data = [[[1, 0], [1, 0]], [[0.5, 0.5], [0, 1]]]
        null = [[0, 1], [0.5, 0.5]]
        scores = pointwise_information(data, null, ["z", "a"], classes=["z", "a"])
        # The ratios are (3/4)/(1/4) and (1/2)/(3/4).
        np.testing.assert_allclose(scores, [np.log2(3), np.log2(2 / 3)])
        self.assertAlmostEqual(scores.mean(), 0.5)

    def test_multiclass_entropy_difference(self):
        """Compare equations (4) and (5) with separate empirical log losses in bits."""
        data = np.array(
            [
                [[0.1, 0.3, 0.6], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]],
                [[0.3, 0.1, 0.6], [0.1, 0.7, 0.2], [0.25, 0.5, 0.25]],
            ]
        )
        null = [[0.2, 0.2, 0.6], [0.3, 0.5, 0.2], [0.4, 0.5, 0.1]]
        labels = [8, -1, 3]
        scores = pointwise_information(data, null, labels, classes=[3, -1, 8])
        data_loss = -np.log2([0.6, 0.6, 0.25])
        null_loss = -np.log2([0.3, 0.4, 0.3])
        np.testing.assert_allclose(scores, null_loss - data_loss)
        self.assertAlmostEqual(scores.mean(), null_loss.mean() - data_loss.mean())
        permuted = pointwise_information(
            data[:, :, [2, 0, 1]], np.array(null)[:, [2, 0, 1]], labels, classes=[8, 3, -1]
        )
        np.testing.assert_array_equal(permuted, scores)

    def test_label_order_and_small_probabilities(self):
        """Keep negative scores and finite small probabilities without clipping."""
        scores = pointwise_information(
            [[1, 2.0**-900], [0.25, 0.75]], [0.5, 0.5], [-3, 7], classes=[7, -3]
        )
        np.testing.assert_array_equal(scores, [-899, -1])

    def test_extreme_log_gains(self):
        """Positive ensemble means and their ratios may exceed the float range."""
        tiny = np.nextafter(0.0, 1.0)
        rare = [[1.0, tiny], [1.0, 0.0]]
        unit = [0.0, 1.0]
        gain = pointwise_information([unit], rare, [1], classes=[0, 1])
        loss = pointwise_information(np.array(rare)[:, None], unit, [1], classes=[0, 1])
        np.testing.assert_array_equal(gain, [1075.0])
        np.testing.assert_array_equal(loss, [-1075.0])

    def test_nearly_equal_predictions(self):
        """Preserve a small log gain and its sign across a power of two."""
        base = 2.0**-100
        values = np.array([np.nextafter(base, 0.0), base, np.nextafter(base, 1.0)])
        scores = pointwise_information(
            np.column_stack((values, 1 - values)), [base, 1 - base], [0] * 3, classes=[0, 1]
        )
        # The relative changes are -2**-53, zero and 2**-52, respectively.
        expected = np.array([-(2.0**-53), 0.0, 2.0**-52]) / np.log(2)
        np.testing.assert_allclose(scores, expected, rtol=1e-14, atol=0)

    def test_fixed_null(self):
        """A missing class can have zero mass if it is never the true label."""
        scores = pointwise_information(
            [[0.25, 0.75, 0], [0.125, 0.875, 0]],
            [0.5, 0.5, 0],
            [1, 1],
            classes=[1, 2, 3],
        )
        np.testing.assert_array_equal(scores, [-1, -2])
        self.assertLess(scores.mean(), 0)

    def test_identical_predictors(self):
        """Rounding errors from different memory layouts must not break a tie."""
        null = np.tile([0.3, 0.7], (10, 1))
        data = np.repeat(null[:, None], 2, axis=1)
        for reference in (null, null[0], null[:3]):
            scores = pointwise_information(data, reference, [0, 1], classes=[0, 1])
            np.testing.assert_array_equal(scores, [0, 0])
            with self.assertRaisesRegex(ValueError, "zero total weight"):
                select_subset(scores, 1, seed=0)
        distinct = np.random.default_rng(0).dirichlet([1, 1], size=16)
        data = np.repeat(distinct[:, None], 2, axis=1)
        scores = pointwise_information(data, distinct[::-1], [0, 1], classes=[0, 1])
        np.testing.assert_array_equal(scores, [0, 0])

    def test_invalid_distributions(self):
        """Validate members individually, including rows that average to a valid row."""
        row = [0.5, 0.5]
        for data, null in [
            ([], row),
            (row, row),
            ([[1.1, -0.1]], row),
            ([[1, 0]], [0, 1]),
            ([[0, 1]], row),
            ([[0.3, 0.6]], row),
            ([[np.nan, 0.5]], row),
            ([[[1.1, -0.1]], [[-0.1, 1.1]]], row),
            ([row], [[0.8, 0.4], [0.2, 0.6]]),
            ([[[0, 1]], [[0, 1]]], row),
            ([row], [[0, 1], [0, 1]]),
            ([[1]], [1]),
            ([row], [np.inf, 0]),
            ([row], [0.5, 0.4]),
            ([row], [1]),
            ([row], [[row]]),
            ([[1j, 0]], row),
        ]:
            with self.subTest(data=data, null=null), self.assertRaises(ValueError):
                pointwise_information(data, null, [0], classes=[0, 1])

    def test_invalid_labels(self):
        """Reject ambiguous column orders and unmapped labels."""
        for labels, classes in [
            ([1], [0, 0]),
            ([0], [0]),
            ([2], [0, 1]),
            ([0, 1], [0, 1]),
            ([[0]], [0, 1]),
            ([0], [0, "1"]),
            ([True], [0, 1]),
            ([np.nan], [0, 1]),
        ]:
            with self.subTest(labels=labels, classes=classes), self.assertRaises(ValueError):
                pointwise_information([[0.5, 0.5]], [0.5, 0.5], labels, classes=classes)

    def test_selection(self):
        """Check draw weights, reproducibility, and sampling without replacement."""
        scores = [-2.0, 0.0, 1.0, 2.0]
        for seed in range(10):
            expected = np.random.default_rng(seed).choice(
                4, 2, replace=False, p=np.array([4, 2, 1, 0]) / 7
            )
            np.testing.assert_array_equal(select_subset(scores, 2, seed=seed), expected)
        self.assertEqual(set(select_subset(scores, 3, seed=42)), {0, 1, 2})

    def test_global_pool_with_repeated_rows(self):
        """Apply equations (4), (5), (16) and (17) across both labels and all copies."""
        data = [[0.125, 0.875], [0.125, 0.875], [0.5, 0.5], [0, 1]]
        scores = pointwise_information(data, [0.5, 0.5], [0, 0, 1, 1], classes=[0, 1])
        np.testing.assert_allclose(scores, [-2, -2, 0, 1], atol=1e-15, rtol=0)
        # Two copies jointly have first-draw probability 6/7. Both are eligible.
        for seed in range(24):
            expected = np.random.default_rng(seed).choice(
                4, 2, replace=False, p=np.array([3, 3, 1, 0]) / 7
            )
            np.testing.assert_array_equal(select_subset(scores, 2, seed=seed), expected)
            scaled = np.ldexp(scores, -40)
            np.testing.assert_array_equal(select_subset(scaled, 2, seed=seed), expected)

    def test_stratified_prefixes(self):
        """Each binary prefix tracks the counts in the original pool."""
        labels = np.array(["a"] * 26 + ["b"] * 43)
        scores = np.arange(len(labels))
        rows = select_subset(scores, 64, seed=17, stratify=labels)
        np.testing.assert_array_equal(rows, select_subset(scores, 64, seed=17, stratify=labels))
        self.assertEqual(len(set(rows)), 64)
        self.assertNotIn(68, rows)
        np.testing.assert_array_equal(
            (labels[rows] == "a").cumsum(), np.rint(np.arange(1, 65) * 26 / 69)
        )
        self.assertEqual((labels[rows[:16]] == "a").sum(), 6)

    def test_stratified_uses_global_maximum(self):
        """The local maximum remains eligible if another class sets the global maximum."""
        scores = [0, 2, 1, 3]
        labels = [8, 8, 9, 9]
        for seed in range(12):
            rows = select_subset(scores, 2, seed=seed, stratify=labels)
            rng = np.random.default_rng(seed)
            expected = []
            for group in rng.permutation(2):
                if group == 0:
                    expected.append(rng.choice([0, 1], p=[0.75, 0.25]))
                else:
                    expected.append(rng.choice([2, 3], p=[1.0, 0.0]))
            np.testing.assert_array_equal(rows, expected)

    def test_multiclass_allocation(self):
        """Unequal class sizes allow either proportional or equal draws."""
        labels = np.repeat([10, 20, 30], [3, 6, 9])
        scores = np.arange(labels.size)
        rows = select_subset(scores, 12, seed=3, stratify=labels)
        np.testing.assert_array_equal(np.unique(labels[rows], return_counts=True)[1], [2, 4, 6])
        rows = select_subset(scores, 8, seed=3, stratify=labels, allocation="equal")
        self.assertEqual(len(set(rows)), 8)
        for k in range(1, len(rows) + 1):
            counts = [(labels[rows[:k]] == label).sum() for label in (10, 20, 30)]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_stratified_support(self):
        """Resolve ties using eligible classes and reject impossible quotas."""
        for seed in range(5):
            rows = select_subset([1, 0], 1, seed=seed, stratify=[1, 2])
            np.testing.assert_array_equal(rows, [1])
        with self.assertRaisesRegex(ValueError, "in a class"):
            select_subset([2, 2, 0, 1], 2, seed=0, stratify=[0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "in a class"):
            select_subset([1, 0, 0, 0, 2], 4, seed=0, stratify=[0, 1, 1, 1, 1], allocation="equal")

    def test_invalid_stratification(self):
        """Validate class labels and the requested allocation."""
        for labels in ([], [0], [[0, 1]], [1, "a"], [0.5, 1], [True, 1], [0, np.nan]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                select_subset([0, 1], 1, seed=0, stratify=labels)
        with self.assertRaises(ValueError):
            select_subset([0, 1], 1, seed=0, allocation="equal")
        with self.assertRaises(ValueError):
            select_subset([0, 1], 1, seed=0, stratify=[1, 0], allocation="unknown")

    def test_cancelling_initializations(self):
        """Complementary readouts give zero gain when probabilities are averaged first."""
        data = np.array([[0.125, 0.875], [0.25, 0.75], [0.5, 0.5]])
        null = np.array([0.75, 0.25])
        scores = pointwise_information(
            [data, 1 - data], [null, 1 - null], [0, 1, 0], classes=[0, 1]
        )
        np.testing.assert_array_equal(scores, np.zeros(3))
        with self.assertRaisesRegex(ValueError, "zero total weight"):
            select_subset(scores, 1, seed=0)

    def test_invalid_draws(self):
        """Reject undefined weights, unsupported sizes, and invalid seeds."""
        for scores in ([], [1, 1], [1, np.inf], [np.nan, 0], [[1, 2]], [1j, 0]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                select_subset(scores, 1, seed=0)
        for size in (0, -1, 1.5, True, 2, 4):
            with self.subTest(size=size), self.assertRaises(ValueError):
                select_subset([1, 2, 2], size, seed=0)
        for seed in (-1, True, 0.1):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                select_subset([1, 2], 1, seed=seed)

    def test_weight_precision(self):
        """Equal score gaps must give the same 2:1:0 weights across scales."""
        eps = np.finfo(float).eps
        for scores in (
            [1.5, 1.5 + eps, 1.5 + 2 * eps],
            [2**53, 2**53 + 1, 2**53 + 2],
            [-1e308, 0.0, 1e308],
        ):
            for seed in (0, 15):
                # The first index has probability 2/3 by Eq. (17).
                expected = int(np.random.default_rng(seed).random() >= 2 / 3)
                with self.subTest(scores=scores, seed=seed):
                    np.testing.assert_array_equal(select_subset(scores, 1, seed=seed), [expected])

    def test_positive_support(self):
        """A tiny positive weight remains eligible after the largest draw."""
        scores = [-1e300, 0.0, 1e-300, 1e-300]
        np.testing.assert_array_equal(select_subset(scores, 2, seed=0), [0, 1])

    def test_null_states(self):
        """The prepared states differ and neither guarantees uniform readout."""
        plus = null_circuit(2)
        zero = null_circuit(2, state="zero")
        self.assertEqual(plus.count_ops(), {"h": 2})
        self.assertEqual(zero.count_ops(), {})
        np.testing.assert_allclose(Statevector(plus).data, [0.5] * 4)
        np.testing.assert_array_equal(Statevector(zero).data, [1, 0, 0, 0])
        plus.h([0, 1])
        self.assertAlmostEqual(Statevector(plus).probabilities()[0], 1)
        self.assertEqual(null_circuit(2, state="hadamard").count_ops(), {"h": 2})
        for width, state in [(0, "zero"), (True, "zero"), (2, "haar"), (1, np.array(["zero"]))]:
            with self.subTest(width=width, state=state), self.assertRaises(ValueError):
                null_circuit(width, state=state)

    def test_encoded_and_null_circuits(self):
        """Figure 2 keeps the same rotation and readout after replacing the encoding."""
        data = QuantumCircuit(1)
        data.ry(np.pi / 3, 0)
        null = null_circuit(1)
        ansatz = QuantumCircuit(1)
        ansatz.ry(-np.pi / 6, 0)
        observed = Statevector(data.compose(ansatz)).probabilities()
        reference = Statevector(null.compose(ansatz)).probabilities()
        scores = pointwise_information([observed] * 2, reference, [0, 1], classes=[0, 1])
        # Effective angles are pi/6 and pi/3. The probability of 0 is cos²(angle/2).
        expected = np.log2([(2 + np.sqrt(3)) / 3, 2 - np.sqrt(3)])
        np.testing.assert_allclose(scores, expected, atol=1e-14)

    def test_initial_estimator_scores(self):
        """Score a batch against a shared null input at two untrained angles."""
        x, w = Parameter("x"), Parameter("w")
        data = QuantumCircuit(1)
        data.ry(x, 0)
        data.ry(w, 0)
        null = null_circuit(1)
        null.ry(w, 0)

        def predictions(circuit, inputs, samples):
            network = EstimatorQNN(
                circuit=circuit,
                input_params=inputs,
                weight_params=[w],
                estimator=StatevectorEstimator(),
                default_precision=0.0,
            )
            z = np.array([network.forward(samples, [theta]) for theta in (-np.pi / 3, np.pi / 3)])
            return np.concatenate((1 + z, 1 - z), axis=-1) / 2

        observed = predictions(data, [x], [[0], [np.pi / 2], [np.pi]])
        reference = predictions(null, [], None)[:, 0]
        scores = pointwise_information(observed, reference, [0, 1, 0], classes=[0, 1])
        # Averaging Ry(x ± pi/3) gives Z = cos(x)/2. The null has mean Z = 0.
        np.testing.assert_allclose(scores, [np.log2(1.5), 0, -1], atol=1e-14)
        self.assertEqual(set(select_subset(scores, 2, seed=7)), {1, 2})

    def test_sampler_qnn(self):
        """Separate finite-shot probabilities from exact reference distributions."""
        angle = Parameter("x")
        circuit = QuantumCircuit(1)
        circuit.ry(angle, 0)
        qnn = SamplerQNN(
            circuit=circuit,
            input_params=[angle],
            sampler=StatevectorSampler(default_shots=4096, seed=123),
        )
        observed = qnn.forward([[np.pi / 3], [2 * np.pi / 3]], [])
        scores = pointwise_information(observed, [0.5, 0.5], [0, 1], classes=[0, 1])
        np.testing.assert_allclose(scores, np.log2(1.5), atol=0.08)
