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

"""Informed sampling for classification.

Score labeled training examples before optimization with :func:`pointwise_information`.
Pass these scores to :func:`select_subset` to draw a training set that favors
examples the initialized model finds difficult relative to a fixed reference.
The functions work with class probabilities, including dense outputs from
:class:`~qiskit_machine_learning.neural_networks.SamplerQNN`.

Equation numbers refer to Sahin et al.,
`Which data samples matter when training a quantum model?
<https://arxiv.org/html/2611.13103v1>`_, sections II and III.

.. autosummary::
   :toctree: ../stubs/

   select_subset
   pointwise_information
   null_circuit
"""

from math import fsum
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit

__all__ = ["pointwise_information", "select_subset", "null_circuit"]


def _probabilities(values: ArrayLike, ndim: int) -> np.ndarray:
    """Validate each distribution and give single predictors a leading model axis."""
    array = np.asarray(values)
    if array.ndim not in (ndim, ndim + 1) or not array.size or array.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty real probability array with an optional model axis.")
    array = array.astype(float, copy=False)
    if (
        not np.isfinite(array).all()
        or (array < 0).any()
        or (array > 1).any()
        or not np.allclose(array.sum(axis=-1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("Each probability row must be finite, lie in [0, 1], and sum to one.")
    return array if array.ndim > ndim else array[np.newaxis]


def _ensemble_totals(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Represent each mean by its total and count, keeping constant predictions exact."""
    count = np.full(probabilities.shape[1], len(probabilities))
    if len(probabilities) == 1:
        return probabilities[0], count
    # NumPy can sum the two arrays in different orders depending on their strides.
    # Even a rounding difference between identical predictors can break a tie in Eq. (16).
    total = np.fromiter(map(fsum, probabilities.T), dtype=float, count=len(count))
    constant = (probabilities == probabilities[0]).all(axis=0)
    total[constant] = probabilities[0, constant]
    count[constant] = 1
    return total, count


def _log_gain(observed: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Compute log2(observed / baseline) without forming a potentially infinite ratio."""
    if (observed == 0).any() or (baseline == 0).any():
        raise ValueError("Mean true-label probabilities must be positive.")
    gains = np.log2(observed) - np.log2(baseline)
    # For similar predictions, subtracting rounded logs can erase the gain.
    close = (observed <= 2 * baseline) & (baseline <= 2 * observed)
    change = (observed[close] - baseline[close]) / baseline[close]
    gains[close] = np.log1p(change) / np.log(2)
    return gains


def _class_indices(labels: ArrayLike, classes: ArrayLike, rows: int, columns: int) -> list[int]:
    """Map class labels to the predictor's column order without sorting or coercion."""
    order = np.asarray(classes, dtype=object)
    targets = np.asarray(labels, dtype=object)
    if order.shape != (columns,):
        raise ValueError("Provide one class label per probability column.")
    if targets.shape != (rows,):
        raise ValueError("Provide one label per sample.")
    kind = str if isinstance(order[0], str) else Integral
    if any(
        isinstance(label, bool) or not isinstance(label, kind)
        for vector in (order, targets)
        for label in vector
    ):
        raise ValueError("Use integer labels or string labels consistently.")
    indices = {label: i for i, label in enumerate(order)}
    if len(indices) != columns or any(label not in indices for label in targets):
        raise ValueError("Class labels must be unique and include every target.")
    return [indices[label] for label in targets]


def pointwise_information(
    probabilities: ArrayLike,
    null_probabilities: ArrayLike,
    labels: ArrayLike,
    *,
    classes: ArrayLike,
) -> np.ndarray:
    r"""Return true-label log probability gains over a fixed null input, in bits.

    Combining Eq. (4) with the pointwise definition in Eq. (5) gives

    .. math::

        s_i = \log_2 \bar p(y_i \mid x_i) - \log_2 \bar q(y_i).

    Equation (4) averages data probabilities before taking the logarithm.
    This function applies the same convention independently to the null ensemble.
    The null distribution :math:`\bar q` is shared by all samples.

    For independently fitted predictors, the sample mean estimates the reduction
    in log loss in equations (7)–(9). A finite estimate can be negative. Use untrained
    predictions instead when computing scores for :func:`select_subset`.

    Args:
        probabilities: Shape (samples, classes) or (models, samples, classes).
        null_probabilities: Shape (classes,) or (models, classes). Each null
            predictor uses a single input independent of the sample and label.
        labels: One integer or string label per sample.
        classes: Distinct labels in column order, shared by both arrays.
            Use either strings or integers throughout.

    Returns:
        One score per sample. The function averages each ensemble independently.
        Rows must sum to one within an absolute tolerance of 1e-7.

    Raises:
        ValueError: If shapes, probabilities, or labels are invalid, or a mean
            true-label probability is zero. For finite shots, increase shots or
            apply and report an explicit smoothing rule before calling this function.
    """
    data = _probabilities(probabilities, 2)
    null = _probabilities(null_probabilities, 1)
    rows, columns = data.shape[1:]
    if columns < 2 or null.shape[1] != columns:
        raise ValueError("Both predictors need the same two or more class columns.")
    selected = _class_indices(labels, classes, rows, columns)
    observed, data_count = _ensemble_totals(data[:, np.arange(rows), selected])
    baseline, null_count = _ensemble_totals(null)
    # Cross multiply to form the ratio of means without dividing a tiny
    # positive sum down to zero.
    return _log_gain(observed * null_count[selected], baseline[selected] * data_count)


def select_subset(
    initial_scores: ArrayLike,
    size: int,
    *,
    seed: int,
    stratify: ArrayLike | None = None,
    allocation: Literal["proportional", "equal"] = "proportional",
) -> np.ndarray:
    """Sample training indices without replacement, favoring lower initial scores.

    Equation (16) assigns each training sample the maximum score in the original
    pool minus its own score. Equation (17) normalizes these weights. For a
    fixed-size subset this implementation draws without replacement, normalizing
    the original weights over the remaining indices after each draw. The initial
    probabilities describe the first draw. Tied maxima all have zero weight.
    If the scores are identical, choose a different sampling rule explicitly.

    To control class counts, pass the training labels as ``stratify``.
    The sampler uses the maximum score across the whole pool in Eq. (16),
    then normalizes weights separately within each class. Class allocation
    is an explicit choice alongside the score weights.

    By default, stratified draws track the original class proportions. At
    each step, choose the class furthest below its target count for the
    growing subset. Break ties in a seeded random order, preferring classes
    with eligible rows. With two classes the resulting counts are the
    class proportions times the budget, rounded to whole numbers. Equal
    allocation gives class counts differing by at most one.

    To compare budgets on the same draw, request the largest budget and
    use the first ``k`` returned indices for each smaller budget ``k``.

    Args:
        initial_scores: One finite pointwise score per training sample computed
            from an ensemble of untrained random initializations.
        size: Positive number of distinct samples to draw.
        seed: Nonnegative integer seed for a local NumPy generator.
        stratify: One integer or string class label per candidate. If
            omitted, sample across the entire pool without class quotas.
        allocation: With ``stratify``, use ``"proportional"`` to track class
            frequencies or ``"equal"`` to balance counts across classes.

    Returns:
        Indices in draw order.

    Raises:
        ValueError: If the inputs are invalid, all scores are equal, too few
            samples have positive weight, or a class cannot meet its quota.
    """
    scores = np.asarray(initial_scores)
    if scores.ndim != 1 or not scores.size or scores.dtype.kind not in "iuf":
        raise ValueError("Provide a nonempty vector of real scores.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("Size must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    # Subtract before normalizing. Scaling nearly equal scores can change their gaps.
    if scores.dtype.kind in "iu":
        # Python integers preserve unit gaps above 2**53 and cannot overflow.
        weights = (int(scores.max()) - scores.astype(object)).astype(float)
    else:
        scores = scores.astype(float, copy=False)
        with np.errstate(over="ignore"):
            weights = scores.max() - scores
        if np.isinf(weights).any():
            weights = scores.max() / 2 - scores / 2
    if not weights.any():
        raise ValueError("Identical scores give zero total weight.")
    if np.count_nonzero(weights) < size:
        raise ValueError("Too few samples have positive weight for this subset size.")
    rng = np.random.default_rng(seed)
    if not isinstance(allocation, str) or allocation not in ("proportional", "equal"):
        raise ValueError("Use 'proportional' or 'equal' allocation.")
    if stratify is None:
        if allocation == "equal":
            raise ValueError("Equal allocation requires class labels in stratify.")
        return _weighted_draw(weights, int(size), rng)
    return _stratified_draw(weights, int(size), stratify, allocation == "equal", rng)


def _stratified_draw(
    weights: np.ndarray, size: int, labels: ArrayLike, equal: bool, rng: np.random.Generator
) -> np.ndarray:
    """Choose a class for each position, then draw within each class by weight."""
    targets = np.asarray(labels, dtype=object)
    if targets.shape != weights.shape:
        raise ValueError("Provide one class label per sampling score.")
    kind = str if isinstance(targets[0], str) else Integral
    groups: dict[Integral | str, list[int]] = {}
    for i, label in enumerate(targets):
        if isinstance(label, bool) or not isinstance(label, kind):
            raise ValueError("Use integer labels or string labels consistently.")
        groups.setdefault(label, []).append(i)

    pools = [np.asarray(rows) for rows in groups.values()]
    # A fixed random class order resolves ties without favoring the first label.
    pools = [pools[i] for i in rng.permutation(len(pools))]
    shares = np.array([1 if equal else len(rows) for rows in pools])
    available = np.array([np.count_nonzero(weights[rows]) for rows in pools])
    schedule = _class_schedule(shares, available, size)
    result = np.empty(size, dtype=int)
    for group in np.unique(schedule):
        rows = pools[group]
        positions = np.flatnonzero(schedule == group)
        chosen = _weighted_draw(weights[rows], len(positions), rng)
        result[positions] = rows[chosen]
    return result


def _class_schedule(shares: np.ndarray, available: np.ndarray, size: int) -> np.ndarray:
    """Allocate successive positions by the largest shortfall from the target."""
    # Scale the target counts by the denominator to keep ties exact.
    total = shares.sum()
    shortfall = np.zeros_like(shares)
    schedule = np.empty(size, dtype=int)
    for i in range(size):
        shortfall += shares
        group = shortfall.argmax()
        if not available[group]:
            eligible = np.flatnonzero((shortfall == shortfall[group]) & (available > 0))
            if not eligible.size:
                raise ValueError("Too few positive-weight samples in a class for this allocation.")
            group = eligible[0]
        schedule[i] = group
        available[group] -= 1
        shortfall[group] -= total
    return schedule


def _weighted_draw(weights: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw without replacement, consuming the supplied private weight array."""
    remaining = size
    draws = []
    while remaining:
        # A tiny weight can round to zero relative to the largest one. If needed,
        # normalize again after drawing all currently representable probabilities.
        with np.errstate(under="ignore"):
            probabilities = weights / weights.max()
            probabilities /= probabilities.sum()
        count = min(remaining, int(np.count_nonzero(probabilities)))
        chosen = rng.choice(weights.size, size=count, replace=False, p=probabilities)
        draws.append(chosen)
        weights[chosen] = 0
        remaining -= count
    return np.concatenate(draws)


def null_circuit(num_qubits: int, *, state: str = "hadamard") -> QuantumCircuit:
    """Prepare a fixed input for a feature map followed by a separate ansatz.

    As in Figure 2 and Table 1, replace only the data encoding and keep the
    ansatz, measurement and class mapping unchanged. Neither pure state guarantees
    uniform output after the ansatz. For circuits with data re-uploading, the
    caller must also remove all later dependence on the sample.

    Args:
        num_qubits: Positive width of the encoding.
        state: Use ``"hadamard"`` for a product of plus states or ``"zero"``
            for the computational zero state.

    Returns:
        A fresh parameter-free circuit without measurements.

    Raises:
        ValueError: If the width or state name is invalid.
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, Integral) or num_qubits < 1:
        raise ValueError("The number of qubits must be a positive integer.")
    if not isinstance(state, str) or state not in ("hadamard", "zero"):
        raise ValueError("Choose 'hadamard' or 'zero' for the null state.")
    circuit = QuantumCircuit(int(num_qubits))
    if state == "hadamard":
        circuit.h(range(num_qubits))
    return circuit
