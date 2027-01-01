.. _qiskit-machine-learning-utils-v-information:

Informed sampling for classifiers
==================================

.. automodule:: qiskit_machine_learning.utils.v_information
   :no-members:
   :no-inherited-members:
   :no-special-members:

Draw a subset from initialization scores
----------------------------------------

Use :func:`~qiskit_machine_learning.utils.v_information.select_subset` to
sample training indices without replacement. Given one score per candidate,
lower scores get more weight. Use the returned indices to select the same
rows from the features and labels.

For each random initialization, predict the class probabilities for the training
pool and for one fixed input. Keep the same trainable gates, readout and class
order in both circuits. Use :func:`~qiskit_machine_learning.utils.v_information.null_circuit`
to replace the feature map with a Hadamard on each qubit or the all-zero state.

Pass the candidate labels as ``stratify`` to keep the class proportions
close to those in the training pool. For example, the pool below contains
two examples of class 0 and four of class 1. A three-row draw selects one
example of class 0 and two of class 1.

.. doctest::

    >>> from qiskit_machine_learning.utils.v_information import (
    ...     pointwise_information, select_subset
    ... )
    >>> labels = [0, 0, 1, 1, 1, 1]
    >>> data = [[0.2, 0.8], [0.7, 0.3], [0.6, 0.4], [0.4, 0.6], [0.1, 0.9], [0.8, 0.2]]
    >>> scores = pointwise_information(data, [0.5, 0.5], labels, classes=[0, 1])
    >>> rows = select_subset(scores, 3, seed=42, stratify=labels)
    >>> sorted(labels[i] for i in rows)
    [0, 1, 1]
    >>> rows = select_subset(scores, 4, seed=42, stratify=labels, allocation="equal")
    >>> sorted(labels[i] for i in rows)
    [0, 0, 1, 1]

The maximum score comes from the whole pool. The sampler normalizes the
resulting weights within each class. Use ``allocation="equal"`` for equal
class counts or omit ``stratify`` to draw from the pool without quotas.
Scoring requires labels for the entire training pool. Keep test examples
out of this step.

To try several budgets, draw the largest subset once and take the first
``k`` indices for each smaller budget.

See *Informed Sampling for Quantum Classifiers* in the
:doc:`tutorial gallery <../tutorials/index>` for a Wisconsin dataset example.
It uses :class:`~qiskit_machine_learning.neural_networks.SamplerQNN` with
1,024 shots to select 16 training rows and compare macro F1 over ten runs.
