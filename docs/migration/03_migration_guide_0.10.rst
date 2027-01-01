Qiskit Machine Learning v0.10 Migration Guide
=============================================

Specifying circuit width
------------------------

In 0.9, ``VQC(num_qubits=2)`` built a two-qubit feature map and ansatz.
In 0.10, pass the feature map directly. The classifier uses its width to
build the default ansatz.

.. code-block:: python

    from qiskit.circuit.library import zz_feature_map
    from qiskit_machine_learning.algorithms import VQC

    classifier = VQC(feature_map=zz_feature_map(2))

The same change applies to :class:`~qiskit_machine_learning.algorithms.VQR`,
:func:`~qiskit_machine_learning.circuit.library.qnn_circuit` and
:func:`~qiskit_machine_learning.utils.derive_num_qubits_feature_map_ansatz`.
All four APIs now take keyword arguments only. For example, replace
``VQC(None, my_map)`` with ``VQC(feature_map=my_map)``.

You can also pass just an ``ansatz`` to use the default feature map. If you
supply both circuits, their qubit counts must match. The library no longer
pads the smaller circuit.
