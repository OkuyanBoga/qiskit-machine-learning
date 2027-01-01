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

"""Fixed-width preparations for quantum neural networks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import DensityMatrix, Statevector

from ..exceptions import QiskitMachineLearningError

QuantumSample: TypeAlias = (
    QuantumCircuit
    | tuple[QuantumCircuit, Sequence[float] | Mapping | np.ndarray]
    | Statevector
    | DensityMatrix
)
QuantumInputs: TypeAlias = QuantumSample | Sequence[QuantumSample]
_QUANTUM = (QuantumCircuit, Statevector, DensityMatrix)


def _pair(value):
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], QuantumCircuit)
        and not isinstance(value[1], _QUANTUM)
        and not (
            isinstance(value[1], tuple) and value[1] and isinstance(value[1][0], QuantumCircuit)
        )
    )


def is_quantum_sample(value) -> bool:
    """Distinguish a single quantum preparation from a batch."""
    return isinstance(value, _QUANTUM) or _pair(value)


def quantum_samples(data, width: int) -> list | None:
    """Bind each preparation independently, leaving ordinary numeric inputs to the caller."""
    if is_quantum_sample(data):
        data = [data]
    elif isinstance(data, np.ndarray):
        if data.dtype != object or data.ndim != 1:
            return None
    elif not isinstance(data, (list, tuple)):
        return None
    if not any(is_quantum_sample(item) for item in data):
        return None

    samples = []
    for item in data:
        if _pair(item):
            item = item[0].assign_parameters(item[1])
        if not isinstance(item, _QUANTUM):
            raise QiskitMachineLearningError("Cannot mix numeric and quantum samples.")
        if item.num_qubits != width:
            raise QiskitMachineLearningError(f"Each quantum sample must have {width} qubits.")
        if isinstance(item, QuantumCircuit):
            if item.layout is not None:
                raise QiskitMachineLearningError("Pass logical preparations before transpilation.")
            if (
                item.num_parameters
                or item.num_clbits
                or {"reset", "initialize"}.intersection(item.count_ops())
            ):
                raise QiskitMachineLearningError(
                    "Provide a fully bound, unitary preparation circuit."
                )
        elif not item.is_valid():
            raise QiskitMachineLearningError("Invalid quantum state.")
        samples.append(item)
    return samples


def preparation(sample: QuantumCircuit | Statevector) -> QuantumCircuit:
    """Return a circuit that prepares a pure state."""
    if isinstance(sample, QuantumCircuit):
        return sample
    circuit = QuantumCircuit(sample.num_qubits)
    circuit.append(StatePreparation(sample), range(sample.num_qubits))
    return circuit
