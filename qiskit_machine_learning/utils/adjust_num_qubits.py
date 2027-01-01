# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2022, 2026.
# (C) Copyright UKRI-STFC (Hartree Centre) 2024, 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Determine the number of qubits used by a circuit."""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, z_feature_map, zz_feature_map

from ..exceptions import QiskitMachineLearningError
from ..utils.deprecation import issue_deprecation_msg


def _num_virtual_qubits(circuit: QuantumCircuit) -> int:
    """Return the input width, excluding ancillas added by transpilation."""
    if circuit.layout is None:
        return circuit.num_qubits
    return len(circuit.layout.final_index_layout(filter_ancillas=True))


def derive_num_qubits_feature_map_ansatz(
    num_qubits: int | None = None,
    feature_map: QuantumCircuit | None = None,
    ansatz: QuantumCircuit | None = None,
) -> tuple[int, QuantumCircuit, QuantumCircuit]:
    """
    Derive the number of qubits and construct any missing circuits.

    The supplied qubit counts must agree. If the feature map is omitted, use
    :func:`~qiskit.circuit.library.z_feature_map` for one qubit or
    :func:`~qiskit.circuit.library.zz_feature_map` otherwise. The default ansatz is
    :func:`~qiskit.circuit.library.real_amplitudes`.

    Args:
        num_qubits: Number of qubits (deprecated).
        feature_map: A feature map.
        ansatz: An ansatz.

    Returns:
        A tuple of number of qubits, feature map, and ansatz.

    Raises:
        QiskitMachineLearningError: If no argument is supplied or the qubit counts disagree.
    """
    candidates = {}

    if feature_map is not None:
        candidates["feature_map"] = feature_map.num_qubits
    if ansatz is not None:
        candidates["ansatz"] = ansatz.num_qubits
    if num_qubits is not None:
        candidates["num_qubits"] = num_qubits

    if not candidates:
        raise QiskitMachineLearningError(
            "Unable to determine number of qubits: "
            "provide `num_qubits` (int), `feature_map` (QuantumCircuit), "
            "or `ansatz` (QuantumCircuit)."
        )

    if len(set(candidates.values())) > 1:
        counts = ", ".join(f"{name}={count}" for name, count in candidates.items())
        raise QiskitMachineLearningError(
            f"Inconsistent qubit counts ({counts}). All supplied qubit counts must match."
        )

    if num_qubits is not None:
        issue_deprecation_msg(
            msg="The num_qubits argument is deprecated",
            version="0.9.1",
            remedy="Pass a feature_map or ansatz with the desired number of qubits instead.",
            period="6 months",
        )

    width = next(iter(candidates.values()))
    if feature_map is None:
        feature_map = z_feature_map(width) if width == 1 else zz_feature_map(width)
    if ansatz is None:
        ansatz = real_amplitudes(width)

    return width, feature_map, ansatz


# pylint: disable=unused-argument
def _adjust_num_qubits(circuit: QuantumCircuit, circuit_name: str, num_qubits: int) -> None:
    """
    Tries to adjust the number of qubits of the circuit by trying to set ``num_qubits`` properties.

    Args:
        circuit: A circuit to adjust.
        circuit_name: A circuit name, used in the error description.
        num_qubits: A number of qubits to set.

    Raises:
        QiskitMachineLearningError: if number of qubits can't be adjusted.

    """
    issue_deprecation_msg(
        msg="No longer in use",
        version="0.9.0",
        remedy="Check ",
        period="0 months",
    )
