import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def reduced_circuit_check(member, state, n):
    """Simulate actual compiled Qiskit gates, removing untouched HF spectator wires."""
    wires = sorted({n-1-int(q) for a in member['actions'] for q in a['source']+a['target']})
    mapping = {q: i for i, q in enumerate(wires)}
    original = member['circuit']
    reduced = QuantumCircuit(len(wires))
    reduced.global_phase = original.global_phase
    for ins in original.data:
        qs = [original.find_bit(q).index for q in ins.qubits]
        if all(q in mapping for q in qs):
            reduced.append(ins.operation, [mapping[q] for q in qs])
        elif any(q in mapping for q in qs) or ins.operation.name != 'x' or len(qs) != 1:
            raise RuntimeError('Cannot remove a nontrivial spectator gate')
    dense = Statevector.from_instruction(reduced).data
    expected = np.zeros_like(dense)
    spectator = None
    wire_mask = sum(1 << q for q in wires)
    for raw, value in state.items():
        outside = raw & ~wire_mask
        if spectator is None:
            spectator = outside
        assert outside == spectator
        index = sum(((raw >> q) & 1) << mapping[q] for q in wires)
        expected[index] += value
    probability_error = float(np.max(abs(abs(dense)**2-abs(expected)**2)))
    infidelity = float(abs(1-abs(np.vdot(expected, dense))**2))
    assert probability_error < 1e-10 and infidelity < 1e-9
    return dict(active_wires=len(wires), probability_error=probability_error,
                infidelity=infidelity, independent_backend='Qiskit compiled gates, untouched HF spectators removed')
