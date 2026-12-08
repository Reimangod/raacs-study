"""Coherent frozen-occupation flag circuit; counts separate from transport and reference preparation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import numpy as np
from qiskit import QuantumCircuit,transpile,qpy
from qiskit.circuit.library import RCCXGate
from qiskit.quantum_info import Statevector
from qualification import ROOT,write
from qre_finite_prepare import BASE


def main():
    out=BASE/'projector-circuit'
    if (out/'result.json').exists():print((out/'result.json').read_text());return
    q=QuantumCircuit(15)
    for wire in range(4,8):q.x(wire)
    nodes=[(0,1,8),(2,3,9),(4,5,10),(6,7,11),(8,9,12),(10,11,13)]
    for args in nodes:q.append(RCCXGate(),args)
    q.ccx(12,13,14)
    for args in reversed(nodes):q.append(RCCXGate().inverse(),args)
    for wire in range(4,8):q.x(wire)
    compiled=transpile(q,basis_gates=['rz','sx','x','cx'],optimization_level=0,seed_transpiler=20261206)
    rng=np.random.default_rng(20261206);checks=[]
    for trial in range(3):
        coefficients=rng.normal(size=256)+1j*rng.normal(size=256);coefficients/=np.linalg.norm(coefficients)
        v=np.zeros(1<<15,complex);v[:256]=coefficients
        actual=Statevector(v).evolve(compiled).data;expected=np.zeros_like(v)
        for raw,c in enumerate(coefficients):expected[raw|((raw==15)<<14)]=c
        overlap=np.vdot(expected,actual);error=float(np.max(abs(actual-overlap/abs(overlap)*expected)))
        assert error<1e-12
        checks.append(dict(coherent_input=trial,amplitude_error=error,
            flag1_probability=float(sum(abs(actual[x])**2 for x in range(1<<14,1<<15))),expected_flag1_probability=float(abs(coefficients[15])**2)))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'projector.qpy').open('wb') as f:qpy.dump(compiled,f)
    result=dict(status='PASSED',system_control_qubits=8,clean_work_qubits=6,flag_qubits=1,
        omitted_spectator_system_qubits=16,full_algorithm_total_qubits=31,
        reference_pattern='controls0..3occupied,4..7empty; flag1rejects',
        gate_counts=dict(compiled.count_ops()),depth=compiled.depth(),coherence_checks=checks,
        counts_exclude_reference_preparation_and_transport=True,
        scope='Direct unoptimized CNOT-basis construction of the balanced coherent flag circuit; not Reimei compilation',
        QPY_sha256=hashlib.sha256((out/'projector.qpy').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'qre_projector_circuit.py').read_bytes()).hexdigest())
    write(out/'result.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
