"""A reproducible exact-reference preparation cost, not the authors' optimized hardware circuit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import time
import numpy as np
import qiskit
from qiskit import QuantumCircuit,transpile,qpy
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qualification import ROOT,write
from qre_inputs import load
from qre_finite_prepare import BASE,CASE


def main():
    folder=BASE/'reference-circuit'
    if (folder/'result.json').exists():print((folder/'result.json').read_text());return
    if (folder/'started.json').exists():raise RuntimeError('Reconcile unfinished reference synthesis')
    m,h,g,ids,c=load(CASE);local=(ids>>4)&((1<<16)-1)
    assert np.all((ids>>20)==15) and np.all((ids&15)==0) and len(set(local))==len(local)
    vector=np.zeros(1<<16,dtype=complex);vector[local]=c;assert abs(np.linalg.norm(vector)-1)<1e-10
    write(folder/'started.json',dict(pid=os.getpid(),unix=time.time()))
    wall,cpu=time.perf_counter(),time.process_time()
    circuit=QuantumCircuit(16);circuit.append(StatePreparation(vector),range(16))
    compiled=transpile(circuit,basis_gates=['rz','sx','x','cx'],optimization_level=1,seed_transpiler=20261205)
    synthesis_wall=time.perf_counter()-wall;synthesis_cpu=time.process_time()-cpu
    write(folder/'synthesized.json',dict(CX=compiled.count_ops().get('cx',0),depth=compiled.depth(),
        total_operations=compiled.size(),synthesis_wall_seconds=synthesis_wall))
    prepared=Statevector.from_instruction(compiled).data
    overlap=np.vdot(vector,prepared);infidelity=float(abs(1-abs(overlap)**2))
    phase=overlap/abs(overlap);max_error=float(np.max(abs(prepared-phase*vector)))
    assert infidelity<1e-9 and max_error<1e-9
    with (folder/'reference.qpy').open('wb') as f:qpy.dump(compiled,f)
    report=dict(status='PASSED',active_qubits=16,full_system_qubits=24,frozen_core_X_gates=4,
        target_reference_determinants=len(ids),norm=float(np.linalg.norm(prepared)),infidelity=infidelity,max_phase_aligned_amplitude_error=max_error,
        gate_counts=dict(compiled.count_ops()),depth=compiled.depth(),
        synthesis_CPU_seconds=synthesis_cpu,synthesis_wall_seconds=synthesis_wall,
        total_CPU_seconds=time.process_time()-cpu,total_wall_seconds=time.perf_counter()-wall,
        library='Qiskit StatePreparation isometry synthesis',qiskit_version=qiskit.__version__,
        basis_gates=['rz','sx','x','cx'],optimization_level=1,coupling_map='all-to-all',
        scope='One constructive exact preparation cost; neither a lower bound nor the original evolutionary approximate preparation',
        paper_hardware_total_939_ZZPhase_not_used_as_this_cost=True,
        transport_and_projector_gates_not_included=True,hardware_noise_not_simulated=True,
        QPY_sha256=hashlib.sha256((folder/'reference.qpy').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'qre_reference_circuit.py').read_bytes()).hexdigest())
    write(folder/'result.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
