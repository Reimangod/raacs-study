"""Support-growth theorem checks and actual classical circuit simulation costs.

This is a diagnostic of the native QE circuit family, not of arbitrary quantum
circuits, arbitrary correlated initial states, or all QSCI/SQD methods.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,hashlib
from itertools import combinations
from pathlib import Path
import numpy as np
from qualification import ROOT,OUTPUT,write
sys.path.insert(0,str(ROOT/'native'))
from paperstudy.sparse_raacs import evolve,local_unitary
from benchmark.local_sampler_primitives import LocalQE
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def profile(n,L,max_states=100000):
    # HF-like product with the first half of spin orbitals occupied.
    # For n divisible by 4, these exchanges conserve both spin populations.
    occupied=n//2;hf=sum(1<<(n-1-q) for q in range(occupied))
    actions=[dict(source=[j%occupied],target=[j%occupied+occupied],theta=float(np.pi/8)) for j in range(L)]
    for a in actions:LocalQE(tuple(a['source']),tuple(a['target']),n)
    local_unitary.cache_clear();cpu=time.process_time();wall=time.perf_counter();state={hf:1.+0j};history=[];stop='COMPLETED'
    for i,a in enumerate(actions):
        try:state=evolve(state,a,n,max_states=max_states)
        except MemoryError:stop='EXACT_SUPPORT_CAP';break
        history.append(dict(operators=i+1,stored_support=len(state),nonzero_probability_above_1e24=sum(abs(v)**2>1e-24 for v in state.values())))
    seconds=time.perf_counter()-wall;cpu_seconds=time.process_time()-cpu
    independent=None
    if stop=='COMPLETED' and n<=12:
        qc=QuantumCircuit(n)
        for q in range(n):
            if hf>>q&1:qc.x(q)
        for a in actions:qc=LocalQE(tuple(a['source']),tuple(a['target']),n).append(qc,a['theta'])
        dense=Statevector.from_instruction(qc).data;sparse=np.zeros_like(dense)
        for x,v in state.items():sparse[x]=v
        independent=float(1-abs(np.vdot(sparse,dense))**2)
        if abs(independent)>1e-9:raise RuntimeError('Dense independent simulation mismatch')
    return dict(n_qubits=n,requested_QE_operators=L,completed_QE_operators=len(history),stop=stop,
        history=history,final_stored_support=len(state),support_bound=2**len(history),
        norm_squared=float(sum(abs(v)**2 for v in state.values())),CPU_seconds=cpu_seconds,wall_seconds=seconds,
        approximate_Python_state_storage_bytes=sys.getsizeof(state)+sum(sys.getsizeof(x)+sys.getsizeof(v) for x,v in state.items()),
        independent_dense_infidelity=independent,amplitude_truncation=False,support_cap=max_states)


def main():
    checks=[]
    for k in (2,4):
        for source in combinations(range(k),k//2):
            target=tuple(q for q in range(k) if q not in source)
            for theta in (-np.pi/4,-np.pi/8,np.pi/8,np.pi/4,.173):
                _,U=local_unitary(source,target,float(theta));counts=np.count_nonzero(U,axis=0)
                maximum=int(max(counts));error=float(np.max(abs(U.conj().T@U-np.eye(1<<k))))
                if maximum>2 or error>1e-10:raise RuntimeError('Two-branch QE structure violated')
                checks.append(dict(local_qubits=k,source=source,target=target,theta=theta,max_nonzeros_per_column=maximum,unitarity_error=error))
    rows=[]
    for n in (12,20,32,40,60):
        for L in (8,16):
            rows.append(profile(n,L))
            print(json.dumps({k:v for k,v in rows[-1].items() if k!='history'}),flush=True)
    # One explicit cap diagnostic. No silent truncation is allowed.
    rows.append(profile(40,20))
    actual=[]
    for f in sorted((OUTPUT/'runs').glob('phase*/*/*/result.json')):
        d=json.loads(f.read_text())
        for member in d['members']:
            L=len(member['actions']);support=member['support_size_above_1e24']
            if support>2**L:raise RuntimeError('Recorded support exceeds proved bound')
            actual.append(dict(source=str(f.relative_to(OUTPUT)),member_id=member['id'],L=L,support=support,bound=2**L))
    write(OUTPUT/'sparse-support-audit/results.json',dict(status='COMPLETED',local_unitary_checks=checks,profiles=rows,
        actual_completed_member_checks=actual,actual_run_snapshot=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        theorem='Each QE rotation maps a basis state to at most two basis states. Starting from a single determinant, L rotations have support <=2**L. K incoherently sampled circuits have union support <=K*2**L.',
        scope='native single/double qubit-excitation rotations and product-state initialization; not a general bound for correlated-reference QSCI',
        implication='For fixed L=8 and K<=4, the sampling distribution is exactly classically computable on at most 1024 union basis states, independently of register width; other classical search/CI costs remain.'))


if __name__=='__main__':main()
