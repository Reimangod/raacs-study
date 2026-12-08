"""Relate the exact activation probability to the squared tangent norm."""
import itertools
from collections import Counter
import numpy as np
from qiskit.quantum_info import Operator
from qualification import OUTPUT, write
from score_search_v2 import operator_pool
from benchmark.local_sampler_primitives import qe_circuit

patterns = Counter()
for op in operator_pool(12):
    wires = sorted(op.source+op.target)
    patterns[tuple(wires.index(i) for i in op.source),tuple(wires.index(i) for i in op.target)] += 1
rows = []
rng = np.random.default_rng(121333)
for (source, target), count in patterns.items():
    n = len(source)+len(target)
    def unitary(angle):
        return Operator(qe_circuit(list(source),list(target),angle,n,big_endian=True)).data
    u0 = unitary(0.)
    phase = u0[0,0]/abs(u0[0,0])
    assert np.max(abs(u0/phase-np.eye(2**n)))<1e-12
    src,dst = [sum(1<<(n-1-i) for i in v) for v in (source,target)]
    mask = np.zeros(2**n)
    mask[[src,dst]]=1.
    eps=1e-5
    gen=(unitary(eps)-unitary(-eps))/(2*eps*phase)
    scale=abs(gen[dst,src])
    # For each local ordering determine orientation from the author's gate.
    sign=np.sign(gen[dst,src].real)
    A=np.zeros_like(gen)
    A[dst,src]=sign
    A[src,dst]=-sign
    scale_exact=round(2*scale)/2
    assert scale_exact>0 and abs(scale-scale_exact)<1e-8
    assert np.max(abs(gen-scale_exact*A))<1e-8
    residuals=[]
    for angle in (-.71,.43,1.2):
        expected=np.eye(2**n)+(np.cos(scale_exact*angle)-1)*np.diag(mask)+np.sin(scale_exact*angle)*A
        residuals.append(float(np.max(abs(unitary(angle)/phase-expected))))
    assert max(residuals)<1e-10
    max_real_error=0.
    for _ in range(50):
        v=rng.normal(size=len(mask))
        v/=np.linalg.norm(v)
        derivative=gen@v
        fs_metric=np.vdot(derivative,derivative).real-abs(np.vdot(v,derivative))**2
        gamma=float(np.dot(mask,v**2))
        max_real_error=max(max_real_error,abs(fs_metric-scale_exact**2*gamma))
    assert max_real_error<1e-8
    v=np.zeros(len(mask),complex)
    v[[src,dst]]=[1/np.sqrt(2),1j/np.sqrt(2)]
    tangent=gen@v
    complex_metric=float(np.vdot(tangent,tangent).real-abs(np.vdot(v,tangent))**2)
    assert abs(complex_metric)<1e-8
    rows.append(dict(source=source,target=target,operators=count,angular_scale=scale_exact,
                     max_exact_gate_error=max(residuals),max_real_FS_error=max_real_error,
                     complex_eigenstate_gamma=1,complex_eigenstate_FS_metric=complex_metric))
write(OUTPUT/'qe-metric-identity-v1/result.json',dict(patterns=rows,canonical_operators=sum(patterns.values()),actual_shots=0))
print(rows)
