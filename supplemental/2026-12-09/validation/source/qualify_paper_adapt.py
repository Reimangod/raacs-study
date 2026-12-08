"""Check paper-setting pilots with independent Qiskit operator matrices."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
import numpy as np
from scipy.linalg import eigh
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp,Statevector
from qualification import ROOT,write
from paper_adapt_inputs import load
from paper_adapt_reproduction import DEST
from adapt_math import paper_pool

def main():
    results=[]
    for case in ('H4_R1.0','H6_R1.0','N2_R2.0_symmetry'):
        folder=DEST/'pilot'/case/'120700';r=json.loads((folder/'result.json').read_text());m,h,g,H=load(case)
        pool=paper_pool(m['n_qubits']);errors=dict(gradient=0.,finite_difference=0.,angle_minimum=0.,state=0.)
        points=sorted(set((0,(len(r['history'])-2)//2,len(r['history'])-2)));checked=0
        for k in points:
            row=r['history'][k];ids=row['CI']['ids'];ew,ev=eigh(H[ids][:,ids].toarray(),subset_by_index=(0,0))
            c=np.zeros(H.shape[0],complex);c[ids]=ev[:,0];hc=H@c
            computed=[]
            for index,p in enumerate(pool):
                P=SparsePauliOp(p.label).to_matrix(sparse=True);pc=P@c
                value=float((1j*(np.vdot(c,H@pc)-np.vdot(c,P@hc))).real)
                computed.append(value);checked+=1
                errors['gradient']=max(errors['gradient'],abs(value-row['gradients'][index]))
                if index==row['selected_index']:
                    eps=1e-5
                    def energy(t):
                        v=np.cos(t)*c+1j*np.sin(t)*pc
                        return float(np.vdot(v,H@v).real)
                    errors['finite_difference']=max(errors['finite_difference'],abs((energy(eps)-energy(-eps))/(2*eps)-value))
                    A=energy(0);B=float(np.vdot(pc,H@pc).real)
                    expected=float(eigh(np.array([[A,value/2],[value/2,B]]),eigvals_only=True)[0])
                    errors['angle_minimum']=max(errors['angle_minimum'],abs(energy(row['theta'])-expected),abs(energy(row['theta'])-row['angle_objective_Ha']))
            # Independent summation may resolve nearly equal gradients differently.
            assert max(abs(x) for x in computed)-abs(computed[row['selected_index']])<1e-10
        qc=QuantumCircuit(m['n_qubits'])
        for q in range(m['n_qubits']):
            if (m['hf_id']>>q)&1:qc.x(q)
        for label,theta in r['rotations']:
            qc.append(PauliEvolutionGate(SparsePauliOp(label),time=-theta),range(m['n_qubits']))
        with np.load(folder/'sampling.npz') as a:state=a['final_state']
        errors['state']=float(np.max(abs(Statevector.from_instruction(qc.decompose(reps=2)).data-state)))
        assert max(errors.values())<1e-7,errors
        results.append(dict(case=case,contexts=points,operator_checks=checked,errors=errors,stop=r['stop']))
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('paper_adapt_reproduction.py','paper_adapt_inputs.py','adapt_math.py','qualify_paper_adapt.py')}
    out=dict(status='PASSED',engineering_trials=3,pilots_excluded_from_production=True,tests=results,software=hashes,
        note='Pilot H4/H6 used direct Qiskit exponentiation; production uses exact elementary-gate decomposition. Both checked against saved final vectors.')
    write(DEST/'implementation-qualification.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
