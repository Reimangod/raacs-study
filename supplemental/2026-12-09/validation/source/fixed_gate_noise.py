"""Full density-matrix simulation of local depolarization immediately after each CNOT."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
import json, math, hashlib, itertools
from pathlib import Path
import numpy as np
from numba import njit
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator,Statevector
from qiskit.transpiler import CouplingMap
from qualification import OUTPUT,write
from score_search_v2 import BASE,operator_pool
from audit_score_v2 import Independent,load_trajectory
from spin_budget import select
from classical_controls import populations,Solver
from raacsnext.sampler import circuit_from_actions
from benchmark.ansatz import measurement_equivalent_circuit
DIR=OUTPUT/"fixed-gate-noise-v1"

@njit
def apply_single(rho,q,u):
    dim=len(rho)
    z=1<<q
    for a in range(0,dim,2*z):
        for i in range(a,a+z):
            for b in range(0,dim,2*z):
                for j in range(b,b+z):
                    x=u[0,0]*rho[i,j]+u[0,1]*rho[i+z,j]
                    y=u[0,0]*rho[i,j+z]+u[0,1]*rho[i+z,j+z]
                    v=u[1,0]*rho[i,j]+u[1,1]*rho[i+z,j]
                    w=u[1,0]*rho[i,j+z]+u[1,1]*rho[i+z,j+z]
                    rho[i,j]=x*u[0,0].conjugate()+y*u[0,1].conjugate()
                    rho[i,j+z]=x*u[1,0].conjugate()+y*u[1,1].conjugate()
                    rho[i+z,j]=v*u[0,0].conjugate()+w*u[0,1].conjugate()
                    rho[i+z,j+z]=v*u[1,0].conjugate()+w*u[1,1].conjugate()

@njit
def noisy_cx(rho,control,target,p):
    dim=len(rho);c=1<<control;t=1<<target
    for i in range(dim):
        if i&c and not i&t:
            for j in range(dim):
                rho[i,j],rho[i|t,j]=rho[i|t,j],rho[i,j]
    for i in range(dim):
        for j in range(dim):
            if j&c and not j&t:
                rho[i,j],rho[i,j|t]=rho[i,j|t],rho[i,j]
    if p:
        # Decompose by the two target-system bit values on bra/ket.
        for i in range(dim):
            for j in range(dim):
                if ((i^j)&(c|t))!=0:
                    rho[i,j]*=1.-p
                elif (i&(c|t))==0:
                    avg=(rho[i,j]+rho[i|c,j|c]+rho[i|t,j|t]+rho[i|c|t,j|c|t])*(p/4)
                    for mask in (0,c,t,c|t):
                        rho[i|mask,j|mask]=rho[i|mask,j|mask]*(1.-p)+avg

def simulate(qc,p):
    dim=1<<qc.num_qubits
    rho=np.zeros((dim,dim),complex);rho[0,0]=1.
    pending={}
    def flush(q):
        if q in pending:apply_single(rho,q,pending.pop(q))
    for inst in qc.data:
        wires=[qc.find_bit(q).index for q in inst.qubits]
        if len(wires)==1:
            q=wires[0];u=np.asarray(Operator(inst.operation).data)
            pending[q]=u@pending[q] if q in pending else u
        else:
            assert inst.operation.name=="cx"
            for q in wires:flush(q)
            noisy_cx(rho,*wires,p)
    for q in list(pending):flush(q)
    return rho

def qualify():
    from qiskit.quantum_info import Pauli
    qc=QuantumCircuit(3);qc.h(2);qc.sx(0);qc.cx(2,0);qc.ry(.43,2);qc.cx(0,1);qc.s(0)
    worst=0.
    for p in (0.,.001,.31,1.):
        expected=np.zeros((8,8),complex);expected[0,0]=1.
        for inst in qc.data:
            q=[qc.find_bit(w).index for w in inst.qubits]
            layer=QuantumCircuit(3);layer.append(inst.operation,q);u=Operator(layer).data
            expected=u@expected@u.conj().T
            if len(q)==2:
                expanded=np.zeros_like(expected)
                for labels in itertools.product("IXYZ",repeat=2):
                    word=list("III")
                    for k,label in zip(q,labels):word[2-k]=label
                    pauli=Pauli("".join(word)).to_matrix()
                    expanded+=pauli@expected@pauli.conj().T/16
                expected=(1-p)*expected+p*expanded
        difference=float(np.max(abs(simulate(qc,p)-expected)));assert difference<1e-12;worst=max(worst,difference)
    return worst

def main():
    DIR.mkdir(exist_ok=True)
    protocol=dict(case="H6_R2.2",depth=8,source_seed=120900,indices=[481,323],theta=math.pi/8,
        topology=["all-to-all","line"],transpiler_seed=921,depolarizing_p=[0,.001,.01],
        channel="After each CX: (1-p)rho + p (I_pair/4 tensor Tr_pair rho). No other noise.",
        primary="Independent 95872-shot readouts, 100 repetitions per circuit and noise level; reject wrong spin populations, count all attempts; strict singlet CI cap 128.",
        scope="Two post hoc fixed candidates, no adaptive noisy reconstruction. Population counts fixed, no calibration assumed.")
    write(DIR/"protocol.json",protocol)
    write(DIR/"qualification.json",dict(max_density_error=qualify(),method="Full complex density against independent 16-Pauli Kraus expansion on three qubits, both CNOT directions and four noise strengths."))
    model=Independent("H6_R2.2");m=model.m
    source=load_trajectory(BASE/"runs/full/full/H6_R2.2/120900")["records"][7]["parents"][0]
    parent=circuit_from_actions(m,source["actions"]);ops=operator_pool(m["n_qubits"]);solver=Solver(m,model.h,model.g)
    n=parent.num_qubits;sector=np.array([i in model.index for i in range(1<<n)])
    rows=[]
    for topology in protocol["topology"]:
        cmap=CouplingMap.from_full(n) if topology=="all-to-all" else CouplingMap.from_line(n)
        for idx in protocol["indices"]:
            original=ops[idx].append(parent,math.pi/8)
            ideal=abs(Statevector.from_instruction(original).data)**2
            sampled,_=measurement_equivalent_circuit(original)
            routed=transpile(sampled,basis_gates=["rz","sx","x","cx"],coupling_map=cmap,
                optimization_level=3,initial_layout=list(range(n)),seed_transpiler=921)
            perm=routed.layout.final_index_layout();logical=np.arange(1<<n)
            mapping=sum(((logical>>i)&1)<<j for i,j in enumerate(perm))
            for p in protocol["depolarizing_p"]:
                path=DIR/f"{topology}-{idx}-{p}.json"
                if path.exists():
                    rows.append(json.loads(path.read_text()));continue
                if p:
                    rho=simulate(routed,p)
                    diagonal=rho.diagonal().copy(); hermitian=max(np.max(abs(rho[i]-rho[:,i].conj())) for i in range(0,len(rho),59))
                    assert hermitian<1e-10 and max(abs(diagonal.imag))<1e-12
                    prob=diagonal.real[mapping];del rho
                else:
                    prob=(abs(Statevector.from_instruction(routed).data)**2)[mapping]
                    assert max(abs(prob-ideal))<1e-10
                assert min(prob)>-1e-12 and abs(prob.sum()-1)<1e-10
                prob=np.maximum(prob,0);prob/=prob.sum();valid_mass=float(prob[sector].sum())
                trials=[]
                for k in range(100):
                    seed=int.from_bytes(hashlib.sha256(str(("gate-noise-1",topology,idx,p,k)).encode()).digest()[:8],"big")
                    counts=np.random.default_rng(seed).multinomial(95872,prob)
                    ids,_=select(m,{int(i):int(counts[i]) for i in np.flatnonzero(sector & (counts>0))},128)
                    e=model.independent_energy(ids)
                    if k in (0,99):assert abs(e-solver.solve(ids)["energy_Ha"])<1e-9
                    trials.append(dict(seed=seed,accepted=int(sum(counts[sector])),energy_Ha=e,dimension=len(ids)))
                np.savez_compressed(path.with_suffix(".npz"),probabilities=prob)
                row=dict(topology=topology,operator=idx,p=p,nCX=int(routed.count_ops()["cx"]),valid_mass=valid_mass,
                    mean_energy_Ha=float(np.mean([t["energy_Ha"] for t in trials])),trials=trials)
                write(path,row);rows.append(row)
                print(topology,idx,p,row["nCX"],valid_mass,row["mean_energy_Ha"],flush=True)
    assert len(rows)==12
    write(DIR/"summary.json",dict(groups=[{k:v for k,v in r.items() if k!="trials"} for r in rows],
        measurements=12*100*95872,new_constructions=0,actual_QPU_shots=0))
if __name__=="__main__":main()
