"""Finite-budget global-pool ADAPT-QSCI and HF-separated controls.

Core equations follow their respective papers. Shot budgets, molecules and R
are registered benchmark choices, not claimed reproductions of paper figures.
The HF-separated arm explicitly uses an exact two-determinant preparation with
Ry/CNOT/X gates, fully charged; this differs from the paper's greedy pool-only
initializer and is named accordingly. No CI eigenvector is prepared for free.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time,traceback
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from qualification import ROOT,OUTPUT,REFERENCES,physical,write,digest
sys.path.insert(0,str(ROOT/'native'))
from adapt_math import (Pauli,paper_pool,NamedHamiltonian,gradient_data,standard_angle,
    hf_gradient,hf_angle,update_state,perturbative_target)
from adapt_qualification import orbital_energies,source_hashes
from classical_controls import populations,spin_squared_action
from benchmark.ansatz import compile_logical,measurement_equivalent_circuit,resources
from run_experiment import readout,exact_readout
from frontierloop.singlet_cache import SingletEnergyCache
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Statevector,SparsePauliOp


def initialize(m,backend,valid,pool,separated,h,g):
    n=m['n_qubits'];hf=m['hf_id'];qc=QuantumCircuit(n)
    state=np.zeros(1<<n,complex)
    if not separated:
        state[hf]=1
        for wire in range(n):
            if hf>>wire&1:qc.x(wire)
        return state,qc,dict(kind='HF_product')
    ids,c=perturbative_target(backend,valid,hf,orbital_energies(m,h,g),n)
    if len(ids)!=2 or max(abs(c.imag))>1e-12:raise RuntimeError('Exact initializer requires two real amplitudes')
    a,b=map(int,ids);different=[q for q in range(n) if (a^b)>>q&1]
    if not different:raise RuntimeError('Identical initial configurations')
    pivot=different[0];angle=2*np.arctan2(float(c[1].real),float(c[0].real));qc.ry(angle,pivot)
    for q in different[1:]:qc.cx(pivot,q)
    for q in range(n):
        if a>>q&1:qc.x(q)
    state[ids]=c;compiled=compile_logical(qc)
    overlap=abs(np.vdot(state,Statevector.from_instruction(compiled).data))**2
    if abs(overlap-1)>1e-10:raise RuntimeError('Exact initial preparation mismatch')
    return state,qc,dict(kind='MP_two_determinant_exact_Ry_CNOT_X',ids=ids.tolist(),coefficients=c.real.tolist(),
        independent_fidelity=float(overlap),resources=resources(compiled,1,1),
        differs_from_paper_greedy_pool_preparation=True)


def selected(counts,valid,hf,D,separated):
    rank=sorted(((x,c) for x,c in counts.items() if x in valid),key=lambda z:(-z[1],z[0]))
    ids=[x for x,_ in rank]
    if separated:ids=[hf]+[x for x in ids if x!=hf]
    if not ids:raise RuntimeError('No valid observed configurations')
    return ids[:D]


def raw_solve(backend,ids,n):
    H=backend.matrix(ids,ids);w,v=eigh(H,subset_by_index=(0,0));E=float(w[0]);c=v[:,0]
    residual=float(np.linalg.norm(H@c-E*c))
    spin_action={}
    for x,coef in zip(ids,c):
        for y,value in spin_squared_action(x,n).items():spin_action[y]=spin_action.get(y,0.)+value*coef
    s2=float(np.vdot(c,np.array([spin_action.get(x,0.) for x in ids])).real)
    if residual>1e-8:raise RuntimeError('Selected CI residual failed')
    return E,c,dict(energy_Ha=E,actual_d=len(ids),spin_square=s2,residual_norm=residual,selected_ids=ids)


def run(case,seed,method,Ns,D=16,R=4):
    from pyscf import lib
    lib.num_threads(1)
    q=json.loads((OUTPUT/'adapt-controls/qualification.json').read_text())
    if q['software']!=source_hashes() or not q['all_passed']:raise RuntimeError('Current math qualification missing')
    config=dict(case=case,seed=seed,method=method,shots_per_iteration=Ns,raw_CI_cap=D,common_readout_R=R,
        total_model_shots=100000,construction_fraction=.5,CPU_cap_seconds=60,max_iterations=64,
        energy_change_tolerance_Ha=1e-5)
    directory=OUTPUT/'adapt-controls/runs'/method/case/f'Ns{Ns}-D{D}-{seed}'
    if (directory/'result.json').exists():
        previous=json.loads((directory/'result.json').read_text())
        if previous['config']!=config:raise RuntimeError('Configuration drift')
        return previous
    if (directory/'started.json').exists():raise RuntimeError('Nonterminal run requires reconciliation')
    write(directory/'started.json',dict(pid=os.getpid(),config=config,started_unix=time.time()))
    start=time.perf_counter();cpu=time.process_time()
    try:
        m,h,g=physical(case);n=m['n_qubits'];hf=m['hf_id'];backend=NamedHamiltonian(sp.load_npz(REFERENCES/case/'hamiltonian.npz'))
        valid=set(x for x in range(1<<n) if tuple(a.bit_count() for a in populations(x,m['norb']))==(m['nalpha'],m['nbeta']))
        pool=paper_pool(n);separated=method=='hf-separated-exact2'
        state,qc,initialization=initialize(m,backend,sorted(valid),pool,separated,h,g)
        rotations=[];history=[];pilot=0;total_cnot_applications=0;previous=None;stop='ITERATION_CAP'
        rng=np.random.default_rng(int(digest(['adapt-independent-20261201',config,m['problem_id']])[:16],16))
        def sample(shots,role):
            nonlocal total_cnot_applications
            compiled,removed=measurement_equivalent_circuit(qc);rr=resources(compiled,len(rotations)+int(separated),len(rotations))
            probs=abs(state)**2;probs/=probs.sum();counts=rng.multinomial(shots,probs)
            observed={int(x):int(counts[x]) for x in np.flatnonzero(counts)}
            total_cnot_applications+=shots*rr['cnot_count']
            write(directory/'samples'/f'{role}.json',dict(shots=shots,counts=observed,resources=rr,terminal_diagonal_gates_removed=removed))
            return observed,rr
        for iteration in range(64):
            if time.process_time()-cpu>=60:stop='CPU_CAP';break
            if pilot+Ns>50000:stop='PILOT_SHOT_CAP';break
            observed,rr=sample(Ns,f'pilot-{iteration}');pilot+=Ns
            ids=selected(observed,valid,hf,D,separated);E,c,ci_info=raw_solve(backend,ids,m['norb'])
            row=dict(iteration=iteration,raw_CI=ci_info,pilot_shots=pilot,resources=rr,
                valid_sector_fraction=sum(v for x,v in observed.items() if x in valid)/Ns,
                raw_HF_frequency=observed.get(hf,0)/Ns,rotations_before=len(rotations))
            history.append(row)
            if previous is not None and abs(E-previous)<1e-5:stop='PAPER_ENERGY_CHANGE';break
            previous=E
            if separated:
                kept=[i for i,x in enumerate(ids) if x!=hf];ids=[ids[i] for i in kept];c=c[kept];norm=np.linalg.norm(c)
                if norm<1e-12:stop='ZERO_NON_HF_CI_COMPONENT';break
                c=c/norm
            A=backend.expectation(ids,c)
            gg=gradient_data(backend,ids,c,pool,hf=hf if separated else None)
            if separated:
                EHF=m['hf_energy_Ha'];v=float((backend.matrix([hf],ids)@c)[0].real)
                gradients=[hf_gradient(EHF,A,x['C'],v,x['rH'],x['rS']) for x in gg]
            else:gradients=[x['C'] for x in gg]
            chosen=min(range(len(pool)),key=lambda i:(-abs(gradients[i]),i));op=pool[chosen]
            if abs(gradients[chosen])<1e-12:stop='ZERO_POOL_GRADIENT';break
            ii,vv=op.act(ids,c);B=backend.expectation(ii,vv)
            if separated:
                theta,surrogate,calls=hf_angle(EHF=EHF,A=A,B=B,v=v,**gg[chosen])
            else:theta,surrogate=standard_angle(A,B,gg[chosen]['C']);calls=1
            state=update_state(state,op,theta);qc.append(PauliEvolutionGate(SparsePauliOp(op.label),time=-theta),range(n))
            rotations.append((op.label,theta));row.update(chosen_label=op.label,gradient=gradients[chosen],theta=theta,
                surrogate_energy_Ha=surrogate,classical_angle_calls=calls)
            write(directory/'history.json',history)
        construction_CPU=time.process_time()-cpu
        observed,rr=sample(100000-pilot,'independent-final')
        vector=Statevector.from_instruction(compile_logical(qc)).data
        infidelity=float(1-abs(np.vdot(state,vector))**2)
        if abs(infidelity)>1e-8:raise RuntimeError('Independent final circuit verification failed')
        ids=selected(observed,valid,hf,D,separated);_,_,raw=raw_solve(backend,ids,m['norb'])
        cache=SingletEnergyCache(m,h,g);common=readout(m,h,g,observed,R,cache)
        probabilities={int(x):float(abs(state[x])**2) for x in np.flatnonzero(abs(state)**2>1e-24) if int(x) in valid}
        exact=exact_readout(m,h,g,probabilities,R)
        np.savez_compressed(directory/'final-state.npz',state=state,ids=np.array(sorted(observed)),counts=np.array([observed[x] for x in sorted(observed)]))
        result=dict(status='COMPLETED',config=config,stop=stop,initialization=initialization,history=history,
            rotations=rotations,pool_size=len(pool),raw_native_final=raw,common_final=common,exact_common_final=exact,
            resources=rr,pilot_model_shots=pilot,final_model_shots=100000-pilot,total_model_shots=100000,actual_QPU_shots=0,
            total_CNOT_applications=total_cnot_applications,construction_CPU_seconds=construction_CPU,
            total_CPU_seconds=time.process_time()-cpu,total_wall_seconds=time.perf_counter()-start,
            named_H_matrix_requests=backend.matrix_entry_requests,named_H_sparse_actions=backend.sparse_actions,
            independent_circuit_infidelity=infidelity,reference_information_used=False,
            original_paper_figures_reproduced=False,final_evaluation_independent_of_search_samples=True)
        write(directory/'result.json',result)
        print(json.dumps(dict(case=case,method=method,Ns=Ns,seed=seed,stop=stop,iterations=len(history),energy=common['energy_Ha'])),flush=True)
        return result
    except BaseException as exc:
        write(directory/'failure.json',dict(config=config,error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--method',choices=['adapt-qsci','hf-separated-exact2'],required=True);p.add_argument('--shots',type=int,default=1024)
    p.add_argument('--raw-d',type=int,default=16);p.add_argument('--final-r',type=int,default=4);a=p.parse_args()
    run(a.case,a.seed,a.method,a.shots,a.raw_d,a.final_r)
