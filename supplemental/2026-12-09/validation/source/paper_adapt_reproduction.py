"""ADAPT-QSCI noiseless paper settings, independently implemented.

Uses published R, never reference-state amplitudes. Author seeds/tie policy are
unavailable: statistical/qualitative reproduction, not bitwise reproduction.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse, hashlib, json, time, traceback
import numpy as np
from scipy.linalg import eigh
import openfermion as of
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qualification import OUTPUT, write, digest
from paper_adapt_inputs import load, CASES
from adapt_math import NamedHamiltonian, paper_pool, gradient_data, standard_angle, update_state

DEST=OUTPUT/'adapt-paper-reproduction'

def valid_sector(m):
    n=m['n_qubits'];na=m['nalpha'];nb=m['nbeta']
    return {x for x in range(1<<n) if
        sum((x>>(n-1-2*i))&1 for i in range(m['norb']))==na and
        sum((x>>(n-2-2*i))&1 for i in range(m['norb']))==nb}

def choose(counts, valid, R, shots):
    eligible=[int(x) for x in np.flatnonzero(counts) if int(x) in valid and counts[x]/shots>=1e-10]
    return sorted(eligible,key=lambda x:(-int(counts[x]),x))[:R]

def solve(backend, ids, spin):
    H=backend.matrix(ids,ids);ew,ev=eigh(H,subset_by_index=(0,0));E=float(ew[0]);c=ev[:,0]
    residual=float(np.linalg.norm(H@c-E*c));s2=float(np.vdot(c,spin[ids][:,ids]@c).real)
    if residual>1e-8:raise RuntimeError('CI eigensolver residual')
    return E,c,dict(energy_Ha=E,actual_D=len(ids),spin_square=s2,CI_residual=residual,ids=ids)

def run(case, seed, role):
    from pyscf import lib
    lib.num_threads(1)
    spec=CASES[case.removesuffix('_symmetry')]
    config=dict(case=case,seed=seed,role=role,R=spec['paper_R'],Ns=spec['Ns'],
        energy_change_tolerance_Ha=1e-5,frequency_cutoff=1e-10,
        max_iterations_safety=256,CPU_seconds_safety=600,
        selection='largest absolute full CI commutator',angle='analytic, older angles fixed',
        tie_policy='first exact maximum in paper_pool enumeration; observed counts then integer ID',
        extra_independent_final_draws=spec['Ns'])
    folder=DEST/role/case/str(seed)
    if (folder/'result.json').exists():
        r=json.loads((folder/'result.json').read_text());assert r['config']==config;return r
    if (folder/'started.json').exists():raise RuntimeError('Reconcile nonterminal trial before reuse')
    write(folder/'started.json',dict(config=config,pid=os.getpid(),unix=time.time()))
    start=time.perf_counter();cpu=time.process_time()
    try:
        m,h,g,H=load(case);backend=NamedHamiltonian(H);n=m['n_qubits'];pool=paper_pool(n);valid=valid_sector(m)
        spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=n).tocsr()
        state=np.zeros(1<<n,complex);state[m['hf_id']]=1
        qc=QuantumCircuit(n)
        for q in range(n):
            if (m['hf_id']>>q)&1:qc.x(q)
        seed_words=[int(digest(['paper-adapt-v1',case,seed,m['problem_id'],x])[:16],16) for x in ('search','evaluation')]
        rng=np.random.default_rng(seed_words[0]);final_rng=np.random.default_rng(seed_words[1])
        history=[];rotations=[];draws=[];probs_rows=[];CNOT=0;applications=0;stop='ITERATION_SAFETY_CAP'
        previous=None
        for iteration in range(config['max_iterations_safety']):
            if time.process_time()-cpu>config['CPU_seconds_safety']:stop='CPU_SAFETY_CAP';break
            probabilities=abs(state)**2;probabilities/=probabilities.sum()
            counts=rng.multinomial(spec['Ns'],probabilities);draws.append(counts);probs_rows.append(probabilities)
            ids=choose(counts,valid,spec['paper_R'],spec['Ns'])
            if not ids:raise RuntimeError('No valid measured configurations')
            E,c,ci=solve(backend,ids,spin);applications+=spec['Ns']*CNOT
            row=dict(iteration=iteration,rotations_before=len(rotations),paper_CNOT=CNOT,CI=ci,
                input_energy_Ha=float(np.vdot(state,H@state).real),
                valid_draws=int(sum(counts[x] for x in valid)),shots=spec['Ns'])
            history.append(row)
            if previous is not None and abs(E-previous)<config['energy_change_tolerance_Ha']:
                stop='PAPER_ENERGY_CHANGE';break
            previous=E
            if iteration+1==config['max_iterations_safety']:break
            gradients=[x['C'] for x in gradient_data(backend,ids,c,pool)]
            chosen=max(range(len(pool)),key=lambda i:abs(gradients[i]));op=pool[chosen]
            ii,pc=op.act(ids,c);B=backend.expectation(ii,pc)
            theta,objective=standard_angle(E,B,gradients[chosen])
            row.update(gradients=gradients,selected_index=chosen,selected_label=op.label,
                theta=theta,A=E,B=B,C=gradients[chosen],angle_objective_Ha=objective,
                exact_tied_maxima=sum(abs(v)==abs(gradients[chosen]) for v in gradients))
            state=update_state(state,op,theta)
            qc.append(PauliEvolutionGate(SparsePauliOp(op.label),time=-theta),range(n))
            rotations.append([op.label,theta]);CNOT+=2*(sum(p!='I' for p in op.label)-1)
            write(folder/'history.json',history)
        construction_CPU=time.process_time()-cpu
        final_prob=abs(state)**2;final_prob/=final_prob.sum()
        final_counts=final_rng.multinomial(spec['Ns'],final_prob)
        ids=choose(final_counts,valid,spec['paper_R'],spec['Ns']);_,_,independent=solve(backend,ids,spin)
        # Qiskit independently evolves the unoptimized circuit, preserving the
        # paper's standard CNOT accounting (2 for weight2, 6 for weight4).
        qvec=Statevector.from_instruction(qc.decompose(reps=2)).data
        max_state_diff=float(np.max(abs(qvec-state)));fidelity=float(abs(np.vdot(qvec,state))**2)
        if max_state_diff>1e-9 or abs(1-fidelity)>1e-9:raise RuntimeError('Independent state mismatch')
        write(folder/'history.json',history)
        np.savez_compressed(folder/'sampling.npz',counts=np.asarray(draws),probabilities=np.asarray(probs_rows),
                            independent_counts=final_counts,final_state=state)
        r=dict(status='COMPLETED',config=config,history=history,rotations=rotations,stop=stop,
            paper_reported_final=history[-1]['CI'],independent_final=independent,
            paper_model_shots=len(history)*spec['Ns'],extra_validation_model_shots=spec['Ns'],actual_QPU_shots=0,
            paper_total_CNOT_applications=applications,extra_validation_CNOT_applications=spec['Ns']*CNOT,
            final_paper_CNOT=CNOT,pool_size=len(pool),construction_CPU_seconds=construction_CPU,
            total_CPU_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,
            Qiskit_max_state_difference=max_state_diff,Qiskit_fidelity=fidelity,
            reference_coefficients_accessed=False,published_R_is_oracle_informed=True,
            input_problem_id=m['problem_id'],physical_artifact_hashes=m['artifact_hashes'],
            sampling_sha256=hashlib.sha256((folder/'sampling.npz').read_bytes()).hexdigest(),
            rng_search_seed=seed_words[0],rng_evaluation_seed=seed_words[1],
            full_paper_reproduced=False,scope='Noiseless ADAPT-QSCI only; excludes ADAPT-VQE, noisy figures, bitwise author trajectories')
        write(folder/'result.json',r)
        print(json.dumps(dict(case=case,seed=seed,stop=stop,iterations=len(history),CNOT=CNOT,E=r['paper_reported_final']['energy_Ha'],CPU=construction_CPU)),flush=True)
        return r
    except BaseException as exc:
        write(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',required=True,type=int)
    p.add_argument('--role',choices=['pilot','production'],required=True);a=p.parse_args();run(a.case,a.seed,a.role)
