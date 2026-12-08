"""Resource-matched singlet controls on two molecular inputs from the ADAPT-QSCI paper."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
from collections import Counter
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
import numpy as np
from scipy.linalg import eigh
import openfermion as of
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qualification import OUTPUT, digest, write
from paper_adapt_inputs import load, INPUTS
from adapt_math import NamedHamiltonian, paper_pool, gradient_data, standard_angle, update_state
from spin_budget import Cache, select
from score_search_v2 import Engine
from frontierloop.journal import Journal
from paperstudy.sparse_raacs import evolve
from report_score_v2 import contrast

BASE = OUTPUT / 'adapt-raacs-paper-inputs-v1'
CASES = ('H6_R1.0','N2_R1.7')
METHODS = ('ADAPT','RAACS')
SEEDS = range(122220,122230)
BUDGET = 100000

def distribution(counts):
    return {int(x):int(counts[x]) for x in np.flatnonzero(counts)}

def sample(state, seed, shots):
    probs = abs(state)**2
    return distribution(np.random.default_rng(seed).multinomial(shots, probs/probs.sum()))

def run_adapt(m, h, g, H, rid, folder):
    ni = m['n_qubits']
    cache, backend, pool = Cache(m,h,g), NamedHamiltonian(H), paper_pool(ni)
    state = np.zeros(1 << ni, complex)
    state[m['hf_id']] = 1
    qc = QuantumCircuit(ni)
    for b in range(ni):
        if (m['hf_id'] >> b)&1:
            qc.x(b)
    rows, rotations = [], []
    previous = None
    stop = 'DEPTH_CAP'
    for step in range(8):
        rs = int(digest([rid, 'stage', step])[:16], 16)
        counts = sample(state, rs, 516)
        sol, _ = cache.evaluate(counts,128)
        E = sol['energy_Ha']
        row = dict(step=step, seed=str(rs), counts=counts, energy_Ha=E)
        rows.append(row)
        if previous is not None and abs(previous-E)<1e-5:
            stop = 'ENERGY_CHANGE'
            break
        previous = E
        ids, c = sol['ids'], sol['coefficients']
        grad = [x['C'] for x in gradient_data(backend,ids,c,pool)]
        idx = max(range(len(pool)), key=lambda i: abs(grad[i]))
        op = pool[idx]
        ii, pc = op.act(ids,c)
        theta, _ = standard_angle(E, backend.expectation(ii,pc), grad[idx])
        row.update(chosen=op.label, grad=grad[idx], theta=theta)
        rotations.append([op.label,theta])
        state = update_state(state,op,theta)
        qc.append(PauliEvolutionGate(SparsePauliOp(op.label), time=-theta),range(ni))
    phi = Statevector.from_instruction(qc.decompose(reps=2)).data
    assert np.max(abs(phi-state)) < 1e-9
    pilot = 516*len(rows)
    rs = int(digest([rid, 'final'])[:16],16)
    counts = sample(state,rs,BUDGET-pilot)
    eq = abs(phi)**2
    assert np.max(abs(eq-abs(state)**2))<1e-10
    write(folder/'trace.json',dict(rows=rows,rotations=rotations,final_seed=str(rs),state_check=float(np.max(abs(phi-state)))))
    return counts, dict(pilot_shots=pilot,final_shots=BUDGET-pilot,depth=len(rotations),stop=stop)

def run_raacs(m,h,g,H,rid,folder):
    dest = folder/'construction'
    j = Journal(m,dest,rid,BUDGET,ledger_path=dest/'ledger.sqlite')
    try:
        engine = Engine(m,h,g,j,dest,BUDGET,300,K=1,candidate_cap=64,criterion='full',scope='full')
        result = engine.run()
        member, = result.pop('final_members')
        counts = {int(x):int(v) for x,v in member['member']['observed'].items()}
        write(folder/'trace.json',dict(output=result,final_actions=member['member']['actions'],costs=j.cost()))
    finally:
        j.close()
    num=0
    with sqlite3.connect(f'file:{dest}/draws.sqlite?mode=ro',uri=True) as db:
        for request,raw in db.execute('select request,counts from draws order by rowid'):
            q=json.loads(request)
            state={m['hf_id']:1.+0j}
            for act in q['actions']:
                state=evolve(state,act,m['n_qubits'])
            keys=sorted(state)
            values=np.array([abs(state[k])**2 for k in keys])
            draw=np.random.default_rng(int(q['seed'])).multinomial(q['shots'],values/values.sum())
            with np.load(BytesIO(raw)) as data:
                hist=dict(zip(map(int,data['ids']),map(int,data['counts'])))
            assert hist=={x:int(k) for x,k in zip(keys,draw) if k}
            if q['role'][0]=='independent-final':
                assert hist==counts
            num+=q['shots']
    assert num==BUDGET and result['pilot_model_shots']<=4128
    return counts,dict(pilot_shots=result['pilot_model_shots'],final_shots=member['shots'],depth=len(member['member']['actions']),stop=result['construction_stop_reason'])

def run(case,seed,method):
    folder=BASE/'runs'/case/str(seed)/method
    if (folder/'result.json').exists():
        return
    m,h,g,H=load(case)
    rid=digest(['paper-inputs-head-to-head-v1',case,seed,method,m['problem_id']])
    tick=time.process_time()
    hist,info=(run_adapt if method=='ADAPT' else run_raacs)(m,h,g,H,rid,folder)
    assert sum(hist.values())==info['final_shots'] and sum((info['final_shots'],info['pilot_shots']))==BUDGET
    cache=Cache(m,h,g)
    sol,_=cache.evaluate(hist,128)
    ids=sol['ids']
    spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
    sub=spin[ids][:,ids].toarray().real
    w,v=eigh(sub)
    U=v[:,abs(w)<1e-8]
    assert len(ids)<=128 and U.shape[1]==sol['singlet_dimension']
    ref=eigh(U.T@H[ids][:,ids].toarray().real@U,subset_by_index=(0,0),eigvals_only=True)[0]
    assert abs(ref-sol['energy_Ha'])<1e-8 and sol['full_S2_vector_norm']<1e-8
    write(folder/'result.json',dict(case=case,method=method,seed=seed,run_id=rid,problem_id=m['problem_id'],
          counts=hist,energy_Ha=ref,ids=ids,singlet_dimension=U.shape[1],crosscheck_Ha=float(ref-sol['energy_Ha']),
          actual_QPU_shots=0,cpu_including_validation=time.process_time()-tick,**info))

def main():
    protocol=dict(cases=CASES,methods=METHODS,seeds=list(SEEDS),total_shots=BUDGET,depth_cap=8,CI_cap=128,
             input='Unchanged, independently qualified ADAPT-QSCI benchmark molecular fixtures. Same Hamiltonian, HF initial state, HF-first spin-complete D128 selection and singlet energy for both methods. No oracle R.',
             RAACS='One circuit, up to 8 local QE updates, 2 candidates x 4 angles per step x 64 shots, 32 HF shots; up to 4128 construction shots.',
             ADAPT='Paper global Pauli pool, full CI commutator and analytic angle, 516 shots per update, max 8 updates and 4128 construction shots. Energy-change termination kept. Singlet selection and budgets explicitly differ from original paper.',
             shared='All remaining attempts go to independent final sampling. CPU and CNOT count not matched. H6 1.0A and N2 CAS(6,6) 1.7A chosen to include an equilibrium hydrogen chain and a stretched bond from the paper; both previously examined for ADAPT.',
             analyses='RAACS minus ADAPT final singlet energy, independent constructions within each arm; two Holm-adjusted Welch-studentized permutation tests and per-comparison 95% bootstrap intervals. Output all trials and realized resources.',
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (BASE/'protocol.json').exists():
        assert json.loads((BASE/'protocol.json').read_text())==json.loads(json.dumps(protocol))
    else:
        write(BASE/'protocol.json',protocol)
    for seed in SEEDS:
        for case in CASES:
            for method in METHODS:
                run(case,seed,method)
    groups=[]
    rng=np.random.default_rng(122220)
    for case in CASES:
        reference=json.loads((INPUTS/case/'qualification.json').read_text())['reference_energy_Ha']
        rows={method:[json.loads((BASE/'runs'/case/str(seed)/method/'result.json').read_text()) for seed in SEEDS] for method in METHODS}
        ys={method:np.array([1000*(d['energy_Ha']-reference) for d in arm]) for method,arm in rows.items()}
        groups.append(dict(case=case,mean_errors_mHa={key:val.mean() for key,val in ys.items()},
            mean_retained_depth={k:np.mean([r['depth'] for r in t]) for k,t in rows.items()},
            mean_pilot_shots={k:np.mean([r['pilot_shots'] for r in t]) for k,t in rows.items()},
            **contrast(ys['RAACS'],ys['ADAPT'],rng)))
    prev=0
    for idx,row in enumerate(sorted(groups,key=lambda g:g['permutation_p'])):
        prev=max(prev,min(1,(2-idx)*row['permutation_p']))
        row['Holm_p']=prev
    write(BASE/'analysis.json',dict(comparisons=groups,independent_constructions=40,actual_QPU_shots=0))

if __name__=='__main__':
    main()
