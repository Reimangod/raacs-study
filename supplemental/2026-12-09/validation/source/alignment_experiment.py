"""Stage-specific alignment of RAACS scores with a declared final CI space.

Native stages use common spin-string product spaces (R=16/64). An aligned
stage uses the declared final product space or HF-first observed determinants
with exact S=0, without adding spin-completion determinants. Proposal fitting,
the bounded operator pool, angles, and spin-string novelty tie rule stay fixed.
This is a modified RAACS control, not a reproduction of a new published method.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, json, math, time
from collections import Counter
import numpy as np
import run_experiment as base
from qualification import OUTPUT, physical, write, digest
from classical_controls import Solver, populations, strip
from frontierloop.spin_beam import SpinBeamEngine
from raacsnext.sampler import balanced_counts
from raacsnext.policy import action_key
from readout_crosscheck import counts_from_journal


def select_raw(meta, weights, d, exact=False):
    valid={int(x):v for x,v in weights.items() if v>(1e-24 if exact else 0)
           and tuple(z.bit_count() for z in populations(x,meta['norb']))
           ==(meta['nalpha'],meta['nbeta'])}
    rank=sorted((x for x in valid if x!=meta['hf_id']),
                key=lambda x:(-round(valid[x],14) if exact else -valid[x],x))
    return sorted([meta['hf_id'],*rank[:d-1]])


class AlignmentEngine(SpinBeamEngine):
    def __init__(self,*args,space,d,align_screen,align_joint,
                 screen_r=16,joint_r=64,bank_size=4,**kwargs):
        if bank_size!=4:raise ValueError('This frozen experiment requires K=4')
        self.target_space=space;self.target_d=d
        self.align_screen=align_screen;self.align_joint=align_joint
        super().__init__(*args,**kwargs)
        self.raw_solver=Solver(self.meta,self.h1,self.eri)
        # Charge raw selected-matrix entries to the same work cap as proposals.
        self.raw_solver.backend=self.backend
        self.raw_scores={};self.raw_hits=0;self.score_routes=Counter()

    def energy(self,bank,r=8):
        if r not in (16,64):raise ValueError('Unexpected scoring stage')
        stage='screen' if r==16 else 'joint'
        aligned=self.align_screen if r==16 else self.align_joint
        space=self.target_space if aligned else 'product'
        limit=self.target_d if aligned else r*r
        self.score_routes[(stage,space,limit)]+=1
        if space=='product':
            return super().energy(bank,math.isqrt(limit))
        self.boundary()
        order=sorted(bank,key=action_key)
        counts,_=balanced_counts([x['observed'] for x in order],int(digest(
            ['balanced-pilot',self.journal.run_id,
             [(m['id'],sorted(m['observed'].items())) for m in order]])[:16],16))
        key=tuple(select_raw(self.meta,counts,self.target_d))
        if key in self.raw_scores:
            self.raw_hits+=1;self.ci_cache_hits+=1
        else:
            self.raw_scores[key]=strip(self.raw_solver.solve(key));self.ci_calls+=1
        return self.raw_scores[key]['energy_Ha']

    def run(self):
        out=super().run()
        out.update(alignment_space=self.target_space,alignment_D=self.target_d,
            align_screen=self.align_screen,align_joint=self.align_joint,
            raw_score_solves=len(self.raw_scores),raw_score_cache_hits=self.raw_hits,
            raw_score_max_dimension=max((len(x) for x in self.raw_scores),default=0),
            raw_score_min_singlet_dimension=min((x['singlet_dimension'] for x in self.raw_scores.values()),default=0),
            raw_score_max_spin_residual=max((x['full_S2_vector_norm'] for x in self.raw_scores.values()),default=0.),
            score_routes=[dict(stage=k[0],space=k[1],D_cap=k[2],calls=v)
                          for k,v in sorted(self.score_routes.items())],
            unchanged_proposal_fit='paid observed archive, raw CI cap64; not replaced by final-space Ritz vector',
            unchanged_tie_rule='additional spin strings, then resources, then circuit identity',
            raw_CI_solver='dense selected-space exact singlet solve; no matvec counter',
            raw_score_basis_keys=[list(k) for k in sorted(self.raw_scores)])
        return out


def run(case,seed,space,d,stage,namespace='phase3'):
    if d not in (16,64) or space not in ('product','raw') or stage not in ('native','screen','joint','both'):
        raise ValueError('Unregistered factorial condition')
    align_screen=stage in ('screen','both');align_joint=stage in ('joint','both')
    variant=f'{namespace}-{space}-D{d}-{stage}'
    directory=OUTPUT/'runs'/variant/case/str(seed)
    config=dict(case=case,seed=seed,space=space,D=d,stage=stage,namespace=namespace)
    if (directory/'evaluation.json').exists():
        previous=json.loads((directory/'evaluation.json').read_text())
        if previous['alignment_config']!=config:raise RuntimeError('Evaluation configuration drift')
        return previous
    base.ControlledEngine=lambda *a,**kw:AlignmentEngine(*a,space=space,d=d,
        align_screen=align_screen,align_joint=align_joint,**kw)
    result=base.run(case,seed,variant,math.isqrt(d) if align_screen else 16,
                    math.isqrt(d) if align_joint else 64,4,[4,8])
    m,h,g=physical(case);solver=Solver(m,h,g)
    counts=counts_from_journal(directory)
    if sum(counts.values())+result['pilot_model_shots']!=100000:
        raise RuntimeError('Final independent draw accounting mismatch')
    probabilities={}
    for row in result['members']:
        for x,p in zip(row['probability_ids'],row['probability_values']):
            probabilities[int(x)]=probabilities.get(int(x),0.)+p/len(result['members'])
    readouts=[]
    for cap in (16,64):
        for exact,weights in ((False,counts),(True,probabilities)):
            sol=strip(solver.solve(select_raw(m,weights,cap,exact)))
            readouts.append(dict(space='raw',D_cap=cap,exact_probability=exact,**sol))
            collection=result['exact_probability_readouts'] if exact else result['readouts']
            value=next(x for x in collection if x['R']==math.isqrt(cap))
            readouts.append(dict(space='product',D_cap=cap,exact_probability=exact,
                energy_Ha=value['energy_Ha'],actual_d=value['actual_d'],
                singlet_dimension=value['spin_basis']['singlet_dimension'],
                selected_spin_strings=value['selected_spin_strings']))
    out=dict(status='COMPLETED',alignment_config=config,readouts=readouts,
        primary=next(x for x in readouts if x['space']==space and x['D_cap']==d and not x['exact_probability']),
        source_result_sha256=digest(result),postprocessing_CI_solves=solver.solves,
        final_counts=sum(counts.values()),HF_in_final_counts=m['hf_id'] in counts,
        raw_policy='HF plus most frequent valid observed determinants; exact S=0; no added spin completion',
        exact_policy='equal circuit mixture; support floor1e-24, probability ties rounded14; diagnostic only',
        FCI_used_for_selection=False,actual_QPU_shots=0)
    write(directory/'evaluation.json',out)
    print(json.dumps(dict(config=config,primary=out['primary'])),flush=True)
    return out


def qualify():
    from itertools import combinations
    from classical_controls import product_ids
    from types import SimpleNamespace
    from openfermion import get_sparse_operator,s_squared_operator
    from scipy.linalg import eigh
    import scipy.sparse as sp
    from qualification import REFERENCES
    rows=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        m,h,g=physical(case)
        folder=OUTPUT/'runs/phase2-aligned-R4'/case/'120200'
        # Exercise genuinely different D16/D64 supports, including incomplete
        # spin multiplets. These synthetic histograms are qualification only.
        strings=[sum(1<<q for q in c) for c in combinations(range(m['norb']),m['nalpha'])]
        sector=product_ids(strings,m['norb']);rng=np.random.default_rng(20261201)
        counts={x:int(w) for x,w in zip(sector,rng.permutation(np.arange(1,len(sector)+1)))}
        member=dict(id='qualification',observed=counts)
        fullh=sp.load_npz(REFERENCES/case/'hamiltonian.npz')
        fulls=get_sparse_operator(s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
        for d in (16,64):
            ids=select_raw(m,counts,d);s2=fulls[ids][:,ids].toarray()
            w,v=eigh(s2);Q=v[:,abs(w)<1e-10]
            expected=float(eigh(Q.conj().T@fullh[ids][:,ids].toarray()@Q,eigvals_only=True)[0])
            ref=Solver(m,h,g).solve(ids)
            if abs(expected-ref['energy_Ha'])>1e-9:raise RuntimeError('Independent raw S0 energy mismatch')
            for space in ('product','raw'):
                for stage in ('native','screen','joint','both'):
                    engine=AlignmentEngine(m,h,g,SimpleNamespace(run_id='qualification'),folder,100000,60,
                        space=space,d=d,align_screen=stage in ('screen','both'),align_joint=stage in ('joint','both'))
                    native=SpinBeamEngine(m,h,g,SimpleNamespace(run_id='qualification'),folder,100000,60)
                    for r,which in ((16,'screen'),(64,'joint')):
                        value=engine.energy([member],r)
                        aligned=stage in (which,'both')
                        comparison=expected if aligned and space=='raw' else native.energy([member],math.isqrt(d) if aligned else r)
                        if abs(value-comparison)>1e-9:raise RuntimeError('Stage routing mismatch')
            rows.append(dict(case=case,D=d,actual_d=len(ids),singlet_dimension=Q.shape[1],
                independent_energy_difference_Ha=abs(expected-ref['energy_Ha']),
                full_spin_residual=ref['full_S2_vector_norm'],all_stage_routes_passed=True))
    out=dict(status='PASSED',rows=rows,scope='independent archived H/OpenFermion S2 and every stage routing; no FCI-guided selection')
    write(OUTPUT/'phase3-qualification.json',out)
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qualify',action='store_true')
    p.add_argument('--case');p.add_argument('--seed',type=int);p.add_argument('--space',choices=['product','raw'])
    p.add_argument('--d',type=int);p.add_argument('--stage',choices=['native','screen','joint','both'])
    p.add_argument('--namespace',default='phase3')
    a=p.parse_args()
    if a.qualify:qualify()
    else:run(a.case,a.seed,a.space,a.d,a.stage,a.namespace)
