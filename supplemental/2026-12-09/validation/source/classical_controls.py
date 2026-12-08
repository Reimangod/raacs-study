"""Integral-driven classical controls; exact small-system spin projection.

The product-space greedy controls are deliberately NOT called original HCI.
Threshold HCI admits every threshold-qualified determinant plus spin completion.
No FCI energy, coefficients, or optimized determinants guide any selection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from collections import defaultdict
from itertools import combinations
from dataclasses import asdict
from pathlib import Path
import sys, time, json, hashlib
import numpy as np
from scipy.linalg import eigh
import scipy.sparse as sp
from qualification import ROOT, OUTPUT, CASES, physical, write
sys.path.insert(0,str(ROOT/'native'))
from benchmark.integral_hamiltonian import IntegralHamiltonian
from benchmark.integral_connections import IntegralConnections
from paperstudy.ci import blocked_to_interleaved, interleaved_to_blocked


def populations(x,n):
    y=interleaved_to_blocked(int(x),n);mask=(1<<n)-1
    return y&mask,y>>n


def fermion_act(x,q,n,create):
    mask=1<<(2*n-1-q)
    if bool(x&mask)==create:return None
    sign=-1 if (x>>(2*n-q)).bit_count()%2 else 1
    return x^mask,sign


def spin_squared_action(x,n):
    # S+ S- on the M_S=0 sector, with interleaved fermionic ordering.
    out=defaultdict(float)
    for q in range(n):
        a=fermion_act(x,2*q,n,False)
        if a is None:continue
        b=fermion_act(a[0],2*q+1,n,True)
        if b is None:continue
        for p in range(n):
            c=fermion_act(b[0],2*p+1,n,False)
            if c is None:continue
            d=fermion_act(c[0],2*p,n,True)
            if d is not None:out[d[0]]+=a[1]*b[1]*c[1]*d[1]
    return dict(out)


def projector(ids,n):
    groups=defaultdict(list)
    for i,x in enumerate(ids):
        a,b=populations(x,n);groups[(a|b,a&b)].append(i)
    Q=[]
    for indices in groups.values():
        lookup={ids[i]:j for j,i in enumerate(indices)}
        s=np.zeros((len(indices),len(indices)))
        for j,i in enumerate(indices):
            for y,v in spin_squared_action(ids[i],n).items():
                if y in lookup:s[lookup[y],j]+=v
        if np.max(abs(s-s.T))>1e-12:raise RuntimeError('Nonhermitian spin operator')
        w,v=eigh(s)
        if w[0]<-1e-10:raise RuntimeError('S2 is not positive semidefinite')
        for col in np.flatnonzero(abs(w)<1e-10):
            q=np.zeros(len(ids));q[indices]=v[:,col];Q.append(q)
    if not Q:raise RuntimeError('No singlet in selected support')
    return np.column_stack(Q)


class Solver:
    def __init__(self,meta,h,g):
        self.meta=meta;self.backend=IntegralHamiltonian(h,g,meta['core_energy'])
        self.connections=IntegralConnections(self.backend,coupling_floor=1e-12,parent_cap=None)
        self.solves=0

    def solve(self,ids):
        ids=sorted(set(map(int,ids)));Q=projector(ids,self.meta['norb'])
        H=self.backend.matrix(ids,ids);reduced=Q.T@H@Q
        w,v=eigh(reduced,subset_by_index=(0,0));energy=float(w[0]);c=Q@v[:,0]
        residual=float(np.linalg.norm(reduced@v[:,0]-energy*v[:,0]))
        fullspin=defaultdict(complex)
        for x,coef in zip(ids,c):
            for y,s in spin_squared_action(x,self.meta['norb']).items():fullspin[y]+=s*coef
        spin_norm=float(np.linalg.norm(list(fullspin.values())))
        if residual>1e-8 or spin_norm>1e-8:raise RuntimeError('CI/spin verification failed')
        self.solves+=1
        return dict(ids=ids,coefficients=c,energy_Ha=energy,actual_d=len(ids),singlet_dimension=Q.shape[1],
                    reduced_residual_norm=residual,full_S2_vector_norm=spin_norm)

    def diagnostics(self,solution):
        return self.connections.external(solution['ids'],solution['coefficients'],solution['energy_Ha'],denominator_floor=1e-4)


def product_ids(strings,n):
    return sorted(blocked_to_interleaved(a|(b<<n),n) for a in strings for b in strings)


def spin_complete(ids,n):
    output=set()
    for x in ids:
        a,b=populations(x,n);double=a&b;singles=a^b
        orbitals=[q for q in range(n) if singles>>q&1]
        na=a.bit_count()-double.bit_count()
        for alpha in combinations(orbitals,na):
            aa=double|sum(1<<q for q in alpha);bb=double|(singles^(aa^double))
            output.add(blocked_to_interleaved(aa|(bb<<n),n))
    return sorted(output)


def strip(solution):
    return {k:v for k,v in solution.items() if k!='coefficients'}


def product_grow(meta,h,g,R,criterion,parent_cap):
    started=time.perf_counter();cpu=time.process_time();s=Solver(meta,h,g)
    s.connections.parent_cap=parent_cap
    strings={(1<<meta['nalpha'])-1};history=[];stop='SPIN_STRING_CAP'
    for iteration in range(R):
        sol=s.solve(product_ids(strings,meta['norb']))
        row=dict(iteration=iteration,spin_strings=sorted(strings),**strip(sol));history.append(row)
        if len(strings)>=R:break
        ext=s.diagnostics(sol);scores=defaultdict(float)
        for x,value in zip(ext['ids'],ext[criterion]):
            # A determinant contributes once to each distinct missing spin string.
            for z in set(populations(x,meta['norb']))-strings:scores[z]+=float(value)
        candidates=[(z,w) for z,w in scores.items() if w>1e-16]
        if not candidates:stop='NO_POSITIVE_EXTERNAL_SCORE';break
        z,w=min(candidates,key=lambda z:(-z[1],z[0]));strings.add(z)
        row.update(chosen_spin_string=z,chosen_score=w,external_count=len(ext['ids']),
                   residual_scope=ext['residual_scope'],near_zero_denominators=ext['near_zero_denominators'])
    return dict(method='classical_product_greedy',criterion=criterion,parent_cap=parent_cap,R=R,
        history=history,final=strip(sol),stop=stop,wall_seconds=time.perf_counter()-started,
        CPU_seconds=time.process_time()-cpu,named_H_requests=s.backend.matrix_entry_requests,
        connection_statistics=asdict(s.connections.statistics),CI_solves=s.solves,
        quantum_shots=0,FCI_used_for_selection=False,original_HCI_algorithm=False,
        qualification_scope='small-system unoptimized dense selected-space solves; no fastest-classical-runtime claim')


def threshold_hci(meta,h,g,epsilon):
    started=time.perf_counter();cpu=time.process_time();s=Solver(meta,h,g)
    ids=[meta['hf_id']];history=[];stop='ITERATION_CAP'
    for iteration in range(64):
        sol=s.solve(ids);row=dict(iteration=iteration,**strip(sol));history.append(row)
        ext=s.diagnostics(sol)
        additions=[int(x) for x,w in zip(ext['ids'],ext['hci_importance']) if w>epsilon]
        row.update(threshold_qualified_external_count=len(additions))
        if not additions:stop='NO_NEW_THRESHOLD_QUALIFIED_CONFIGURATIONS';break
        ids=spin_complete(ids+additions,meta['norb'])
        if len(ids)>512:raise RuntimeError('Small-system bound exceeded')
    return dict(method='threshold_HCI_spin_complete',epsilon_Ha=epsilon,history=history,
        final=strip(sol),stop=stop,wall_seconds=time.perf_counter()-started,
        CPU_seconds=time.process_time()-cpu,named_H_requests=s.backend.matrix_entry_requests,
        connection_statistics=asdict(s.connections.statistics),CI_solves=s.solves,
        quantum_shots=0,FCI_used_for_selection=False,PT2_correction_used=False,
        qualification_scope='published threshold selection with exact singlet spin completion; exhaustive integral connection enumeration, not optimized heat-bath search')


def qualify():
    from openfermion import s_squared_operator, get_sparse_operator
    from frontierloop.singlet import basis,diagonalize
    import ffsim
    rows=[]
    for case in CASES:
        m,h,g=physical(case);n=m['norb'];strings=[sum(1<<i for i in c) for c in combinations(range(n),m['nalpha'])]
        ids=product_ids(strings,n);s2=get_sparse_operator(s_squared_operator(n),n_qubits=2*n).tocsr()
        maxerror=0.
        for x in ids:
            ours=spin_squared_action(x,n);column=s2[:,x].tocoo();reference=dict(zip(map(int,column.row),column.data))
            maxerror=max(maxerror,max((abs(ours.get(y,0)-reference.get(y,0)) for y in set(ours)|set(reference)),default=0.))
        energies=[]
        for r in sorted(set([1,min(4,len(strings)),len(strings)])):
            chosen=np.array(sorted(strings)[:r],np.int64);s=Solver(m,h,g);sol=s.solve(product_ids(chosen,n))
            Q,_=basis(chosen,n,(m['nalpha'],m['nbeta']))
            other,_=diagonalize(ffsim.MolecularHamiltonian(h,g,constant=m['core_energy']),
                (m['nalpha'],m['nbeta']),chosen,Q,{'per_CI_wall_cap_seconds':30,'eigenvector_residual_tolerance':1e-8})
            energies.append(abs(sol['energy_Ha']-other['energy_Ha']))
            ext=s.diagnostics(sol);outside=sorted(set(ids)-set(sol['ids']))
            block=s.backend.matrix(outside,sol['ids']);rvec=block@sol['coefficients']
            scores=np.max(abs(block*sol['coefficients']),axis=1)
            found={int(x):j for j,x in enumerate(ext['ids'])}
            for j,x in enumerate(outside):
                k=found.get(x)
                if abs(rvec[j]-(ext['partial_residual'][k] if k is not None else 0))>1e-10:raise RuntimeError('External residual mismatch')
                if abs(scores[j]-(ext['hci_importance'][k] if k is not None else 0))>1e-10:raise RuntimeError('HCI score mismatch')
        if maxerror>1e-10 or max(energies)>1e-8:raise RuntimeError('Independent qualification failed')
        rows.append(dict(case=case,spin_operator_max_error=float(maxerror),independent_energy_max_difference_Ha=max(energies),passed=True))
    result=dict(all_passed=True,tests=rows,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(OUTPUT/'classical-controls/qualification.json',result);return result


def main():
    from pyscf import lib
    lib.num_threads(1)
    if '--qualify' in sys.argv:
        print(json.dumps(qualify()),flush=True);return
    q=json.loads((OUTPUT/'classical-controls/qualification.json').read_text())
    if not q['all_passed'] or q['source_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError('Missing current-source qualification')
    protocol=dict(exploratory=True,cases=CASES,product_R=[3,4,5,8,12,16],
        product_criteria=['hci_importance','en_energy_importance'],parent_caps=[128,None],
        threshold_epsilon_Ha=[float(10**(-k/2)) for k in range(2,13)],
        FCI_used_for_selection=False,software_sha256=q['source_sha256'])
    write(OUTPUT/'classical-controls/protocol.json',protocol)
    results=[]
    for case in CASES:
        m,h,g=physical(case)
        from math import comb
        for R in protocol['product_R']:
            if R>comb(m['norb'],m['nalpha']):continue
            for criterion in protocol['product_criteria']:
                for cap in protocol['parent_caps']:
                    row=dict(case=case,**product_grow(m,h,g,R,criterion,cap));results.append(row)
                    write(OUTPUT/'classical-controls/runs'/case/f'product-R{R}-{criterion}-cap{cap}.json',row)
        for eps in protocol['threshold_epsilon_Ha']:
            row=dict(case=case,**threshold_hci(m,h,g,eps));results.append(row)
            write(OUTPUT/'classical-controls/runs'/case/f'threshold-{eps:.8g}.json',row)
        write(OUTPUT/'classical-controls/status.json',dict(completed_cases=sorted(set(r['case'] for r in results)),runs=len(results)))
        print(json.dumps(dict(case=case,completed_runs=len(results))),flush=True)
    write(OUTPUT/'classical-controls/results.json',dict(status='COMPLETED',results=results))


if __name__=='__main__':main()
