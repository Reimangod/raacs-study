"""Independent full-sector matrices and actual gate finite differences.

Full-sector information is confined to this qualification, never construction.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from openfermion import get_sparse_operator,s_squared_operator
from qiskit.quantum_info import Statevector
from qualification import REFERENCES,physical,write
from score_search_v2 import BASE,CASES,operator_pool,build_proposals
from benchmark.integral_connections import IntegralConnections
from spin_budget import Cache

def key_between(y,x,n):
    removed=tuple(q for q in range(n) if (y>>(n-1-q))&1 and not (x>>(n-1-q))&1)
    added=tuple(q for q in range(n) if (x>>(n-1-q))&1 and not (y>>(n-1-q))&1)
    return min((removed,added),(added,removed))

def sector_ids(m):
    n=m['n_qubits']
    return sorted(sum(1<<(n-1-2*q) for q in a)+sum(1<<(n-2-2*q) for q in b)
                  for a in combinations(range(m['norb']),m['nalpha'])
                  for b in combinations(range(m['norb']),m['nbeta']))

def main():
    rng=np.random.default_rng(202612021);rows=[]
    for case in CASES:
        m,h,g=physical(case);sector=sector_ids(m);n=m['n_qubits'];pool=operator_pool(n)
        expected=set()
        for j,y in enumerate(sector):
            for x in sector[j+1:]:
                if (x^y).bit_count() in (2,4):expected.add(key_between(y,x,n))
        assert expected=={(op.source,op.target) for op in pool}
        norb=m['norb'];formula=2*math.comb(norb,2)+6*math.comb(norb,4)+2*math.comb(norb,2)**2
        assert len(pool)==formula
        counts=dict(zip(sector,map(int,rng.integers(1,1000,len(sector)))))
        cache=Cache(m,h,g);sol,info=cache.evaluate(counts,128)
        ids=sol['ids'];c=sol['coefficients'];E=sol['energy_Ha'];outside=sorted(set(sector)-set(ids))
        H=sparse.load_npz(REFERENCES/case/'hamiltonian.npz')
        S=get_sparse_operator(s_squared_operator(norb),n_qubits=n).tocsr()
        v=np.zeros(H.shape[0],complex);v[ids]=c;hv=H@v
        assert np.linalg.norm(S@v)<1e-9 and np.linalg.norm(hv[ids]-E*c)<1e-9
        sw,sv=eigh(S[ids][:,ids].toarray());Q=sv[:,abs(sw)<1e-10]
        independentE=float(eigh(Q.T@H[ids][:,ids].toarray()@Q,eigvals_only=True)[0]);assert abs(independentE-E)<1e-9
        ci=dict(selected_ids=ids,coefficients=c,energy_Ha=E)
        matrix=H[outside][:,ids].toarray();diag=H.diagonal();scope_rows=[]
        for scope in ('bounded','full'):
            connections=IntegralConnections(cache.solver.backend,coupling_floor=1e-12,parent_cap=128 if scope=='bounded' else None)
            props,details,ext=build_proposals(cache.solver.backend,connections,ci,scope,True)
            residual={};hci={}
            # Independent screening includes internal neighbors before the cap,
            # exactly as the declared parent cap requires.
            for j,y in enumerate(ids):
                col=H[sector,y].toarray().ravel()
                neighbors=[(x,value) for x,value in zip(sector,col) if x!=y and abs(value)>1e-12]
                neighbors.sort(key=lambda z:(-abs(z[1]),z[0]))
                if scope=='bounded':neighbors=neighbors[:128]
                for x,value in neighbors:
                    if x in ids:continue
                    residual[x]=residual.get(x,0)+value*c[j]
                    hci[x]=max(hci.get(x,0),abs(value*c[j]))
            en={x:abs(r)**2/max(abs(E-diag[x]),1e-4) for x,r in residual.items()}
            assert sorted(residual)==list(ext['ids'])
            assert max(abs(residual[int(x)]-r) for x,r in zip(ext['ids'],ext['partial_residual']))<1e-9
            targets=sorted(residual,key=lambda x:(-hci[x],x))
            if scope=='bounded':targets=targets[:128]
            # Independent integral implementations can order degenerate HCI
            # values differently at roundoff. Verify the cut, retain the actual
            # recorded tie choice for the independent score reconstruction.
            actual_targets=details['target_ids'];target_order_equal=targets==actual_targets
            assert len(actual_targets)==len(targets) and len(set(actual_targets))==len(actual_targets)
            assert set(actual_targets)<=set(residual)
            omitted=set(residual)-set(actual_targets)
            cut_inversion=max((hci[x] for x in omitted),default=0)-min((hci[x] for x in actual_targets),default=0)
            assert cut_inversion<1e-10
            if scope=='full':assert set(actual_targets)==set(targets)
            targets=actual_targets
            expectedW={};expectedHCI={}
            for x in targets:
                terms=abs(H[x,ids].toarray().ravel()*c);total=sum(terms)
                if total<=1e-14:continue
                for y,term in zip(ids,terms):
                    if term<=1e-14:continue
                    key=key_between(y,x,n)
                    expectedW[key]=expectedW.get(key,0)+en[x]*term/total
                    expectedHCI[key]=max(expectedHCI.get(key,0),term)
            wanted=sorted(expectedW,key=lambda key:(-expectedHCI[key],key))[:32] if scope=='bounded' else sorted(expected)
            actual_keys=[(p['operator'].source,p['operator'].target) for p in props]
            assert len(actual_keys)==len(wanted) and len(set(actual_keys))==len(actual_keys)
            if scope=='full':assert actual_keys==wanted
            else:
                assert set(actual_keys)<=set(expectedW)
                remaining=set(expectedW)-set(actual_keys)
                assert max((expectedHCI[k] for k in remaining),default=0)-min(expectedHCI[k] for k in actual_keys)<1e-10
            maxW=maxG=0.;finite=[]
            for p in props:
                op=p['operator'];key=(op.source,op.target)
                maxW=max(maxW,abs(p['residual_priority']-expectedW.get(key,0)))
                action=op.action(dict(zip(ids,c)))
                grad=float(2*sum(np.conj(hv[x])*a for x,a in action.items()).real)
                maxG=max(maxG,abs(grad-p['ci_gradient_proxy']))
                if scope=='full' and len(finite)<6 and abs(grad)>1e-5:
                    eps=1e-5
                    plus=Statevector(v).evolve(op.circuit(eps)).data;minus=Statevector(v).evolve(op.circuit(-eps)).data
                    numeric=float(((np.vdot(plus,H@plus)-np.vdot(minus,H@minus))/(2*eps)).real)
                    finite.append(abs(numeric-grad))
            assert maxW<1e-9 and maxG<1e-9 and (not finite or max(finite)<1e-7)
            scope_rows.append(dict(scope=scope,operators=len(props),external_targets=len(targets),max_W_error=maxW,
                 max_gradient_error=maxG,finite_difference_checks=len(finite),max_finite_difference_error=max(finite,default=0),
                 parent_truncated=ext['parent_truncated'],independent_target_order_exact=target_order_equal,
                 target_cut_max_inversion_Ha=max(0,float(cut_inversion))))
        rows.append(dict(case=case,sector_dimension=len(sector),complete_pool=len(pool),combinatorial_pool_count=formula,
                         D128_actual_dimension=len(ids),independent_energy_error=abs(E-independentE),checks=scope_rows))
    result=dict(status='PASSED',rows=rows,FCI_information_used_in_construction=False,
                scope='Generator completeness, untruncated and capped residuals, W, actual-gate derivatives, singlet D128')
    write(BASE/'qualification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
