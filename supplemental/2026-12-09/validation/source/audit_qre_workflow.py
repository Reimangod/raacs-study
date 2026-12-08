"""Independent PySCF matrix-free audit of the H12 QRE workflow.

This changes Hamiltonian representation and contracts in the entire fixed-spin
sector, rather than reusing the selected-space Slater-Condon matrix routines.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib,time
import numpy as np
from pyscf import fci,lib
from qualification import write
from qre_inputs import BASE,load
from qre_sparse_ci import occupation_groups
from classical_controls import spin_complete

class FullSectorAction:
    def __init__(self,m,h,g):
        self.m=m;self.n=m['norb'];self.ne=(m['nalpha'],m['nbeta']);self.solver=fci.direct_spin1.FCI()
        self.h2=self.solver.absorb_h1e(h,g,self.n,self.ne,.5)
        strings=fci.cistring.make_strings(range(self.n),m['nalpha']);self.size=len(strings);self.lookup=np.full(1<<self.n,-1,int);self.lookup[strings]=np.arange(self.size)
        self.hdiag=self.solver.make_hdiag(h,g,self.n,self.ne).reshape(self.size,self.size)+m['core_energy']

    def indices(self,ids):
        ids=np.asarray(ids);a=np.zeros(len(ids),np.int64);b=a.copy();inv=a.copy()
        for p in range(self.n):a|=((ids>>(2*self.n-1-2*p))&1)<<p;b|=((ids>>(2*self.n-2-2*p))&1)<<p
        for p in range(self.n):inv+=np.bitwise_count(a>>(p+1))*((b>>p)&1)
        return self.lookup[a],self.lookup[b],np.where(inv%2==0,1.,-1.)

    def vector(self,ids,c):
        ia,ib,sign=self.indices(ids);v=np.zeros((self.size,self.size));v[ia,ib]=sign*c;return v

    def action(self,ids,c,targets):
        v=self.vector(ids,c);w=self.solver.contract_2e(self.h2,v,self.n,self.ne)+self.m['core_energy']*v
        a,b,sign=self.indices(targets);return sign*w[a,b]

    def diagonal(self,ids):
        a,b,_=self.indices(ids);return self.hdiag[a,b]

def main(case):
    lib.num_threads(1);start=time.perf_counter();m,h,g,refids,refc=load(case);engine=FullSectorAction(m,h,g)
    out=BASE/'selection-v2'/case;result=json.loads((out/'result.json').read_text());protocol=result['protocol']
    bdir=BASE/'baseline'/case;bmeta=json.loads((bdir/'result.json').read_text())
    with np.load(bdir/'baseline.npz') as z:B=z['ids'];c0=z['coefficients'];sector=z['sector_ids'];r0=z['residual'];hci=z['hci']
    reference=json.loads((BASE/'audit-only-FCI'/case/'result.json').read_text());Eref=reference['energy_Ha'];errors={}
    fullaction=engine.action(B,c0,sector);outside=np.ones(len(sector),bool);outside[np.searchsorted(sector,B)]=False
    errors['baseline_external_residual_Ha']=float(np.max(abs(fullaction[outside]-r0[outside])))
    errors['baseline_projected_residual_Ha']=float(np.linalg.norm(fullaction[~outside]-bmeta['energy_Ha']*c0))
    errors['baseline_energy_Ha']=abs(float(np.dot(c0,fullaction[~outside]))-bmeta['energy_Ha'])
    assert np.max(hci)<.0023 and len(B)==14463
    selected_rows=[]
    for row in result['results']:
        name=f"{row['branch']}-{row['rule']}"
        with np.load(out/f'{name}.npz') as z:ids=z['ids'];c=z['coefficients']
        action=engine.action(ids,c,ids);E=float(np.dot(c,action));res=float(np.linalg.norm(action-E*c));v=engine.vector(ids,c)
        s2=float(fci.spin_op.spin_square(v,m['norb'],(m['nalpha'],m['nbeta']))[0])
        errors[name+'_energy_Ha']=abs(E-row['energy_Ha']);errors[name+'_projected_residual_Ha']=res;errors[name+'_spin_square']=abs(s2)
        assert len(ids)==20000 and np.all(np.isin(B,ids)) and spin_complete(ids,m['norb'])==list(ids)
        assert abs(np.linalg.norm(c)-1)<1e-10 and E>=Eref-1e-8
        selected_rows.append(dict(**row,error_mHa=1000*(E-Eref),independent_energy_Ha=E,independent_spin_square=s2))
    # Candidate scores use the full-space action restricted to the same pool.
    score_errors={}
    for branch in ('classical','union'):
        with np.load(out/f'{branch}-scores.npz') as z:
            ids=z['ids'];saved_r=z['residual'];saved_den=z['denominator'];saved_EN=z['EN'];saved_CEN2=z['CEN2']
        diagonal=engine.diagonal(ids);raw=bmeta['energy_Ha']-diagonal;den=np.where(raw>0,1.,-1.)*np.maximum(abs(raw),1e-12)
        residual=engine.action(B,c0,ids);a0=residual/den
        a1=(residual+engine.action(ids,a0,ids)-diagonal*a0)/den
        effective=residual+engine.action(ids,a1,ids)-diagonal*a1
        en=abs(residual)**2/abs(den);cen2=abs(effective)**2/abs(den)
        score_errors[branch]=dict(residual=float(np.max(abs(residual-saved_r))),denominator=float(np.max(abs(den-saved_den))),
            EN=float(np.max(abs(en-saved_EN))),CEN2=float(np.max(abs(cen2-saved_CEN2))))
        # Verify saved decisions have exact cardinality and preserve whole bundles.
        groups=occupation_groups(ids,m['norb']);weights={key:sum(float(cen2[np.searchsorted(ids,x)]) for x in values) for key,values in groups.items()}
        dec=json.loads((out/f'{branch}-CEN2-decisions.json').read_text());previous=float('inf');seen=[]
        for d in dec:
            key=tuple(d['key']);assert len(groups[key])==d['size'];assert weights[key]<=previous+1e-10;previous=weights[key]
            assert abs(weights[key]-d['score'])<1e-8;seen.extend(groups[key])
        with np.load(out/f'{branch}-CEN2.npz') as z:assert np.array_equal(np.union1d(B,seen),z['ids'])
    assert max(errors.values())<1e-7,errors
    assert max(v for r in score_errors.values() for v in r.values())<1e-8,score_errors
    ranking=json.loads((BASE/'generator-ranking'/case/'result.json').read_text());assert [x['our_rank'] for x in ranking['comparison_to_table']]==list(range(1,11))
    assert max(abs(x['difference_Ha']) for x in ranking['comparison_to_table'])<.5e-9
    published=dict(classical_CEN2_error_mHa=93.45,QRE_CEN2_error_mHa=52.95,gap_mHa=40.51,zero_direct_selected=360)
    classical=next(x for x in selected_rows if x['branch']=='classical' and x['rule']=='CEN2');qre=next(x for x in selected_rows if x['branch']=='union' and x['rule']=='CEN2')
    comparison=dict(published=published,our_classical_CEN2_error_mHa=classical['error_mHa'],our_QRE_CEN2_error_mHa=qre['error_mHa'],
        our_gap_mHa=1000*(classical['energy_Ha']-qre['energy_Ha']),our_zero_direct_selected=qre['selected_QRE_exclusive_zero_direct_residual'])
    comparison['gap_difference_from_published_mHa']=comparison['our_gap_mHa']-published['gap_mHa']
    report=dict(status='PASSED_IMPLEMENTATION_AUDIT',case=case,errors=errors,score_errors=score_errors,rows=selected_rows,
        reference=reference,published_comparison=comparison,wall_seconds=time.perf_counter()-start,
        exact_published_energy_reproduction=False,
        remaining_difference='Exact-capacity packing and equal-score ordering not fully specified in paper. Our feasibility-preserving rule is disclosed; do not replace discrepancies by published numbers.',
        scope='One H12 geometry, ideal reference/exact probability workflow; no RAACS comparison or quantum-resource advantage demonstrated')
    write(BASE/'audit'/case/'result.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);a=p.parse_args();main(a.case)
