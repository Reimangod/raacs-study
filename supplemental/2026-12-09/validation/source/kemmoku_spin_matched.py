"""Equalize the retained exact-singlet dimension in each D<=16 coefficient/frequency pair."""
from kemmoku_fixed_circuits import SPEC as PRIOR,calculate_trial,Cache,DIR,OUTPUT,write,physical,np
from fixed_spin_dimension_published import canonical_columns
from classical_controls import projector,populations
from threadpoolctl import threadpool_limits
from scipy.linalg import eigh
from collections import defaultdict
import json,sys
SPEC=dict(cases=PRIOR['systems'],seeds='all previous 80 banks',D_max=16,spin_dimension='smaller of the two actual singlet dimensions of this bank',
    ranking='retain HF first when present; then increasing eigenenergy within spatial occupation block, tie by occupation and local index, identical rule for both arms',
    audit='check both full singlet limits against prior run; require unchanged D and identical retained singlet dimension; no circuit alterations')
def cut(cache,ids,dim):
    lost=cache.solver.backend
    H=lost.matrix(ids,ids)
    m=cache.meta;Q=projector(ids,m['norb'])
    if Q.shape[1]==dim:return float(eigh(Q.T@H@Q,subset_by_index=[0,0],eigvals_only=True)[0])
    blocks=defaultdict(list)
    for j in range(Q.shape[1]):
        keys=set()
        for i in np.flatnonzero(abs(Q[:,j])>1e-14):
            a,b=populations(ids[i],m['norb']);keys.add((a|b,a&b))
        assert len(keys)==1
        blocks[next(iter(keys))].append(j)
    ha,hb=populations(m['hf_id'],m['norb']);hf=(ha|hb,ha&hb);vectors=[]
    for key,ii in sorted(blocks.items()):
        q=Q[:,ii];val,v=eigh(q.T@H@q)
        start=0
        while start<len(val):
            end=start+1
            while end<len(val) and abs(val[start]-val[end])<1e-10:end+=1
            v[:,start:end]=canonical_columns(v[:,start:end]);start=end
        for j,ee in enumerate(val):vectors.append(((key!=hf,round(float(ee),10),key,j),q@v[:,j]))
    U=np.column_stack([v for _,v in sorted(vectors,key=lambda z:z[0])[:dim]])
    assert U.shape[1]==dim and np.max(abs(U.T@U-np.eye(dim)))<1e-9
    return float(eigh(U.T@H@U,subset_by_index=[0,0],eigvals_only=True)[0])
def run():
    rows=[]
    prior=json.loads((DIR/'kemmoku-local-refinement.json').read_text())
    for case in SPEC['cases']:
        meta,h,g=physical(case);ci=Cache(meta,h,g);memo={}
        for q in (r for r in prior['rows'] if r['case']==case and r['cap']==16):
            folder=OUTPUT/f"bank-d128-v1/runs/{case}/joint-{q['K']}/{q['seed']}/result.json"
            j=calculate_trial(json.loads(folder.read_text()),ci,True)[0]
            d=min(j['singlet_mix'],j['singlet_frequency'])
            indices={}
            for arm in ('mix','frequency'):
                assert abs(j[arm+'_Ha']-q[arm+'_Ha'])<1e-9 and j['singlet_'+arm]==q['singlet_'+arm]
                ids=j[arm+'_ids']
                for target in {d,j['singlet_'+arm]}:
                    key=(tuple(ids),target)
                    if key not in memo:memo[key]=cut(ci,ids,target)
                    if target==j['singlet_'+arm]:assert abs(memo[key]-j[arm+'_Ha'])<1e-8
                indices[arm]=memo[(tuple(ids),d)]
                assert indices[arm]>=j[arm+'_Ha']-1e-8
            rows.append(dict(case=case,K=q['K'],seed=q['seed'],actual_D=q['actual_D'],singlets_common=d,
                source_singlets=[j['singlet_mix'],j['singlet_frequency']],mix_Ha=indices['mix'],frequency_Ha=indices['frequency'],
                matched_difference_mHa=1000*(indices['mix']-indices['frequency'])))
    assert len(rows)==80
    write(DIR/'kemmoku-matched-spin.json',dict(rows=rows))
if __name__=='__main__':
    if '--register' in sys.argv:(DIR/'kemmoku-matched-spin-protocol.json').write_text(json.dumps(SPEC,indent=2))
    else:
        assert json.loads((DIR/'kemmoku-matched-spin-protocol.json').read_text())==SPEC
        with threadpool_limits(limits=1):run()
