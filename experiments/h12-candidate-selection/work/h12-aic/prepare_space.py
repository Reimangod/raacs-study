"""Prepare a common Slater--Condon matrix containing every possible trial pool."""
import sys,json
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work/raacs-validation-20261201'))
from qualification import OUTPUT
import qre_inputs
from qre_sparse_ci import SparseCI,singlet_basis,occupation_groups,occupation_key
from qre_candidate_selection import pack
from qre_classical_pool_controls import complete_groups
OUT=ROOT/'outputs/h12-aic-20261209/bundle'
def build(d):
    case='H12_R'+d
    qb=OUTPUT/('h12-two-bonds-a100-v1/classical' if d=='1.2' else 'qre-full-workflow-v1')
    qre_inputs.BASE=qb
    meta,h,g,ref,_=qre_inputs.load(case)
    with np.load(qb/'baseline'/case/'baseline.npz') as z:
        B=z['ids'];sector=z['sector_ids'];score=z['hci'];r=z['residual']
    energy=json.loads((qb/'baseline'/case/'result.json').read_text())['energy_Ha']
    fixed=set(B)|set(ref); positive=sector[score>0]
    groups=complete_groups((int(x) for x in positive if x not in fixed),12)
    if d=='1.8':
        with np.load(qb/'selection-v2'/case/'pools.npz') as z: classical=z['classical']
    else:
        vals=dict(zip(positive,score[score>0]))
        classical,_=pack(groups,vals,30000,reserve_closed=2)
    assert len(B)==(3703 if d=='1.2' else 14463) and len(classical)==30000
    classical=np.union1d(classical,np.setdiff1d(ref,B))
    possible=set()
    for seed in range(7000,7003):
        f=json.loads((OUT/f'circuit-{d}-{seed}.json').read_text())
        assert f['problem_id']==meta['problem_id']
        for m in f['members']: possible.update(m['ideal_support'])
    allraw=np.array(sorted(possible),dtype=np.int64)
    extras=complete_groups(allraw,12)
    allids=np.array(sorted(fixed|set(classical)|{x for v in extras.values() for x in v}),dtype=np.int64)
    solver=SparseCI(meta,h,g,sector)
    H=solver.matrix(allids).tocsr()
    Q=singlet_basis(allids,12)
    sparse.save_npz(OUT/f'H-{d}.npz',H)
    sparse.save_npz(OUT/f'Q-{d}.npz',Q)
    keys=np.array([occupation_key(int(x),12)[:2] for x in allids])
    scored=set(map(int,positive))|fixed
    enumerated_bundles={x for v in groups.values() for x in v}
    # The HCI baselines grow monotonically. Every number/spin-conserving
    # single and double from every final baseline parent was actually tested.
    blist=list(map(int,B))
    evaluated=[int(x) in enumerated_bundles or any((int(x)^y).bit_count()<=4 for y in blist) for x in allraw]
    np.savez_compressed(OUT/f'space-{d}.npz',ids=allids,keys=keys,B=B,classical=classical,
                        energy=energy,residual=r[np.searchsorted(sector,allids)],raw=allraw,
                        hci_scored=[int(x) in scored for x in allraw],hci_seen=evaluated)
    print(d,'baseline',len(B),'matrix',H.shape,H.nnz,flush=True)
if __name__=='__main__':build(sys.argv[1])
