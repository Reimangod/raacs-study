"""Same final dimension across the archived circuits of each system in Tables 32–33."""
from audit_published_comparisons import BASE, OUT, CASES, pinned
from qualification import write, np
from large_fixed_bank_energy import ordered_map
from benchmark.integral_hamiltonian import IntegralHamiltonian
from frontierloop.singlet import basis
from paperstudy.ci import blocked_to_interleaved
from scipy.linalg import eigh
from collections import defaultdict
from threadpoolctl import threadpool_limits
import hashlib, json, sys

SPEC=dict(determinants=1024,cases=CASES[-2:],dimensions=[32,64,120,'common largest'],
    common_largest='smallest observed exact-singlet dimension across all qualified controls and repeats at that geometry',
    inclusion='all original tabulated rows with D=1024; underfilled have no comparative energy',
    primary_order='HF first, then ascending physical H eigenenergy within each spatial occupation block, rounded to 10 decimals; tie by (occupied, doubly occupied, local index)',
    secondary_order='HF first, then excitation rank relative to HF, then same block-energy order',
    degeneracy='canonical ordered projection of coordinate axes within numerically degenerate eigenspaces (1e-10 Ha)',
    energies='variational projected eigenvalues, no FCI amplitudes or reference energies used in selection',
    validation='full-space limit checked against independent PySCF reduced-density-matrix physical H, nested monotonicity and spin basis checked',
    interpretation='final retained singlet dimension and 1024 input determinants fixed; neither fitted circuits nor total classical construction costs matched')
def canonical_columns(v):
    if v.shape[1]==1: return v
    projection=v@v.T
    cols=[]
    for col in projection.T:
        z=col.copy()
        for u in cols: z-=u*(u@z)
        norm=np.linalg.norm(z)
        if norm>1e-9: cols.append(z/norm)
        if len(cols)==v.shape[1]:break
    out=np.column_stack(cols)
    assert np.max(abs(out@out.T-projection))<1e-8
    return out

def reduced_hamiltonian(backend, meta, strings):
    n=meta['norb'];ss=np.array(strings,dtype=np.int64)
    Q,_=basis(ss,n,(meta['nalpha'],meta['nbeta']))
    ids=[blocked_to_interleaved(int(a)|(int(b)<<n),n) for a in strings for b in strings]
    indices,signs=ordered_map(ids,strings,n)
    assert np.array_equal(indices,np.arange(1024))
    H=backend.matrix(ids,ids)*signs[:,None]*signs[None,:]
    assert np.max(abs(H-H.T))<1e-9
    assert np.max(abs((Q.T@Q).toarray()-np.eye(Q.shape[1])))<1e-10
    red=np.asarray(Q.T@(H@Q))
    groups=defaultdict(list)
    for j in range(Q.shape[1]):
        rows=Q.indices[Q.indptr[j]:Q.indptr[j+1]]
        keys={(strings[i//32]|strings[i%32],strings[i//32]&strings[i%32]) for i in rows}
        assert len(keys)==1
        groups[next(iter(keys))].append(j)
    X=np.zeros(red.shape);entries=[];hf=(1<<meta['nalpha'])-1
    for (occ,doub),cols in sorted(groups.items()):
        val,v=eigh(red[np.ix_(cols,cols)])
        start=0
        while start<len(val):
            end=start+1
            while end<len(val) and abs(val[start]-val[end])<1e-10:end+=1
            v[:,start:end]=canonical_columns(v[:,start:end])
            start=end
        off=len(entries)
        X[np.ix_(cols,range(off,off+len(val)))]=v
        exc=(occ&~hf).bit_count()+(doub&~hf).bit_count()
        for k,w in enumerate(val):
            entries.append((int((occ,doub)!=(hf,hf)),round(float(w),10),occ,doub,k,exc))
    assert sum(x[0]==0 for x in entries)==1
    return X.T@red@X,entries
def run():
    prior=json.loads((OUT/'strict-singlet.json').read_text())['rows']
    cat={r['record_id']:r for r in pinned('data/catalog.csv')}
    output=[]
    for case in SPEC['cases']:
        group=[r for r in prior if r['case']==case]
        common=min(r['singlet_dimension'] for r in group)
        phys=BASE/'outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1/data/physical'/case
        meta=json.loads((phys/'problem.json').read_text())
        with np.load(phys/'integrals.npz') as f: backend=IntegralHamiltonian(f['h1'],f['eri'],meta['core_energy'])
        cache={}
        for row in group:
            raw=cat[row['record_id']]
            eid=raw['historical_endpoint_id'];archive=BASE/'outputs/paper-aligned-confirmation-2026-10-28'
            ep=archive/('naphthalene-extension-v1/readouts/endpoints/'+eid+'.json' if case==CASES[-2] else 'matched-shot-D-v1/endpoints/'+eid+'/result.json')
            assert hashlib.sha256(ep.read_bytes()).hexdigest()==row['endpoint_sha256']
            assert hashlib.sha256((phys/'integrals.npz').read_bytes()).hexdigest()==row['integrals_sha256']
            strings=tuple(json.loads(ep.read_text())['CI_strings'])
            if strings not in cache:
                matrix,entries=reduced_hamiltonian(backend,meta,strings)
                full=eigh(matrix,subset_by_index=[0,0],eigvals_only=True)[0]
                assert abs(full-row['energy_Ha'])<1e-8
                energies=[]
                for rule in ('block_energy','excitation_rank'):
                    idx=sorted(range(len(entries)),key=lambda i: entries[i][:5] if rule=='block_energy' else (entries[i][0],entries[i][-1],*entries[i][1:5]))
                    prev=None
                    for dim in sorted({32,64,120,common}):
                        jj=idx[:dim];assert len(jj)==dim
                        e=eigh(matrix[np.ix_(jj,jj)],subset_by_index=[0,0],eigvals_only=True)[0]
                        assert e>=full-1e-8 and (prev is None or e<=prev+1e-8)
                        if dim==len(entries):assert abs(e-full)<1e-8
                        energies.append(dict(rule=rule,dim=dim,energy_Ha=float(e)))
                        prev=e
                cache[strings]=energies
            for energy in cache[strings]:
                output.append(dict(case=case,method=row['method'],seed=row['seed'],record_id=row['record_id'],**energy))
    write(OUT/'fixed-spin-dimensions.json',dict(rows=output,shots=0,qualified_sources=len(prior)))
if __name__=='__main__':
    if '--register' in sys.argv:
        (OUT/'fixed-spin-protocol.json').write_text(json.dumps(SPEC,indent=2))
    else:
        assert json.loads((OUT/'fixed-spin-protocol.json').read_text())==SPEC
        with threadpool_limits(limits=1): run()
