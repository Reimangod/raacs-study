"""Independent spin/energy validation and summaries for fixed-pool diagnostics."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,hashlib
from collections import defaultdict
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from openfermion import get_sparse_operator,s_squared_operator
from qualification import OUTPUT,REFERENCES,physical,write
from classical_controls import spin_complete

def main():
    root=OUTPUT/'incremental-proposals-v1';r=json.loads((root/'results.json').read_text());checks={};operators={};max_error=0.
    assert r['status']=='COMPLETED' and len(r['rows'])==1440 and len(r['sources'])==20
    for source in r['sources']:
        assert hashlib.sha256((OUTPUT/source['path']/'independent-final.json').read_bytes()).hexdigest()==source['counts_sha256']
    groups=defaultdict(list)
    for row in r['rows']:
        case=row['case'];ids=row['ids'];key=(case,tuple(ids))
        if case not in operators:
            m,_,_=physical(case);H=sparse.load_npz(REFERENCES/case/'hamiltonian.npz')
            S=get_sparse_operator(s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr();operators[case]=(m,H,S)
        m,H,S=operators[case]
        assert len(ids)==row['actual_d']<=row['D_cap'] and spin_complete(ids,m['norb'])==ids
        if key not in checks:
            spin=S[ids][:,ids].toarray();w,v=eigh(spin);Q=v[:,abs(w)<1e-10]
            outside=S[:,ids].tolil();outside[ids,:]=0;assert sparse.linalg.norm(outside.tocsr())<1e-10
            energy=float(eigh(Q.T@H[ids][:,ids].toarray()@Q,eigvals_only=True)[0])
            checks[key]=energy
        error=abs(checks[key]-row['energy_Ha']);max_error=max(max_error,error);assert error<1e-9
        groups[(case,row['pool_cap'],row['D_cap'],row['rule'],row['branch'])].append(row)
    summary=[]
    for (case,pool,D,rule,branch),g in sorted(groups.items()):
        assert len(g)==10
        classical=groups[(case,pool,D,rule,'classical')];ce=classical[0]['energy_Ha']
        assert max(abs(x['energy_Ha']-ce) for x in classical)<1e-12
        summary.append(dict(case=case,pool_cap=pool,D_cap=D,rule=rule,branch=branch,source_samples=10,
            mean_error_mHa=float(np.mean([x['error_mHa'] for x in g])),sd_error_mHa=float(np.std([x['error_mHa'] for x in g],ddof=1)),
            mean_gain_over_classical_mHa=float(np.mean([1000*(ce-x['energy_Ha']) for x in g])),
            min_actual_d=min(x['actual_d'] for x in g),max_actual_d=max(x['actual_d'] for x in g),
            min_measured_exclusive_pool_d=min(x['measured_exclusive_pool_d'] for x in g),max_measured_exclusive_pool_d=max(x['measured_exclusive_pool_d'] for x in g),
            mean_selected_measured_exclusive=float(np.mean([x['selected_measured_exclusive'] for x in g]))))
    with (root/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    assert all(row['measured_exclusive_pool_d']==0 for row in r['rows'] if row['pool_cap']=='all')
    write(root/'audit.json',dict(status='COMPLETED',posthoc_readouts=1440,source_banks=20,new_constructions=0,
        independent_unique_CI_checks=len(checks),max_energy_difference_Ha=max_error,source_hashes_verified=True,
        all_measured_candidates_in_uncapped_classical_pool=True,
        caution='All classical rows within a cell are the same deterministic control. This does not count 1440 independent experiments. QRE transport/reference/projector are not implemented.'))
    print(json.dumps(dict(status='COMPLETED',independent_unique_CI_checks=len(checks),max_energy_difference_Ha=max_error)),flush=True)

if __name__=='__main__':main()
