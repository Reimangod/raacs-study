"""Cross-check archived-H CI diagnostics using the integral-driven solver."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,lzma,hashlib,csv
from collections import defaultdict
from qualification import OUTPUT,physical,write
from classical_controls import Solver,spin_complete

BASE=OUTPUT/'ci-space-counterfactual-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not (BASE/'audit.json').exists()
    records=[json.loads(line) for line in lzma.open(BASE/'states.jsonl.xz','rt')]
    solvers={};cache={};max_error=0.;max_spin=0.;max_residual=0.
    stages=defaultdict(list)
    for r in records:
        case=r['case']
        if case not in solvers:solvers[case]=Solver(*physical(case))
        for idsfield,efield in [('ids64','E64_Ha'),('ids128','E128_Ha'),('nested128_ids','nested128_energy_Ha')]:
            ids=r[idsfield];key=(case,tuple(ids))
            assert spin_complete(ids,solvers[case].meta['norb'])==ids
            if key not in cache:cache[key]=solvers[case].solve(ids)
            sol=cache[key];err=abs(sol['energy_Ha']-r[efield]);assert err<1e-9
            max_error=max(max_error,err);max_spin=max(max_spin,sol['full_S2_vector_norm'])
            max_residual=max(max_residual,sol['reduced_residual_norm'])
        assert set(r['ids64'])<=set(r['ids128'])
        assert r['ids128']==r['nested128_ids']
        assert r['E128_Ha']<=r['E64_Ha']+1e-8
        if r['role']=='beam-screen':
            stages[(case,r['scope'],r['criterion'],r['seed'],r['depth'])].append(r)
    checked=0;positive=0
    for row in csv.DictReader((BASE/'candidate-stages.csv').open()):
        key=(row['case'],row['scope'],row['criterion'],int(row['seed']),int(row['depth']))
        rs=stages[key];assert len(rs)==8
        low64=min(r['E64_Ha'] for r in rs);low128=min(r['E128_Ha'] for r in rs)
        winner=next(r for r in rs if r['circuit_id']==row['D64_winner'])
        assert winner['E64_Ha']<=low64+1e-8
        loss=max(0.,1000*(winner['E128_Ha']-low128))
        assert abs(loss-float(row['D64_choice_loss_at_D128_mHa']))<1e-8
        ties=[r for r in rs if r['E64_Ha']<=low64+1e-8]
        assert len(ties)==int(row['D64_tie_size'])
        tiedloss=max(0.,1000*(min(r['E128_Ha'] for r in ties)-low128))
        assert abs(tiedloss-float(row['D64_tie_best_loss_mHa']))<1e-8
        positive+=loss>1e-5;checked+=1
    result=json.loads((BASE/'result.json').read_text())
    for source in result['source_manifest']:
        folder=OUTPUT/'score-search-v2/runs'/source['scope']/source['criterion']/source['case']/str(source['seed'])
        assert sha(folder/'result.json')==source['result_sha256']
        assert sha(folder/'construction/draws.sqlite')==source['source_draws_sha256']
    assert len(records)==8436 and checked==912 and positive==10
    report=dict(status='PASSED',state_contexts=len(records),energy_comparisons=3*len(records),
        distinct_CI_spaces=len(cache),candidate_stages=checked,positive_choice_losses=positive,
        max_energy_discrepancy_Ha=max_error,max_S2_vector_norm=max_spin,
        max_projected_eigenvector_residual=max_residual,source_hashes_verified=114,
        method='IntegralHamiltonian plus explicit fermionic S2, compared with archived Hamiltonian/OpenFermion spin projection',
        limitation='Energy and membership/statistic cross-check; original sampling replay is covered by source audit',
        evidence_sha256={n:sha(BASE/n) for n in ('protocol.json','result.json','states.jsonl.xz','states.csv','candidate-stages.csv')})
    write(BASE/'audit.json',report);print(json.dumps(report))
if __name__=='__main__':main()
