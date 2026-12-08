"""Re-evaluate tables 32 and 33 on their exact archived determinant lists."""
from audit_published_comparisons import BASE, OUT, CASES, pinned
from qualification import write, np
from frontierloop.singlet import basis, diagonalize
from pyscf import lib
import json, hashlib, statistics, ffsim
from threadpoolctl import threadpool_limits

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def compute():
    archive = BASE/'outputs/paper-aligned-confirmation-2026-10-28'
    phys = BASE/'outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1/data/physical'
    table = json.loads((OUT/'audit.json').read_text())
    catalog = {r['record_id']:r for r in pinned('data/catalog.csv')}
    output = []
    unique_spaces = 0
    for case in CASES[-2:]:
        p = phys/case
        meta = json.loads((p/'problem.json').read_text())
        with np.load(p/'integrals.npz',allow_pickle=False) as z:
            h,g = z['h1'],z['eri']
        for k,a in [('h1',h),('eri',g)]:
            assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==meta['physical_arrays_sha256'][k]
        ham = ffsim.MolecularHamiltonian(h,g,constant=meta['core_energy'])
        ne = (meta['nalpha'],meta['nbeta'])
        cache={}
        for group in (r for r in table['rows'] if r['case']==case):
            for id_ in group['source_record_ids']:
                published=catalog[id_]
                if not published['energy_Ha']:
                    assert published['readout_status']=='D_UNDERFILLED'
                    continue
                eid=published['historical_endpoint_id']
                ep=(archive/'naphthalene-extension-v1/readouts/endpoints'/(eid+'.json') if case==CASES[-2] else archive/'matched-shot-D-v1/endpoints'/eid/'result.json')
                info=json.loads(ep.read_text())
                assert info['id']==eid and str(info['seed'])==published['replicate'] and info['method']==group['method']
                assert digest(type(ep)(info['root']))==info['root_SHA256']
                root=json.loads(type(ep)(info['root']).read_text())['result']
                assert root['spin_penalty']==.1 and abs(root['energy_Ha']-float(published['energy_Ha']))<1e-9
                assert abs(root['penalized_energy_Ha']-root['energy_Ha']-.1*root['spin_square'])<1e-8
                strings=tuple(info['CI_strings'])
                assert len(set(strings))==32 and info['actual_D']==root['D']==1024 and strings==tuple(sorted(strings))
                if strings not in cache:
                    ss=np.array(strings,dtype=np.int64)
                    Q,si=basis(ss,len(h),ne)
                    solve,_=diagonalize(ham,ne,ss,Q,{'per_CI_wall_cap_seconds':90,'eigenvector_residual_tolerance':1e-7})
                    cache[strings]=dict(**solve,singlet_dimension=si['singlet_dimension'])
                sol=cache[strings]
                # For the same selected space the strict singlet is a trial state for the penalized ground energy.
                assert sol['energy_Ha']>=root['penalized_energy_Ha']-1e-7
                shift=1000*(sol['energy_Ha']-root['energy_Ha'])
                output.append(dict(case=case,method=group['method'],record_id=id_,endpoint_sha256=digest(ep),integrals_sha256=digest(p/'integrals.npz'),
                    seed=info['seed'],old_spin=root['spin_square'],old_energy=root['energy_Ha'],shift_mHa=shift,**sol))
        unique_spaces += len(cache)
    assert len(output)==36
    write(OUT/'strict-singlet.json',dict(rows=output,quantum_shots=0,unique_case_spaces=unique_spaces,source_type='unchanged archive determinant lists'))
    for case in CASES[-2:]:
        print(case)
        for group in (r for r in table['rows'] if r['case']==case and r['error_mHa'] is not None):
            rr=[r for r in output if r['case']==case and r['method']==group['method']]
            delta=statistics.mean(r['shift_mHa'] for r in rr)
            print(group['method'],round(group['error_mHa']+delta,4),round(delta,4),[r['singlet_dimension'] for r in rr])
if __name__=='__main__':
    lib.num_threads(1)
    with threadpool_limits(limits=1): compute()
