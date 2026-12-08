"""Independent audits of continued states and fixed-support singlet diagnostics."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,csv
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
import openfermion as of
from qiskit.quantum_info import SparsePauliOp
from qualification import OUTPUT,write
from paper_adapt_inputs import load
from benchmark.integral_hamiltonian import IntegralHamiltonian
from adapt_math import paper_pool

BASE=OUTPUT/'adapt-paper-reproduction';OUT=BASE/'stop-diagnostic';ANA=OUT/'analysis'

def main():
    protocol=json.loads((OUT/'protocol.json').read_text());assert json.loads((OUT/'terminal.json').read_text())['total']==70
    for f in protocol['sources']:assert hashlib.sha256((OUT/'software'/f['path']).read_bytes()).hexdigest()==f['sha256']
    cases={};cache={};errors=defaultdict(float);rows=[];spinrows=[];gradients_checked=0
    for job in protocol['jobs']:
        case,seed=job['case'],job['seed'];folder=OUT/'runs'/case/str(seed);original_folder=BASE/'production'/case/str(seed)
        r=json.loads((folder/'result.json').read_text());original=json.loads((original_folder/'result.json').read_text())
        assert hashlib.sha256((original_folder/'result.json').read_bytes()).hexdigest()==r['source_sha256']
        assert hashlib.sha256((folder/'sampling.npz').read_bytes()).hexdigest()==r['sampling_sha256']
        if case not in cases:
            m,h,g,H=load(case);backend=IntegralHamiltonian(h,g,m['core_energy']);n=m['n_qubits']
            S=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=n).tocsr();pool=paper_pool(n)
            flips=np.array([p.flip_mask for p in pool]);masks=np.array([sum(1<<(n-1-i) for i,p in enumerate(op.label) if p in 'YZ') for op in pool])
            ny=np.array([op.label.count('Y') for op in pool]);ref=json.loads((BASE/'inputs'/case/'qualification.json').read_text())['reference_energy_Ha']
            cases[case]=(m,H,backend,S,pool,flips,masks,ny,ref)
        m,H,backend,S,pool,flips,masks,ny,ref=cases[case];n=m['n_qubits'];Ns=original['config']['Ns'];R=original['config']['R']
        with np.load(original_folder/'sampling.npz') as a:state=a['final_state'].copy()
        fixed_p=abs(state)**2;fixed_p/=fixed_p.sum();data=np.load(folder/'sampling.npz');rng,frng=[np.random.default_rng(s) for s in r['random_seeds']]
        valid={x for x in range(1<<n) if sum((x>>(n-1-2*i))&1 for i in range(m['norb']))==m['nalpha'] and sum((x>>(n-2-2*i))&1 for i in range(m['norb']))==m['nbeta']}
        def evaluate(ci):
            ids=np.array(ci['ids']);key=(case,tuple(ids))
            if key not in cache:
                M=backend.matrix(ids,ids);w,v=eigh(M,subset_by_index=(0,0));cache[key]=(float(w[0]),v[:,0])
            E,c=cache[key];errors['energy_Ha']=max(errors['energy_Ha'],abs(E-ci['energy_Ha']))
            errors['spin_square']=max(errors['spin_square'],abs(float(np.vdot(c,S[ids][:,ids]@c).real)-ci['spin_square']))
            assert E>=ref-1e-8
            return ids,E,c
        def select(a):return sorted([int(x) for x in np.flatnonzero(a) if int(x) in valid and a[x]/Ns>=1e-10],key=lambda x:(-int(a[x]),x))[:R]
        CNOT=original['final_paper_CNOT'];apps=0;previous=original['paper_reported_final']
        for k,row in enumerate(r['history']):
            assert row['step']==k+1 and row['CI_before']==previous
            ids,E,c=evaluate(row['CI_before']);v=np.zeros(1<<n,complex);v[ids]=c;hv=H@v
            phase=(1j**ny[:,None])*np.where(np.bitwise_count(masks[:,None]&ids[None,:])%2==0,1,-1)
            gradients=-2*np.imag(np.sum(hv[flips[:,None]^ids[None,:]].conj()*phase*c[None,:],axis=1));gradients_checked+=len(gradients)
            errors['gradients']=max(errors['gradients'],float(np.max(abs(gradients-row['gradients']))))
            j=row['selected_index'];assert row['label']==pool[j].label and abs(row['gradients'][j])==max(abs(x) for x in row['gradients'])
            P=SparsePauliOp(row['label']).to_matrix(sparse=True);pv=P@v;B=float(np.vdot(pv,H@pv).real)
            trial=np.cos(row['theta'])*v+1j*np.sin(row['theta'])*pv
            minimum=float(eigh(np.array([[E,gradients[j]/2],[gradients[j]/2,B]]),eigvals_only=True)[0])
            errors['minimum_Ha']=max(errors['minimum_Ha'],abs(float(np.vdot(trial,H@trial).real)-minimum))
            state=np.cos(row['theta'])*state+1j*np.sin(row['theta'])*(P@state)
            p=abs(state)**2;p/=p.sum();savedp=data['probabilities'][k]
            errors['probability']=max(errors['probability'],float(np.max(abs(p-savedp))))
            counts=data['counts'][k];fixed=data['fixed_counts'][k]
            assert counts.sum()==Ns and fixed.sum()==Ns
            assert np.array_equal(rng.multinomial(Ns,savedp),counts) and np.array_equal(frng.multinomial(Ns,fixed_p),fixed)
            assert select(counts)==row['CI']['ids'] and select(fixed)==row['fixed_CI']['ids']
            evaluate(row['CI']);evaluate(row['fixed_CI']);previous=row['CI']
            CNOT+=2*(sum(p!='I' for p in row['label'])-1);apps+=Ns*CNOT;assert row['CNOT']==CNOT
        errors['state']=max(errors['state'],float(np.max(abs(state-data['final_state']))))
        assert r['continuation_extra_CNOT_applications']==apps and r['continuation_extra_model_shots']==10*Ns and r['fixed_control_extra_model_shots']==10*Ns
        assert len(r['history'])==10 and r['final']==previous and r['fixed_final']==r['history'][-1]['fixed_CI']
        original_E=r['original_final']['energy_Ha'];continued_E=r['final']['energy_Ha'];fixed_E=r['fixed_final']['energy_Ha']
        rows.append(dict(case=case,seed=seed,original_error_mHa=1000*(original_E-ref),continued_error_mHa=1000*(continued_E-ref),
            fixed_error_mHa=1000*(fixed_E-ref),continued_minus_fixed_mHa=1000*(continued_E-fixed_E),
            continued_minus_original_mHa=1000*(continued_E-original_E),
            original_last_two_sets_identical=r['original_last_two_sets_identical'],max_gradient_at_stop=r['max_gradient_at_original_stop'],
            added_shots_per_branch=10*Ns,extra_continuation_CNOT_applications=apps))
        # Strict singlet inside the same observed determinant support. This
        # is not spin completion and does not grant uncounted configurations.
        ids=np.array(original['paper_reported_final']['ids']);sm=S[ids][:,ids].toarray();sw,su=eigh(sm);W=su[:,sw<1e-8]
        if W.shape[1]:
            strict=float(eigh(W.conj().T@backend.matrix(ids,ids)@W,eigvals_only=True)[0])
            residual=float(np.linalg.norm(S[:,ids]@W));assert residual<1e-7
        else:strict=None;residual=None
        closure=set(map(int,ids));front=list(closure)
        while front:
            x=front.pop();neighbors=S.getrow(x)
            for y,value in zip(neighbors.indices,neighbors.data):
                if abs(value)>1e-12 and int(y) not in closure:closure.add(int(y));front.append(int(y))
        spinrows.append(dict(case=case,seed=seed,D=len(ids),singlet_dimension=W.shape[1],
            raw_error_mHa=1000*(original_E-ref),raw_spin_square=original['paper_reported_final']['spin_square'],
            strict_singlet_error_mHa=None if strict is None else 1000*(strict-ref),strict_spin_residual=residual,
            spin_completion_dimension=len(closure),published_D_cap=R,
            completion_exceeds_cap=len(closure)>R))
    assert max(errors.values())<1e-8,dict(errors)
    ANA.mkdir(exist_ok=True)
    for filename,records in [('trials.csv',rows),('spin-diagnostic.csv',spinrows)]:
        with (ANA/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    summary=[]
    for case in sorted(cases):
        rr=[r for r in rows if r['case']==case];ss=[r for r in spinrows if r['case']==case]
        out=dict(case=case,n=len(rr),original_same_support_stops=sum(r['original_last_two_sets_identical'] for r in rr),
            continuation_improves_over_fixed=sum(r['continued_minus_fixed_mHa']<-1e-8 for r in rr),
            continuation_worsens_over_fixed=sum(r['continued_minus_fixed_mHa']>1e-8 for r in rr))
        for key in ('original_error_mHa','continued_error_mHa','fixed_error_mHa','continued_minus_fixed_mHa','max_gradient_at_stop'):
            a=np.array([r[key] for r in rr]);out[key]=dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),min=float(a.min()),max=float(a.max()))
        vals=[r['strict_singlet_error_mHa'] for r in ss if r['strict_singlet_error_mHa'] is not None]
        out['strict_singlet_mean_error_mHa']=None if not vals else float(np.mean(vals));out['strict_singlet_exists_trials']=len(vals)
        out['spin_completion_exceeds_cap_trials']=sum(r['completion_exceeds_cap'] for r in ss)
        summary.append(out)
    write(ANA/'summary.json',summary)
    audit=dict(status='PASSED',source_trajectories=70,new_independent_constructions=0,additional_updates=700,frozen_control_readouts=700,
        all_gradient_checks=gradients_checked,independent_CI_spaces=len(cache),max_errors=dict(errors),actual_QPU_shots=0,
        source_manifest_verified=True,sampling_replayed=True,statistical_scope='descriptive exploratory continuation of existing trajectories')
    write(ANA/'audit.json',audit);print(json.dumps(dict(audit=audit,summary=summary)),flush=True)

if __name__=='__main__':main()
