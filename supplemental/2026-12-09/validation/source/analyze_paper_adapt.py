"""Audit every registered paper-setting trial, without importing its runner."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,hashlib,json
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
import openfermion as of
from qiskit.quantum_info import SparsePauliOp
from qualification import OUTPUT,write
from paper_adapt_inputs import load
from benchmark.integral_hamiltonian import IntegralHamiltonian
from adapt_math import paper_pool

BASE=OUTPUT/'adapt-paper-reproduction';DEST=BASE/'analysis'

def main():
    protocol=json.loads((BASE/'protocol.json').read_text());terminal=json.loads((BASE/'terminal.json').read_text())
    assert terminal['total']==70 and terminal['failed']==0
    for item in protocol['source_manifest']:
        assert hashlib.sha256((OUTPUT/item['path']).read_bytes()).hexdigest()==item['sha256']
    rows=[];all_history={};checks=defaultdict(float);cache={};contexts=0;gradient_checks=0;sampling_calls=0;cases={}
    for job in protocol['jobs']:
        case=job['case'];seed=job['seed'];folder=BASE/'production'/case/str(seed)
        r=json.loads((folder/'result.json').read_text());assert r['status']=='COMPLETED' and r['actual_QPU_shots']==0
        if case not in cases:
            m,h,g,H=load(case);backend=IntegralHamiltonian(h,g,m['core_energy'])
            spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
            labels=[p.label for p in paper_pool(m['n_qubits'])]
            flips=np.array([sum(1<<(m['n_qubits']-1-i) for i,p in enumerate(label) if p in 'XY') for label in labels])
            signs=np.array([sum(1<<(m['n_qubits']-1-i) for i,p in enumerate(label) if p in 'YZ') for label in labels])
            ny=np.array([label.count('Y') for label in labels]);ref=json.loads((BASE/'inputs'/case/'qualification.json').read_text())['reference_energy_Ha']
            cases[case]=(m,H,backend,spin,labels,flips,signs,ny,ref)
        m,H,backend,spin,labels,flips,signs,ny,ref=cases[case];n=m['n_qubits']
        assert hashlib.sha256((BASE/'inputs'/case/'physical.json').read_bytes()).hexdigest()==protocol['inputs'][case]
        assert r['input_problem_id']==m['problem_id']
        assert hashlib.sha256((folder/'sampling.npz').read_bytes()).hexdigest()==r['sampling_sha256']
        valid={x for x in range(1<<n) if sum((x>>(n-1-2*i))&1 for i in range(m['norb']))==m['nalpha'] and sum((x>>(n-2-2*i))&1 for i in range(m['norb']))==m['nbeta']}
        data=np.load(folder/'sampling.npz');state=np.zeros(1<<n,complex);state[m['hf_id']]=1
        rng=np.random.default_rng(r['rng_search_seed']);final_rng=np.random.default_rng(r['rng_evaluation_seed'])
        Ns=r['config']['Ns'];R=r['config']['R'];CNOT=0;applications=0;rotations=[]
        def selected(counts):return sorted((int(x) for x in np.flatnonzero(counts) if int(x) in valid and counts[x]/Ns>=1e-10),key=lambda x:(-int(counts[x]),x))[:R]
        def recompute(ci):
            ids=np.array(ci['ids']);key=(case,tuple(ids))
            if key not in cache:
                mat=backend.matrix(ids,ids);w,v=eigh(mat,subset_by_index=(0,0));cache[key]=(float(w[0]),v[:,0])
            E,c=cache[key];checks['CI_energy_Ha']=max(checks['CI_energy_Ha'],abs(E-ci['energy_Ha']))
            s2=float(np.vdot(c,spin[ids][:,ids]@c).real)
            checks['spin_square']=max(checks['spin_square'],abs(s2-ci['spin_square']))
            assert E>=ref-1e-8 and len(ids)==ci['actual_D'] and len(ids)<=R
            return ids,E,c
        for k,row in enumerate(r['history']):
            counts=data['counts'][k];p=data['probabilities'][k];contexts+=1;sampling_calls+=1
            expected=abs(state)**2;expected/=expected.sum()
            checks['probability']=max(checks['probability'],float(np.max(abs(p-expected))))
            assert counts.sum()==Ns and np.array_equal(rng.multinomial(Ns,p),counts)
            assert selected(counts)==row['CI']['ids'];assert row['paper_CNOT']==CNOT and row['rotations_before']==len(rotations)
            assert row['valid_draws']==sum(int(counts[x]) for x in valid)
            ids,E,c=recompute(row['CI']);applications+=Ns*CNOT
            checks['input_energy_Ha']=max(checks['input_energy_Ha'],abs(float(np.vdot(state,H@state).real)-row['input_energy_Ha']))
            if k>0 and k<len(r['history'])-1:assert abs(row['CI']['energy_Ha']-r['history'][k-1]['CI']['energy_Ha'])>=1e-5
            if 'selected_index' not in row:continue
            fullc=np.zeros(1<<n,complex);fullc[ids]=c;hc=H@fullc
            targets=flips[:,None]^ids[None,:]
            phase=(1j**ny[:,None])*np.where(np.bitwise_count(signs[:,None]&ids[None,:])%2==0,1,-1)
            gradients=-2*np.imag(np.sum(hc[targets].conj()*phase*c[None,:],axis=1));gradient_checks+=len(gradients)
            checks['all_gradients']=max(checks['all_gradients'],float(np.max(abs(gradients-np.array(row['gradients'])))))
            chosen=row['selected_index'];assert labels[chosen]==row['selected_label']
            assert abs(row['gradients'][chosen])==max(abs(x) for x in row['gradients'])
            assert abs(gradients[chosen])>=max(abs(gradients))-1e-9
            P=SparsePauliOp(row['selected_label']).to_matrix(sparse=True);pc=P@fullc
            B=float(np.vdot(pc,H@pc).real);G=float(gradients[chosen]);theta=row['theta']
            optimal=float(eigh(np.array([[E,G/2],[G/2,B]]),eigvals_only=True)[0])
            trial=np.cos(theta)*fullc+1j*np.sin(theta)*pc
            checks['angle_minimum_Ha']=max(checks['angle_minimum_Ha'],abs(float(np.vdot(trial,H@trial).real)-optimal),abs(optimal-row['angle_objective_Ha']))
            state=np.cos(theta)*state+1j*np.sin(theta)*(P@state)
            rotations.append([row['selected_label'],theta]);CNOT+=2*(sum(p!='I' for p in row['selected_label'])-1)
        final_prob=abs(data['final_state'])**2;final_prob/=final_prob.sum();sampling_calls+=1
        assert np.array_equal(final_rng.multinomial(Ns,final_prob),data['independent_counts'])
        checks['final_state']=max(checks['final_state'],float(np.max(abs(state-data['final_state']))))
        assert selected(data['independent_counts'])==r['independent_final']['ids'];recompute(r['independent_final'])
        assert rotations==r['rotations'] and CNOT==r['final_paper_CNOT'] and applications==r['paper_total_CNOT_applications']
        assert len(r['history'])*Ns==r['paper_model_shots'] and r['extra_validation_model_shots']==Ns
        assert r['paper_reported_final']==r['history'][-1]['CI']
        assert r['stop']=='PAPER_ENERGY_CHANGE'
        assert abs(r['history'][-1]['CI']['energy_Ha']-r['history'][-2]['CI']['energy_Ha'])<1e-5
        assert r['Qiskit_max_state_difference']<1e-9 and not r['reference_coefficients_accessed']
        rows.append(dict(case=case,seed=seed,error_mHa=1000*(r['paper_reported_final']['energy_Ha']-ref),
            independent_error_mHa=1000*(r['independent_final']['energy_Ha']-ref),
            input_error_mHa=1000*(r['history'][-1]['input_energy_Ha']-ref),
            actual_D=r['paper_reported_final']['actual_D'],spin_square=r['paper_reported_final']['spin_square'],
            CNOT=CNOT,iterations=len(r['history']),shots=r['paper_model_shots'],
            CNOT_applications=applications,construction_CPU_seconds=r['construction_CPU_seconds'],
            stop=r['stop']))
        all_history[f'{case}/{seed}']=dict(reference_Ha=ref,history=r['history'])
    assert max(checks.values())<1e-8,dict(checks)
    DEST.mkdir(exist_ok=True)
    with (DEST/'trials.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for case in protocol['inputs']:
        rr=[r for r in rows if r['case']==case];out=dict(case=case,n=len(rr));assert len(rr)==10
        for key in ('error_mHa','independent_error_mHa','input_error_mHa','actual_D','spin_square','CNOT','iterations','shots','construction_CPU_seconds'):
            a=np.array([r[key] for r in rr]);out[key]=dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),min=float(a.min()),max=float(a.max()))
        out['below_1mHa']=sum(r['error_mHa']<1 for r in rr);out['below_1p6mHa']=sum(r['error_mHa']<1.6 for r in rr)
        if case in ('H4_R1.0','H6_R1.0'):
            out['published_mean_shots']=1.26e6 if case.startswith('H4') else 2.25e8
            out['shot_ratio_to_published_mean']=out['shots']['mean']/out['published_mean_shots']
        summary.append(out)
    write(DEST/'summary.json',summary);write(DEST/'plot-data.json',all_history)
    audit=dict(status='PASSED',production_trials=len(rows),pilot_trials_excluded=3,contexts=contexts,
        all_operator_gradient_checks=gradient_checks,sampling_replays=sampling_calls,independent_CI_spaces=len(cache),
        max_errors=dict(checks),source_manifest_verified=True,physical_hashes_verified=True,
        all_stopped_by_paper_energy_change=True,actual_QPU_shots=0,
        caveat='Implementation/settings audit does not establish exact numerical agreement with unavailable author raw data or seeds')
    write(DEST/'audit.json',audit);print(json.dumps(dict(audit=audit,summary=summary)),flush=True)

if __name__=='__main__':main()
