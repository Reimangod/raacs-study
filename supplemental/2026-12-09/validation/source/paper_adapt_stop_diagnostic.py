"""Exploratory, fixed-ten-step continuation of every paper-stopped trajectory.

All 70 source trials retained. Frozen-state resampling control uses the same
number of draws, with a separate random stream. No FCI information in selection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,time
import numpy as np
import openfermion as of
from qualification import ROOT,write,digest
from paper_adapt_inputs import load
from paper_adapt_reproduction import DEST,choose,solve,valid_sector
from adapt_math import NamedHamiltonian,paper_pool,gradient_data,standard_angle,update_state

def main():
    out=DEST/'stop-diagnostic';out.mkdir(exist_ok=True)
    if (out/'terminal.json').exists():raise RuntimeError('Already terminal')
    protocol=json.loads((DEST/'protocol.json').read_text());jobs=protocol['jobs'];files=[]
    for name in ('paper_adapt_stop_diagnostic.py','paper_adapt_reproduction.py','paper_adapt_inputs.py','adapt_math.py','qualification.py'):
        data=(ROOT/name).read_bytes();target=out/'software'/name;target.parent.mkdir(exist_ok=True)
        if target.exists() and target.read_bytes()!=data:raise RuntimeError('Source drift')
        target.write_bytes(data);files.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()))
    spec=dict(jobs=jobs,additional_updates=10,shots_per_update='original Ns',fixed_state_control='10 independent draws of original final circuit, same Ns',
        primary='energy after exactly 10 extra updates minus energy of the 10th frozen-state readout',
        other_endpoints='original stopped energy; first/last support equality; gradient at stop',
        stop='fixed10 updates, no energy convergence or FCI threshold stopping',
        reference_information_used=False,actual_QPU_shots=0,
        interpretation='exploratory post-reproduction diagnostic; not original ADAPT-QSCI, not a budget-matched RAACS comparison',
        sources=files)
    write(out/'protocol.json',spec);results=[];start=time.time()
    for job in jobs:
        case,seed=job['case'],job['seed'];folder=out/'runs'/case/str(seed)
        if (folder/'result.json').exists():raise RuntimeError('Existing partial run requires reconciliation')
        original_folder=DEST/'production'/case/str(seed);original=json.loads((original_folder/'result.json').read_text())
        m,h,g,H=load(case);backend=NamedHamiltonian(H);n=m['n_qubits'];valid=valid_sector(m);pool=paper_pool(n)
        S=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=n).tocsr()
        with np.load(original_folder/'sampling.npz') as a:state=a['final_state'].copy()
        fixed_state=state.copy();fixed_probability=abs(fixed_state)**2;fixed_probability/=fixed_probability.sum()
        Ns=original['config']['Ns'];R=original['config']['R'];ci=original['paper_reported_final']
        seeds=[int(digest(['paper-stop10-v1',case,seed,kind])[:16],16) for kind in ('continue','fixed')]
        rng=np.random.default_rng(seeds[0]);frng=np.random.default_rng(seeds[1])
        history=[];counts_rows=[];control_rows=[];probs=[];rotations=[];CNOT=original['final_paper_CNOT'];apps=0;cpu=time.process_time()
        for step in range(1,11):
            ids=ci['ids'];E,c,_=solve(backend,ids,S)
            gradients=[v['C'] for v in gradient_data(backend,ids,c,pool)];j=max(range(len(pool)),key=lambda i:abs(gradients[i]))
            op=pool[j];ii,vv=op.act(ids,c);B=backend.expectation(ii,vv);theta,surrogate=standard_angle(E,B,gradients[j])
            state=update_state(state,op,theta);rotations.append([op.label,theta]);CNOT+=2*(sum(p!='I' for p in op.label)-1)
            probability=abs(state)**2;probability/=probability.sum();counts=rng.multinomial(Ns,probability);fixed=frng.multinomial(Ns,fixed_probability)
            newids=choose(counts,valid,R,Ns);_,_,newci=solve(backend,newids,S)
            fixedids=choose(fixed,valid,R,Ns);_,_,fixedci=solve(backend,fixedids,S)
            history.append(dict(step=step,CI_before=ci,gradients=gradients,selected_index=j,label=op.label,theta=theta,
                angle_objective_Ha=surrogate,CNOT=CNOT,CI=newci,fixed_CI=fixedci))
            ci=newci;counts_rows.append(counts);control_rows.append(fixed);probs.append(probability);apps+=Ns*CNOT
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'sampling.npz',counts=counts_rows,fixed_counts=control_rows,probabilities=probs,final_state=state)
        r=dict(case=case,seed=seed,status='COMPLETED',source_sha256=hashlib.sha256((original_folder/'result.json').read_bytes()).hexdigest(),
            history=history,rotations=rotations,final=ci,fixed_final=history[-1]['fixed_CI'],
            original_final=original['paper_reported_final'],original_last_two_sets_identical=(set(original['history'][-1]['CI']['ids'])==set(original['history'][-2]['CI']['ids'])),
            max_gradient_at_original_stop=max(abs(x) for x in history[0]['gradients']),
            continuation_extra_model_shots=10*Ns,fixed_control_extra_model_shots=10*Ns,actual_QPU_shots=0,
            continuation_extra_CNOT_applications=apps,fixed_control_extra_CNOT_applications=10*Ns*original['final_paper_CNOT'],
            random_seeds=seeds,CPU_seconds=time.process_time()-cpu,
            sampling_sha256=hashlib.sha256((folder/'sampling.npz').read_bytes()).hexdigest())
        write(folder/'result.json',r);results.append(dict(case=case,seed=seed,status='COMPLETED'))
        if len(results)%7==0:print(json.dumps(dict(completed=len(results),total=len(jobs))),flush=True)
    write(out/'terminal.json',dict(total=len(results),results=results,wall_seconds=time.time()-start))

if __name__=='__main__':main()
