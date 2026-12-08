"""Post-construction, paired common singlet, determinant and logical CNOT ceilings."""
import math
from collections import defaultdict
import json
from pathlib import Path
from paired_methods_paper_inputs import (
 BASE as SRC, CASES, METHODS, SEEDS, BUDGET, INPUTS, load, Cache, sample, update_state,
 np, of, eigh, write, digest, hashlib, evolve
)
from spin_budget import bundles
from adapt_math import Pauli
from qualification import OUTPUT

BASE=OUTPUT/'paper-inputs-common-resources-v1'
CAPS=(2000000,4000000)
REPS=20

def load_json(path):
    return json.loads(path.read_text())

def choose(m,counts,d_cap,s_cap):
    groups,hf=bundles(m,counts)
    init=groups[hf]
    dp={(1,1):(init['score'],(hf,))}
    for key,group in sorted(groups.items()):
        if key==hf:continue
        n=(key[0]^key[1]).bit_count()
        d=len(group['ids'])
        assert d==math.comb(n,n//2)
        s=d-(math.comb(n,n//2-1) if n else 0)
        for (cost,spin),(weight,keys) in list(dp.items()):
            next_cost=(cost+d,spin+s)
            if next_cost[0]>d_cap or next_cost[1]>s_cap:continue
            value=(weight+group['score'],keys+(key,))
            current=dp.get(next_cost)
            if current is None or value[0]>current[0] or (value[0]==current[0] and value[1]<current[1]):
                dp[next_cost]=value
    (D,S),(_,keys)=min(dp.items(),key=lambda z:(-z[1][0],z[0][0],z[0][1],z[1][1]))
    return sorted(x for k in keys for x in groups[k]['ids']),S

def physical_prob(m,method,trace):
    if method=='ADAPT':
        state=np.zeros(1<<m['n_qubits'],complex);state[m['hf_id']]=1
        for label,theta in trace['rotations']:
            state=update_state(state,Pauli(label),theta)
        p=abs(state)**2
    else:
        state={m['hf_id']:1.+0j}
        for action in trace['final_actions']:
            state=evolve(state,action,m['n_qubits'])
        p=np.zeros(1<<m['n_qubits'])
        for x,amplitude in state.items():p[x]=abs(amplitude)**2
    assert abs(p.sum()-1)<1e-10
    return p/p.sum()

def main():
    write(BASE/'protocol.json',dict(source='All 40 fixed head-to-head circuits; post hoc after initial two-method comparison. Ten original seed-label pairs per molecule, independently constructed arms.',
          conditions=['recorded counts, common D and singlet dimension',*CAPS],repetitions=REPS,
          bounds='For each original seed pair use smaller observed final determinant and smaller singlet dimensions across both methods. Under these fixed shared ceilings maximize total observed count in complete spin groups, HF compulsory. Report realized dimensions also.',
          resources='For the two new readouts also cap total CNOT applications including the cost already paid at construction. Retain 100000 total attempted shot ceiling. Same compiled circuits, no retuning. No timing or hardware noise claim.',
          analysis='RAACS minus ADAPT. Average resamplings inside each circuit before paired bootstrap across 10 source pairs; three contrasts per molecule, report Bonferroni simultaneous six-comparison bootstrap intervals as exploratory.',
          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    costs={(x['case'],x['seed'],x['method']):x for x in load_json(SRC/'resource-audit.json')['rows']}
    rows=[];draws=[];groups=[];rng=np.random.default_rng(1222410)
    for case in CASES:
        m,h,g,H=load(case);engine=Cache(m,h,g);cache={}
        spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
        def score(hist,D,S):
            ids,dim=choose(m,hist,D,S);key=tuple(ids)
            if key not in cache:
                sol=engine.solver.solve(ids)
                vals,v=eigh(spin[ids][:,ids].toarray().real)
                u=v[:,abs(vals)<1e-8]
                E=float(eigh(u.T@H[ids][:,ids].toarray().real@u,subset_by_index=(0,0),eigvals_only=True)[0])
                assert u.shape[1]==dim==sol['singlet_dimension'] and abs(E-sol['energy_Ha'])<1e-9
                cache[key]=(E,len(ids),dim)
            return cache[key]
        for seed in SEEDS:
            inputs={method:load_json(SRC/'runs'/case/str(seed)/method/'result.json') for method in METHODS}
            D=min(len(x['ids']) for x in inputs.values());S=min(x['singlet_dimension'] for x in inputs.values())
            for method,record in inputs.items():
                cost=costs[case,seed,method]
                cnot=cost['final_CNOT']
                pilot_cnot=cost['all_CNOT_applications']-cnot*record['final_shots']
                assert pilot_cnot>=0
                trace=load_json(SRC/'runs'/case/str(seed)/method/'trace.json')
                p=physical_prob(m,method,trace)
                for cap in (None,*CAPS):
                    samples=[]
                    if cap is None:
                        shots=record['final_shots']
                        samples.append(score(record['counts'],D,S))
                    else:
                        assert cnot>0 and cap>pilot_cnot
                        shots=min((cap-pilot_cnot)//cnot,record['final_shots'])
                        assert pilot_cnot+cnot*shots<=cap and record['pilot_shots']+shots<=BUDGET
                        for j in range(REPS):
                            rs=int(digest(['matched-paper-cnot-v1',case,seed,method,cap,j])[:16],16)
                            counts=np.random.default_rng(rs).multinomial(shots,p)
                            hist={int(x):int(counts[x]) for x in np.flatnonzero(counts)}
                            sample_result=score(hist,D,S);samples.append(sample_result)
                            draws.append(dict(case=case,seed=seed,method=method,cap=cap,repeat=j,rng=str(rs),energy_Ha=sample_result[0],actual_D=sample_result[1],actual_singlets=sample_result[2]))
                    arr=np.array(samples)
                    rows.append(dict(case=case,seed=seed,method=method,CNOT_cap=cap,common_D=D,common_singlets=S,
                            final_shots=shots,pilot_CNOT=pilot_cnot,total_CNOT=pilot_cnot+cnot*shots,
                            energy_Ha=arr[:,0].mean(),actual_D=arr[:,1].mean(),actual_singlets=arr[:,2].mean()))
        for cap in (None,*CAPS):
            lookup={(x['seed'],x['method']):x for x in rows if x['case']==case and x['CNOT_cap']==cap}
            dy=np.array([1000*(lookup[seed,'RAACS']['energy_Ha']-lookup[seed,'ADAPT']['energy_Ha']) for seed in SEEDS])
            bs=rng.choice(dy,(100000,len(dy))).mean(axis=1)
            groups.append(dict(case=case,CNOT_cap=cap,paired_difference_mHa=dy,mean_mHa=dy.mean(),unadjusted95_mHa=np.quantile(bs,[.025,.975]),
                        simultaneous95_mHa=np.quantile(bs,[.025/6,1-.025/6]),
                        mean_resources={method:{k:np.mean([lookup[seed,method][k] for seed in SEEDS]) for k in ('actual_D','actual_singlets','final_shots','total_CNOT')} for method in METHODS}))
    write(BASE/'analysis.json',dict(rows=rows,groups=groups,conditional_trials=draws,source_circuits=40,
        fresh_conditional_readouts=len(draws),actual_QPU_shots=0))
if __name__=='__main__':main()
