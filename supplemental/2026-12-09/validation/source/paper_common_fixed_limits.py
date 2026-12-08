"""Check the same circuits at absolute CI and logical CNOT ceilings."""
import math
from scipy.optimize import milp,Bounds,LinearConstraint
from paper_comparison_resources import (BASE, SRC, CASES, SEEDS, METHODS, choose, load_json,
       REPS,np,load,of,eigh,write,digest,physical_prob,Cache,bundles,hashlib,Path)

LIMITS=((16,8),(32,16),(64,32),(128,64))
def validate_packing(m,hist,D,S,ids):
    groups,hf=bundles(m,hist);values=[];sizes=[];dims=[]
    chosen=set(ids);freq=0
    keys=sorted(groups)
    for key in keys:
        row=groups[key];n=(key[0]^key[1]).bit_count();size=len(row['ids'])
        sizes.append(size);dims.append(size-(math.comb(n,n//2-1) if n else 0))
        values.append(row['score'])
        if set(row['ids']).issubset(chosen):freq+=row['score']
    lo=np.zeros(len(keys));lo[keys.index(hf)]=1
    result=milp(-np.array(values),integrality=np.ones(len(keys)),bounds=Bounds(lo,np.ones(len(keys))),
            constraints=LinearConstraint([sizes,dims],[0,0],[D,S]),options={'mip_rel_gap':0})
    assert result.success and abs(freq+result.fun)<1e-5
def main():
    meta=load_json(BASE/'analysis.json')
    runs={(r['case'],r['seed'],r['method']):r for r in meta['rows'] if r['CNOT_cap']==2000000}
    old={(r['case'],r['seed'],r['method'],r['repeat']):r for r in meta['conditional_trials'] if r['cap']==2000000}
    out=BASE/'fixed-limits';write(out/'protocol.json',dict(limits=LIMITS,CNOT_cap=2000000,
        same_readouts='Reuse every previously registered readout at 2M, replay exact RNG; fixed resource ceilings independent of any individual pair. Prechosen power-of-two grid after seeing first endpoint.',
        reference='Ten source constructions per arm per system; exploratory simultaneous eight-comparison bootstrap intervals.',
        program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    results=[];checks=0;rr=np.random.default_rng(122242)
    for case in CASES:
        m,h,g,H=load(case)
        spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
        saved={}
        def energy(ids,dimension):
            key=tuple(ids)
            if key not in saved:
                w,q=eigh(spin[ids][:,ids].toarray().real);u=q[:,abs(w)<1e-8]
                assert u.shape[1]==dimension
                saved[key]=float(eigh(u.T@H[ids][:,ids].toarray().real@u,subset_by_index=(0,0),eigvals_only=True)[0])
            return saved[key]
        bins={}
        for seed in SEEDS:
            for method in METHODS:
                source=runs[case,seed,method]
                trace=load_json(SRC/'runs'/case/str(seed)/method/'trace.json')
                p=physical_prob(m,method,trace)
                samples={limits:[] for limits in LIMITS}
                for j in range(REPS):
                    rs=int(digest(['matched-paper-cnot-v1',case,seed,method,2000000,j])[:16],16)
                    counts=np.random.default_rng(rs).multinomial(source['final_shots'],p)
                    hist={int(x):int(counts[x]) for x in np.flatnonzero(counts)}
                    ids,dim=choose(m,hist,source['common_D'],source['common_singlets'])
                    assert abs(energy(ids,dim)-old[case,seed,method,j]['energy_Ha'])<1e-9
                    if j==0:
                        validate_packing(m,hist,source['common_D'],source['common_singlets'],ids);checks+=1
                    for D,S in LIMITS:
                        ids,dim=choose(m,hist,D,S)
                        if j==0:
                            validate_packing(m,hist,D,S,ids);checks+=1
                        samples[D,S].append(energy(ids,dim))
                for limits,values in samples.items():bins[seed,method,limits]=float(np.mean(values))
        for lim in LIMITS:
            y=np.array([1000*(bins[seed,'RAACS',lim]-bins[seed,'ADAPT',lim]) for seed in SEEDS])
            bounds=np.quantile(rr.choice(y,(100000,len(y))).mean(axis=1),[.025/8,1-.025/8])
            results.append(dict(case=case,D_cap=lim[0],singlet_cap=lim[1],differences_mHa=y,mean_mHa=y.mean(),simultaneous95_mHa=bounds))
    write(out/'analysis.json',dict(groups=results,mixed_integer_optimizer_checks=checks,reused_readouts=800,new_readouts=0,actual_QPU_shots=0))
if __name__=='__main__':main()
