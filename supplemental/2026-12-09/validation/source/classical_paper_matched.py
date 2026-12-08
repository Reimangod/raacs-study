"""Deterministic variational selection of spin-complete groups under both caps."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from itertools import combinations
import time
from paper_common_fixed_limits import (LIMITS,BASE as MATCH,SRC,CASES,SEEDS,METHODS, choose,load_json,load,
        Cache,physical_prob,np,of,eigh,write,digest,hashlib,Path,REPS)
from qualification import OUTPUT
from classical_controls import populations
from spin_budget import bundles
from paper_adapt_inputs import INPUTS

BASE=OUTPUT/'paper-inputs-classical-spin-groups-v1'

def classical(case,m,h,g,H):
    tick=time.process_time()
    # Enumerate the known number sector only. No coefficients or reference eigenvalues.
    sector=[x for x in range(1<<m['n_qubits']) if tuple(z.bit_count() for z in populations(x,m['norb']))==(m['nalpha'],m['nbeta'])]
    groups,hf=bundles(m,{x:1 for x in sector})
    keys=sorted(groups);codes={k:i for i,k in enumerate(keys)}
    spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
    bases=[];indices=[];order=[];dims=[];sizes=[]
    for key in keys:
        ids=groups[key]['ids']
        w,v=eigh(spin[ids][:,ids].toarray().real);u=v[:,abs(w)<1e-8]
        indices.append(np.arange(len(order),len(order)+u.shape[1]))
        order.extend([len(dims)]*u.shape[1]);dims.append(u.shape[1]);sizes.append(len(ids))
        bases.append((ids,u))
    full=np.zeros((len(order),len(order)))
    for i,(left,q) in enumerate(bases):
        for j,(right,r) in enumerate(bases[:i+1]):
            sub=q.T@H[left][:,right].toarray().real@r
            full[np.ix_(indices[i],indices[j])]=sub
            full[np.ix_(indices[j],indices[i])]=sub.T
    cache={};solver=Cache(m,h,g).solver
    def measure(group):
        key=tuple(sorted(group))
        if key not in cache:
            ids=np.concatenate([indices[i] for i in key])
            block=full[np.ix_(ids,ids)]
            cache[key]=float(eigh(block,subset_by_index=(0,0),eigvals_only=True,check_finite=False)[0])
        return cache[key]
    outcomes=[]
    first=codes[hf]
    for D,S in LIMITS:
        kept={first};stages=[];step_cpu=time.process_time()
        while True:
            old=measure(kept); candidates=[]
            current_D=sum(sizes[i] for i in kept);current_S=sum(dims[i] for i in kept)
            for j in range(len(keys)):
                if j in kept or current_D+sizes[j]>D or current_S+dims[j]>S:continue
                candidates.append((measure(kept|{j}),j))
            if not candidates:break
            value,chosen=min(candidates)
            if old-value<1e-10:break
            kept.add(chosen);stages.append(dict(chosen=chosen,energy_Ha=value,alternatives=len(candidates)))
        initial=measure(kept);swaps=[]
        for _ in range(25):
            old=measure(kept);candidates=[]
            for i in sorted(kept-{first}):
                rem=kept-{i}
                rd=sum(sizes[k] for k in rem);rs=sum(dims[k] for k in rem)
                for j in range(len(keys)):
                    if j in kept or rd+sizes[j]>D or rs+dims[j]>S:continue
                    candidates.append((measure(rem|{j}),i,j))
            if not candidates:break
            v,i,j=min(candidates)
            if old-v<1e-10:break
            kept=(kept-{i})|{j};swaps.append(dict(drop=i,add=j,energy_Ha=v,alternatives=len(candidates)))
        ids=sorted(x for i in kept for x in bases[i][0])
        sol=solver.solve(ids)
        assert len(ids)<=D and sol['singlet_dimension']==sum(dims[i] for i in kept)<=S
        assert abs(sol['energy_Ha']-measure(kept))<1e-9 and sol['full_S2_vector_norm']<1e-8
        outcomes.append(dict(D_cap=D,S_cap=S,greedy_Ha=initial,energy_Ha=sol['energy_Ha'],actual_D=len(ids),
            actual_singlets=sol['singlet_dimension'],selected_groups=sorted(kept),selected_ids=ids,greedy_stages=stages,swaps=swaps,
            selection_CPU_with_cache=time.process_time()-step_cpu))
    return dict(case=case,groups=keys,total_sector_size=len(sector),singlet_dimension=len(order),results=outcomes,
                cumulative_distinct_subspace_diagonalizations=len(cache),total_CPU_including_basis_and_checks=time.process_time()-tick)

def main():
    write(BASE/'protocol.json',dict(cases=CASES,limits=LIMITS,
          selection='Purely classical. Start with Hartree-Fock. Add the feasible complete spin group with lowest variational singlet energy. Stop at no decrease greater than 1e-10 Ha or exhausted budget. Try single group replacements, keeping HF and the same dimension ceilings, up to 25 improving replacements.',
          small_system_implementation='Enumerate all symmetry groups from the 400 determinants of the number sector. Precompute a singlet Hamiltonian representation for named submatrix access; never use the full-sector eigenstate to propose configurations. Timings include large intermediates, no matched classical-time claim.',
          comparator='Replay the same 800 finite readouts of 40 quantum circuits at 2M CNOT, 4 absolute CI ceilings. Compare each method to this deterministic control. Exploratory.',
          software_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    pools=load_json(MATCH/'analysis.json')
    counts={(r['case'],r['seed'],r['method']):r['final_shots'] for r in pools['rows'] if r['CNOT_cap']==2000000}
    previous=load_json(MATCH/'fixed-limits/analysis.json')['groups']
    outputs=[]
    for case in CASES:
        m,h,g,H=load(case);control=classical(case,m,h,g,H)
        write(BASE/f'{case}-classical.json',control)
        ref=load_json(INPUTS/case/'qualification.json')['reference_energy_Ha']
        cache=Cache(m,h,g).solver;lookup={};averages={}
        for method in METHODS:
            for seed in SEEDS:
                p=physical_prob(m,method,load_json(SRC/'runs'/case/str(seed)/method/'trace.json'))
                values={lim:[] for lim in LIMITS}
                for rep in range(REPS):
                    rs=int(digest(['matched-paper-cnot-v1',case,seed,method,2000000,rep])[:16],16)
                    v=np.random.default_rng(rs).multinomial(counts[case,seed,method],p)
                    hist={int(x):int(v[x]) for x in np.flatnonzero(v)}
                    for D,S in LIMITS:
                        ids,dim=choose(m,hist,D,S);key=tuple(ids)
                        if key not in lookup:
                            sol=cache.solve(ids);assert sol['singlet_dimension']==dim
                            lookup[key]=sol['energy_Ha']
                        values[D,S].append(1000*(lookup[key]-ref))
                for lim,vs in values.items():averages[seed,method,lim]=np.mean(vs)
        for ctl in control['results']:
            D,S=lim=ctl['D_cap'],ctl['S_cap']
            mean={meth:np.mean([averages[seed,meth,lim] for seed in SEEDS]) for meth in METHODS}
            old=next(x for x in previous if x['case']==case and x['D_cap']==D)
            assert abs(mean['RAACS']-mean['ADAPT']-old['mean_mHa'])<1e-7
            outputs.append(dict(case=case,D_cap=D,S_cap=S,mean_quantum_errors_mHa=mean,
                classical_error_mHa=1000*(ctl['energy_Ha']-ref),classical_greedy_error_mHa=1000*(ctl['greedy_Ha']-ref),
                classical_actual_D=ctl['actual_D'],classical_actual_S=ctl['actual_singlets']))
    write(BASE/'analysis.json',dict(rows=outputs,actual_QPU_shots=0,new_quantum_constructions=0))
if __name__=='__main__':main()
