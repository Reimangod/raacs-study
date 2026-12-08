"""Classical one-step EN and HCI-inspired controls at matching product dimensions."""
import itertools,time
from collections import defaultdict
from large_fixed_bank_energy import OUTPUT,PHYSICAL,CASES,solve_space,Solver,np,json,write,populations
from paperstudy.ci import blocked_to_interleaved
from benchmark.integral_hamiltonian import _diagonal
dir_=OUTPUT/"large-classical-hf-v1";dir_.mkdir(exist_ok=True)
write(dir_/"protocol.json",dict(cases=CASES,initial="HF only, complete same-(Nalpha,Nbeta) single/double determinant neighborhood",
    rules=["sum external EN energy importances for each spin string, counting each spin occurrence","max absolute determinant coupling for each string"],
    denominator_floor_Ha=.0001,R="same as fixed-bank exact frequency space",protect_HF=True,
    primary="strict singlet energy, same integral arrays and constant, physically available spin sector, no FCI access",
    incomplete_comparator="One-shot classical control, no iterations or perturbative correction; not full optimized HCI. Wall time and intermediate work not matched."))
all_cases=[]
for case in CASES:
    begin=time.perf_counter();m=json.loads((PHYSICAL/case/"problem.json").read_text())
    with np.load(PHYSICAL/case/"integrals.npz") as z:h,g=z["h1"],z["eri"]
    baseline=json.loads((OUTPUT/"large-fixed-bank-energy-v1"/(case+".json")).read_text())["summary"]
    n=m["norb"];a=m["nalpha"];b=m["nbeta"];assert a==b
    hf=(1<<a)-1;occ=range(a);virt=range(a,n)
    def excite(rank):
        return [hf^sum(1<<i for i in rem+add) for rem in itertools.combinations(occ,rank) for add in itertools.combinations(virt,rank)]
    singles=excite(1);doubles=excite(2)
    pairs=[(s,hf) for s in singles+doubles]+[(hf,s) for s in singles+doubles]+list(itertools.product(singles,repeat=2))
    ids=[blocked_to_interleaved(x|(y<<n),n) for x,y in pairs]
    assert len(set(ids))==len(ids) and not m["hf_id"] in ids
    solver=Solver(m,h,g);H=solver.backend
    couplings=H.matrix(ids,[m["hf_id"]]).ravel()
    hf_energy=H.matrix([m["hf_id"]],[m["hf_id"]])[0,0]
    assert abs(hf_energy-m["hf_energy_Ha"])<1e-8
    diag=np.array([_diagonal(np.uint64(x),2*n,H.h1,H.eri,H.core) for x in ids])
    en=couplings**2/np.maximum(1e-4,abs(diag-hf_energy))
    score={key:defaultdict(float) for key in ["EN_sum","coupling_max"]}
    for (sa,sb),w,c in zip(pairs,en,abs(couplings)):
        for s in (sa,sb):
            if s==hf:continue
            score["EN_sum"][s]+=w
            score["coupling_max"][s]=max(score["coupling_max"][s],c)
    R=len(baseline["ideal_strings"])
    controls=[]
    for rule,weight in score.items():
        selected=sorted([hf]+sorted(weight,key=lambda s:(-weight[s],s))[:R-1])
        assert len(selected)==R
        solution=solve_space(solver,m,h,g,selected)
        controls.append(dict(rule=rule,solution=solution,shared_strings=len(set(selected)&set(baseline["ideal_strings"])),
            classical_minus_circuit_mHa=1000*(solution["singlet_energy_Ha"]-baseline["ideal_energy_Ha"])))
    result=dict(case=case,HF_energy_Ha=hf_energy,external_determinants=len(ids),distinct_ranked_strings=len(score["EN_sum"]),
        R=R,controls=controls,circuit_frequency_Ha=baseline["ideal_energy_Ha"],total_seconds=time.perf_counter()-begin)
    write(dir_/(case+".json"),result);all_cases.append(result)
    print(case,[(c["rule"],c["classical_minus_circuit_mHa"]) for c in controls],flush=True)
write(dir_/"summary.json",dict(cases=all_cases,actual_QPU_shots=0))
