"""Physical variational energies of the archived fixed-bank sampling experiment."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import json,hashlib,math
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
from qualification import OUTPUT, ORIGINAL,write
from classical_controls import Solver,product_ids,populations
from paperstudy.ci import interleaved_to_blocked
from benchmark.integral_hamiltonian import IntegralHamiltonian
from pyscf.fci import selected_ci,direct_spin1
DIR=OUTPUT/"large-fixed-bank-energy-v1"
PHYSICAL=ORIGINAL/"outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1/data/physical"
CASES=("N2-32-R1p2-P2","N2-32-R2p4-P2","FE2S2-40-P2")

def ordered_map(ids,strings,n):
    lookup={v:i for i,v in enumerate(strings)}
    positions=[];signs=[]
    for x in ids:
        a,b=populations(x,n)
        positions.append(lookup[a]*len(strings)+lookup[b])
        # Move all beta creation operators past higher-orbital alpha creators.
        swaps=sum((b&((1<<j)-1)).bit_count() for j in range(n) if a>>j&1)
        signs.append((-1)**swaps)
    return np.array(positions),np.array(signs)

def solve_space(solver,meta,h,g,strings):
    strings=sorted(strings);n=meta["norb"];r=len(strings)
    solution=solver.solve(product_ids(strings,n))
    ids=solution["ids"];H=solver.backend.matrix(ids,ids)
    assert np.max(abs(H-H.T))<1e-9
    e,v=eigh(H,subset_by_index=[0,0])
    positions,signs=ordered_map(ids,strings,n)
    ne=(meta["nalpha"],meta["nbeta"])
    sc=selected_ci.SelectedCI()
    absorbed=direct_spin1.absorb_h1e(h,g,n,ne,.5)
    rng=np.random.default_rng(422);probe=rng.normal(size=len(ids));probe/=np.linalg.norm(probe)
    discrepancies=[]
    for c in (v[:,0],solution["coefficients"],probe):
        blocked=np.zeros(len(ids));blocked[positions]=signs*c
        ss=np.array(strings,dtype=np.int64)
        vec=selected_ci._as_SCIvector(blocked.reshape(r,r),(ss,ss))
        hvec=np.asarray(sc.contract_2e(absorbed,vec,n,ne)).ravel()+meta["core_energy"]*blocked
        discrepancies.append(float(np.max(abs(hvec[positions]*signs-H@c))))
    assert max(discrepancies)<1e-8
    assert solution["energy_Ha"]>=float(e[0])-1e-9
    return dict(strings=strings,actual_D=len(ids),singlet_dimension=solution["singlet_dimension"],
        singlet_energy_Ha=solution["energy_Ha"],unrestricted_Ms0_energy_Ha=float(e[0]),
        full_S2_action_norm=solution["full_S2_vector_norm"],projected_residual=solution["reduced_residual_norm"],
        max_PySCF_H_action_discrepancy_Ha=max(discrepancies))

def main():
    DIR.mkdir(exist_ok=True)
    write(DIR/"protocol.json",dict(cases=CASES,base="large-fixed-bank-v2",reused_seed=74001,
        shots=[1000,10000,100000,1000000],existing_repetitions_per_shot_count=30,
        primary="Physical singlet ground energy in Cartesian product of at most32 common strings. Same spin sector at each shot count.",
        secondary="Lowest eigenvalue at Ms=0; random-vector and both eigenvector Hamiltonian actions independently checked with PySCF.",
        exact_selection="Rank summed alpha+beta marginal probabilities, force HF, sort ties to 1e-14 in marginal probability by ID, choose at most32 strings.",
        reference="Fixed-circuit ideal distribution at identical cap; not full-space ground-state energies."))
    summaries=[]
    for case in CASES:
        physical=PHYSICAL/case
        meta=json.loads((physical/"problem.json").read_text())
        data=json.loads((OUTPUT/"large-fixed-bank-v2"/(case+".json")).read_text())
        assert data["problem_id"]==meta["problem_id"]
        with np.load(physical/"integrals.npz",allow_pickle=False) as z:h,g=z["h1"],z["eri"]
        for name,array in (("h1",h),("eri",g)):
            assert hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()==meta["physical_arrays_sha256"][name]
        solver=Solver(meta,h,g)
        assert abs(solver.backend.matrix([meta["hf_id"]],[meta["hf_id"]])[0,0]-meta["hf_energy_Ha"])<1e-8
        n=meta["norb"];hf=(1<<meta["nalpha"])-1;freq=defaultdict(float)
        for x,w in zip(data["probability_ids"],np.mean(data["probabilities_by_member"],axis=0)):
            a,b=populations(x,n);freq[a]+=w;freq[b]+=w
        ranked=sorted((x for x in freq if x!=hf),key=lambda x:(-round(freq[x],14),x))
        ideal=tuple(sorted([hf]+ranked[:31]))
        raw=data["repetitions"]
        samples={tuple(sorted(row["selected_spin_strings"])) for row in raw}|{ideal}
        spaces={key:solve_space(solver,meta,h,g,key) for key in sorted(samples)}
        base=spaces[ideal]["singlet_energy_Ha"]
        rows=[];summary=[]
        for row in raw:
            key=tuple(sorted(row["selected_spin_strings"]));s=spaces[key]
            rows.append(dict(seed=row["seed"],shots=row["shots"],strings=key,energy_Ha=s["singlet_energy_Ha"],
                dimension=s["actual_D"],delta_from_ideal_mHa=(s["singlet_energy_Ha"]-base)*1000))
        for shots in (1000,10000,100000,1000000):
            subset=[r for r in rows if r["shots"]==shots];assert len(subset)==30
            e=np.array([r["energy_Ha"] for r in subset])
            summary.append(dict(shots=shots,mean_Ha=float(e.mean()),sd_mHa=float(e.std(ddof=1)*1000),
                mean_minus_ideal_mHa=float((e.mean()-base)*1000),same_as_ideal=sum(tuple(r["strings"])==ideal for r in subset)))
        case_summary=dict(case=case,ideal_strings=ideal,ideal_energy_Ha=base,unique_spaces=len(spaces),
            max_independent_Ha=max(s["max_PySCF_H_action_discrepancy_Ha"] for s in spaces.values()),
            max_S2_norm=max(s["full_S2_action_norm"] for s in spaces.values()),by_shots=summary)
        write(DIR/(case+".json"),dict(summary=case_summary,spaces=list(spaces.values()),rows=rows,
            source_measurements_sha256=hashlib.sha256((OUTPUT/"large-fixed-bank-v2"/(case+".json")).read_bytes()).hexdigest()))
        summaries.append(case_summary);print(case_summary,flush=True)
    write(DIR/"summary.json",dict(cases=summaries,readouts=360,new_shots=0,new_constructions=0))
if __name__=="__main__":main()
