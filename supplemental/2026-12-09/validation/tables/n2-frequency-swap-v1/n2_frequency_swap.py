"""One-spin-string replacements around the ideal frequency-selected stretched N2 space."""
from large_fixed_bank_energy import OUTPUT, PHYSICAL,Solver,solve_space,populations,np,json,write
case="N2-32-R2p4-P2"
directory=OUTPUT/"n2-frequency-swap-v1";directory.mkdir(exist_ok=True)
write(directory/"protocol.json",dict(case=case,R=32,protected="HF string",candidate_set="all single substitutions from 35 available strings, plus all35",purpose="post hoc best achievable single swap from the exact-probability frequency selection; exhaustive CI evaluations are extra classical work"))
data=json.loads((OUTPUT/"large-fixed-bank-v2"/(case+".json")).read_text())
energy=json.loads((OUTPUT/"large-fixed-bank-energy-v1"/(case+".json")).read_text())
meta=json.loads((PHYSICAL/case/"problem.json").read_text())
with np.load(PHYSICAL/case/"integrals.npz") as z:h,g=z["h1"],z["eri"]
solver=Solver(meta,h,g);chosen=set(energy["summary"]["ideal_strings"]);pool=set();hf=(1<<meta["nalpha"])-1
for x in data["probability_ids"]:pool.update(populations(x,meta["norb"]))
pool.add(hf)
assert hf in chosen and len(chosen)==32 and len(pool)==35
rows=[];original=energy["summary"]["ideal_energy_Ha"]
for drop in sorted(chosen-{hf}):
    for add in sorted(pool-chosen):
        sol=solve_space(solver,meta,h,g,list((chosen-{drop})|{add}))
        rows.append(dict(drop=drop,add=add,energy_Ha=sol["singlet_energy_Ha"],independent_error_Ha=sol["max_PySCF_H_action_discrepancy_Ha"]))
all35=solve_space(solver,meta,h,g,list(pool));minimum=min(rows,key=lambda r:r["energy_Ha"])
assert len(rows)==93 and all(all35["singlet_energy_Ha"]<=r["energy_Ha"]+1e-8 for r in rows)
write(directory/"result.json",dict(n_single_replacements=len(rows),rows=rows,best=minimum,ideal_frequency_Ha=original,
    full35=all35,improving=sum(r["energy_Ha"]<original-1e-8 for r in rows),
    best_same_dimension_gain_mHa=(original-minimum["energy_Ha"])*1000,
    extra_gain_full35_over_best32_mHa=(minimum["energy_Ha"]-all35["singlet_energy_Ha"])*1000,actual_QPU_shots=0))
print(minimum,all35["singlet_energy_Ha"],original)
