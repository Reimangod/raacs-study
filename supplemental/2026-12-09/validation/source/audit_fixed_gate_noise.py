"""Replay all fixed-candidate noise readouts and cross-check distinct CI spaces."""
import hashlib,json
import numpy as np
from fixed_gate_noise import DIR,Independent,Solver,select,write
model=Independent("H6_R2.2")
m=model.m
solver=Solver(m,model.h,model.g)
sector=np.array([i in model.index for i in range(1<<m["n_qubits"])])
summary=json.loads((DIR/"summary.json").read_text());records={};cache={};errors=[];spectra={}
for s in summary["groups"]:
    top,idx,p=s["topology"],s["operator"],s["p"]
    path=DIR/f"{top}-{idx}-{p}.json"
    group=json.loads(path.read_text())
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as z:prob=z["probabilities"]
    assert abs(prob[sector].sum()-s["valid_mass"])<1e-12
    records[top,idx,p]=[]
    if p==0:spectra[top,idx]=prob.copy()
    for k,row in enumerate(group["trials"]):
        seed=int.from_bytes(hashlib.sha256(str(("gate-noise-1",top,idx,p,k)).encode()).digest()[:8],"big")
        assert seed==row["seed"]
        hits=np.random.default_rng(seed).multinomial(95872,prob)
        assert hits.sum()==95872 and hits[sector].sum()==row["accepted"]
        ids,_=select(m,{int(x):int(hits[x]) for x in np.flatnonzero((hits>0)&sector)},128)
        key=tuple(ids)
        if key not in cache:cache[key]=solver.solve(ids)["energy_Ha"]
        errors.append(abs(cache[key]-row["energy_Ha"]))
        records[top,idx,p].append(row["energy_Ha"])
assert max(errors)<1e-9 and len(errors)==1200
rows=[];rng=np.random.default_rng(121031)
for top in ("all-to-all","line"):
    for p in (0,.001,.01):
        short=np.array(records[top,481,p]);long=np.array(records[top,323,p])
        boot=(rng.choice(short,(10000,100)).mean(1)-rng.choice(long,(10000,100)).mean(1))*1000
        rows.append(dict(topology=top,p=p,short_minus_long_mHa=float((short.mean()-long.mean())*1000),
                         conditional_unadjusted95_mHa=np.quantile(boot,[.025,.975]).tolist()))
parity=max(float(max(abs(spectra["line",idx]-spectra["all-to-all",idx]))) for idx in (481,323))
assert parity<1e-10
write(DIR/"audit.json",dict(status="PASSED",replayed_readouts=1200,shots=1200*95872,unique_spaces=len(cache),
    max_independent_energy_error_Ha=max(errors),zero_noise_topology_probability_difference=parity,contrasts=rows))
print(rows,flush=True)
