"""Construct four independently seeded RAACS banks on the published N2 integrals."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import ffsim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'validation'/'source'))
from qualification import digest, write, OUTPUT
from benchmark.integral_hamiltonian import IntegralHamiltonian

SEEDS = (5201, 5202, 5203, 5204)
BUILD_ROOT = OUTPUT/'n2-52-ibm-construction'
WORKSPACE = HERE/'workspace'

def molecule():
    data = ffsim.MolecularData.from_json(WORKSPACE/'molecule.json.xz', compression='lzma')
    assert (data.norb, data.nelec)==(26,(5,5))
    hf_id = sum(1<<(51-q) for q in range(10))
    h, g = data.hamiltonian.one_body_tensor, data.hamiltonian.two_body_tensor
    m = dict(case='N2-cc-pVDZ-10e26o-1.2', n_qubits=52, norb=26, nalpha=5, nbeta=5, hf_id=hf_id,
             core_energy=float(data.core_energy), hf_energy_Ha=float(data.hf_energy),
             problem_id=digest([h,g,data.core_energy]))
    test = IntegralHamiltonian(h,g,m['core_energy']).matrix([hf_id],[hf_id])[0,0]
    assert abs(test-data.hf_energy)<1e-9, (test, data.hf_energy)
    return m,h,g,data

def bank(seed):
    from frontierloop import io as native_io
    from frontierloop.spin_beam import SpinBeamEngine
    from frontierloop.journal import Journal
    from paperstudy.sparse_raacs import evolve

    native_io.ROOT = OUTPUT
    meta,h,g,_ = molecule()
    out = BUILD_ROOT/str(seed)
    file = WORKSPACE/f'bank-{seed}.json'
    if file.exists():
        return
    start = time.process_time()
    budget = 100000
    journal = Journal(meta,out,digest(['N2-published-input-B4',seed,meta['problem_id']]),budget,ledger_path=out/'ledger.sqlite')
    try:
        engine = SpinBeamEngine(meta,h,g,journal,out,budget,120)
        result = engine.run()
        members=[]
        for row in result.pop('final_members'):
            member=row['member']
            state={meta['hf_id']:1.+0j}
            for action in member['actions']:
                state=evolve(state,action,52)
            assert abs(sum(abs(v)**2 for v in state.values())-1)<1e-10
            members.append(dict(id=member['id'],actions=member['actions'],support=sorted(state),
                                resources=member['metadata']['sampling_resources']))
        write(file,dict(meta=meta,seed=seed,members=members,construction_CPU=time.process_time()-start,
                        **result))
        print(seed,result['completed_depth'],result['pilot_model_shots'],[len(x['support']) for x in members],flush=True)
    finally:
        journal.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=SEEDS)
    bank(p.parse_args().seed)
