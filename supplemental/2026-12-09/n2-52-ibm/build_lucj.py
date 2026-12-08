"""Fit the one-layer heavy-hex LUCJ to the published CCSD amplitudes."""
import argparse
import time
from pathlib import Path

import ffsim
import numpy as np

HERE=Path(__file__).resolve().parent
from build_raacs import WORKSPACE, molecule, write

def pairs(cross):
    return [(i,i+1) for i in range(25)], [(4*i,4*i) for i in range(cross)]

def build(cross):
    _,_,_,data=molecule()
    counter=0
    start=time.perf_counter()
    def report(*_):
        nonlocal counter
        counter+=1
        if counter%250==0:
            print(f'{cross} links: {counter} optimization iterations',flush=True)
    op=ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        data.ccsd_t2, t1=data.ccsd_t1, n_reps=1, interaction_pairs=pairs(cross),
        optimize=True, multi_stage_start=9, multi_stage_step=2,
        options={'maxiter':500, 'ftol':1e-11}, callback=report,
    )
    path=WORKSPACE/f'lucj-{cross}.npz'
    np.savez_compressed(path,rotation=op.orbital_rotations,coulomb=op.diag_coulomb_mats,
                        final_rotation=op.final_orbital_rotation)
    write(path.with_suffix('.json'),dict(cross_links=cross,n_reps=1,optimizer='ffsim L-BFGS-B',
        multi_stage_start=9,multi_stage_step=2,maxiter_per_stage=500,total_callback_count=counter,
        wall_seconds=time.perf_counter()-start,
        origin='Recomputed compressed double factorization from the published CCSD. The authors used a 50-layer starting schedule.'))
    print(path,time.perf_counter()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cross',type=int,required=True)
    build(p.parse_args().cross)
