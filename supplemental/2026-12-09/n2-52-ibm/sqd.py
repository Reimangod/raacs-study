"""Apply the IBM SQD configuration-recovery workflow to the three common shot sets."""
import argparse
import csv
from qiskit.primitives.containers import BitArray
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian
from pyscf.fci import selected_ci
import numpy as np

from analyze import LIVE, histograms
from build_raacs import molecule, write
from paperstudy.ci import interleaved_to_blocked

def run(method_filter=None):
    record,hist=histograms()
    _,h,g,d=molecule()
    n=d.norb
    hf=(1<<5)-1
    reference=np.r_[np.ones(5),np.zeros(n-5)]
    results=[]
    name='sqd' if method_filter is None else f'sqd-{method_filter}'
    for (seed,method),c in sorted(hist.items()):
        if method_filter is not None and method!=method_filter:
            continue
        samples=[interleaved_to_blocked(x,n) for x,count in sorted(c.items()) for _ in range(count)]
        bits=BitArray.from_samples(samples,num_bits=2*n)
        iteration_energy=[]
        def callback(batch):
            iteration_energy.append([float(x.energy)+d.core_energy for x in batch])
        result=diagonalize_fermionic_hamiltonian(
            h,g,bits,samples_per_batch=4000,norb=n,nelec=d.nelec,num_batches=10,
            max_iterations=10,symmetrize_spin=True,max_dim=32,include_configurations=[hf],
            initial_occupancies=(reference.copy(),reference.copy()),carryover_threshold=1e-4,
            seed=571030+seed,callback=callback,
        )
        state=result.sci_state
        ints=(state.ci_strs_a.astype(np.int64),state.ci_strs_b.astype(np.int64))
        coeff=selected_ci._as_SCIvector(state.amplitudes,ints)
        s2,mult=selected_ci.spin_square(coeff,n,d.nelec)
        energy=float(result.energy)+d.core_energy
        size=len(ints[0])*len(ints[1])
        assert 1<=size<=1024
        row=dict(block=seed,method=method,D=size,energy_Ha=energy,spin_square=float(s2),
                 error_to_published_SHCI_mHa=1000*(energy-d.sci_energy),
                 iterations=len(iteration_energy),iteration_energy_Ha=iteration_energy)
        results.append(row)
        write(LIVE/f'{name}-progress.json',results)
        print(seed,method,size,energy,s2,flush=True)
    write(LIVE/f'{name}.json',dict(job_id=record.get('job_id'),rows=results))
    with (LIVE/f'{name}.csv').open('w') as f:
        csv_writer=csv.DictWriter(f,fieldnames=results[0]);csv_writer.writeheader();csv_writer.writerows(results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=('raacs','lucj','hf'))
    run(parser.parse_args().method)
