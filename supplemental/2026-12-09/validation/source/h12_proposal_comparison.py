"""Common-baseline proposal-source comparison; native methods stay separately named."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import time
from collections import defaultdict
import numpy as np
from qualification import ROOT, OUTPUT, write, digest
from h12_raacs_proposals import BASE as RBASE, MODES, SEEDS, CASE
from qre_inputs import BASE as QBASE
from qre_classical_pool_controls import Evaluator, complete_groups
from qre_sparse_ci import occupation_groups

BASE = OUTPUT / 'h12-proposal-comparison-v1'


def register():
    protocol = dict(case=CASE, construction_source=str(RBASE.relative_to(OUTPUT)), modes=MODES,
        seeds=SEEDS, final_D=20000, protected_HCI_baseline_D=14463, shared_classical_pool_D=30000,
        primary='CEN2 on classical pool union independent final observed RAACS proposals, spin completed',
        secondary='EN on the identical pool; exact support and paid archive overlap diagnostics',
        random_control='native-B4 20 sources; same numbers of exclusive spatial-occupation bundles of each size, uniformly sampled outside baseline+classical pool; CEN2 only',
        exact_QRE_comparator='existing audited exact probabilities; not finite-shot/resource-matched to RAACS',
        score_implementation='Full-sector PySCF action implementing the same EN/CEN2 formula, independently qualified against selected-space scores',
        source_sha256=hashlib.sha256((ROOT/'h12_proposal_comparison.py').read_bytes()).hexdigest(),
        source_initialization='RAACS HF; QRE correlated CAS reference; not controlled initialization comparison',
        target_FCI_used_for_selection=False, scope='Exploratory one-geometry postprocessing of newly constructed circuits')
    path=BASE/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol))
    else:
        write(path, protocol)


def run(mode, seed, random_control=False):
    register(); assert mode in MODES and seed in SEEDS
    label=mode+('-random' if random_control else '')
    folder=BASE/'runs'/label/str(seed)
    if (folder/'result.json').exists():
        return json.loads((folder/'result.json').read_text())
    source=RBASE/'runs'/mode/str(seed)
    constructed=json.loads((source/'result.json').read_text()); assert constructed['status']=='COMPLETED'
    observations=json.loads((source/'observations.json').read_text())
    ev=Evaluator(folder/'ci')
    old=QBASE/'selection-v2'/CASE
    with np.load(old/'pools.npz') as z:
        classical=z['classical']; quantum=z['quantum']
    fixed=set(map(int,ev.B)); oldset=fixed|set(map(int,classical))
    sets={}
    for kind, values in [('observed',observations['final_counts']),
                         ('exact',observations['exact_final_probability']),
                         ('archive',observations['construction_archive'])]:
        ids=[int(x) for x,p in values.items() if kind!='exact' or p>1e-24]
        groups=complete_groups(ids,ev.m['norb'])
        sets[kind]=set(x for members in groups.values() for x in members)
    exclusive=np.array(sorted(sets['observed']-oldset),np.int64)
    real_exclusive=exclusive.copy()
    if random_control and len(exclusive):
        wanted=occupation_groups(exclusive,ev.m['norb'])
        universe=occupation_groups([int(x) for x in ev.sector if int(x) not in oldset],ev.m['norb'])
        bins=defaultdict(list)
        for key,ids in sorted(universe.items()):
            bins[len(ids)].append(ids)
        sizes=defaultdict(int)
        for ids in wanted.values():sizes[len(ids)]+=1
        rng=np.random.default_rng(int(digest(['H12-random-bundle-control',mode,seed])[:16],16))
        selected=[]
        for size,number in sorted(sizes.items()):
            assert len(bins[size])>=number
            for index in rng.choice(len(bins[size]),number,replace=False):selected.extend(bins[size][index])
        exclusive=np.array(sorted(selected),np.int64)
        assert len(exclusive)==len(real_exclusive)
    pool=np.union1d(classical,exclusive)
    proposal=dict(mode=mode,seed=seed,random_control=random_control,
        source_sha256=hashlib.sha256((source/'result.json').read_bytes()).hexdigest(),
        observed_raw_D=len(observations['final_counts']),
        complete_observed_D=len(sets['observed']), outside_baseline_D=len(sets['observed']-fixed),
        exclusive_to_classical_pool_D=len(real_exclusive),
        complete_exact_D=len(sets['exact']), exact_exclusive_D=len(sets['exact']-oldset),
        complete_archive_D=len(sets['archive']), archive_exclusive_D=len(sets['archive']-oldset),
        candidate_D=len(pool), classical_D=len(classical),
        quantum_pool_overlap_D=len(set(map(int,exclusive))&set(map(int,quantum))),
        measured_shots=constructed['total_model_shots'], construction_CPU_seconds=constructed['construction_CPU_seconds'],
        final_support_diagnostic_does_not_change_primary=True)
    write(folder/'proposal.json',proposal)
    np.savez_compressed(folder/'proposal.npz',exclusive=exclusive,real_RAACS_exclusive=real_exclusive,pool=pool)
    if len(exclusive):
        evaluation=ev.evaluate('union',pool,rules=('CEN2',) if random_control else ('EN','CEN2'))
        rows=evaluation['results']
        for row in rows:
            with np.load(folder/'ci/union'/f"{row['rule']}.npz") as z:chosen=z['ids']
            admitted=np.intersect1d(chosen,exclusive)
            row['selected_exclusive_D']=len(admitted)
            row['selected_exclusive_zero_direct_residual_D']=int(np.count_nonzero(ev.r[np.searchsorted(ev.sector,admitted)]==0))
        reuse=False
    else:
        original=json.loads((old/'result.json').read_text())
        rows=[dict(rule=r['rule'],energy_Ha=r['energy_Ha'],D=r['D'],singlet_dimension=r['singlet_dimension'],
            selected_exclusive_D=0,selected_exclusive_zero_direct_residual_D=0)
            for r in original['results'] if r['branch']=='classical' and r['rule'] in (('CEN2',) if random_control else ('EN','CEN2'))]
        evaluation=dict(total_CPU_seconds=0.,total_wall_seconds=0.)
        reuse=True
    result=dict(status='COMPLETED',proposal=proposal,results=rows,exact_identical_pool_reuses_audited_classical_solution=reuse,
        evaluation_CPU_seconds=evaluation['total_CPU_seconds'],evaluation_wall_seconds=evaluation['total_wall_seconds'],
        actual_QPU_shots=0,comparison_is_total_resource_matched=False,
        scope='fixed-baseline candidate augmentation, HF-start RAACS vs correlated-reference ideal QRE; not full-method superiority')
    write(folder/'result.json',result)
    print(json.dumps(dict(label=label,seed=seed,exclusive=len(real_exclusive),results=rows)),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES);p.add_argument('--seed',type=int)
    p.add_argument('--random',action='store_true');p.add_argument('--register',action='store_true');a=p.parse_args()
    if a.register:register()
    else:run(a.mode,a.seed,a.random)
