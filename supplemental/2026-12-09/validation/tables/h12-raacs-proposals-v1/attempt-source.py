"""New HF-initialized RAACS constructions on the qualified QRE H12 input.

Native B4 and the previously qualified determinant-D64 modification are
separately named. The HCI baseline, correlated reference, and target FCI are
never exposed to circuit construction. Candidate augmentation is postprocessing.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import time
import traceback
import numpy as np
from qualification import ROOT, OUTPUT, write, digest
import run_experiment  # confines native writers to the validation output root
from qre_inputs import BASE as QBASE
from frontierloop.spin_beam import SpinBeamEngine
from frontierloop.journal import Journal
from bank_budget_experiment import Engine as D64Engine
from raacsnext.sampler import balanced_counts
from paperstudy.sparse_raacs import evolve
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

BASE = OUTPUT / 'h12-raacs-proposals-v1'
CASE = 'H12_R1.8'
MODES = ('native-B4', 'modified-D64')
SEEDS = tuple(range(7000, 7020))


def physical():
    folder = QBASE / 'inputs' / CASE
    meta = json.loads((folder / 'physical.json').read_text())
    path = folder / 'integrals.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['artifact_hashes']['integrals.npz']
    with np.load(path) as z:
        h, g = z['h1'].copy(), z['eri'].copy()
    return meta, h, g


def reduced_circuit_check(member, state, n):
    """Simulate actual compiled Qiskit gates, removing untouched HF spectator wires."""
    wires = sorted({n-1-int(q) for a in member['actions'] for q in a['source']+a['target']})
    mapping = {q: i for i, q in enumerate(wires)}
    original = member['circuit']
    reduced = QuantumCircuit(len(wires))
    reduced.global_phase = original.global_phase
    for ins in original.data:
        qs = [original.find_bit(q).index for q in ins.qubits]
        if all(q in mapping for q in qs):
            reduced.append(ins.operation, [mapping[q] for q in qs])
        elif any(q in mapping for q in qs) or ins.operation.name != 'x' or len(qs) != 1:
            raise RuntimeError('Cannot remove a nontrivial spectator gate')
    dense = Statevector.from_instruction(reduced).data
    expected = np.zeros_like(dense)
    spectator = None
    wire_mask = sum(1 << q for q in wires)
    for raw, value in state.items():
        outside = raw & ~wire_mask
        if spectator is None:
            spectator = outside
        assert outside == spectator
        index = sum(((raw >> q) & 1) << mapping[q] for q in wires)
        expected[index] += value
    probability_error = float(np.max(abs(abs(dense)**2-abs(expected)**2)))
    infidelity = float(abs(1-abs(np.vdot(expected, dense))**2))
    assert probability_error < 1e-10 and infidelity < 1e-9
    return dict(active_wires=len(wires), probability_error=probability_error,
                infidelity=infidelity, independent_backend='Qiskit compiled gates, untouched HF spectators removed')


def register():
    BASE.mkdir(parents=True, exist_ok=True)
    protocol = dict(case=CASE, modes=MODES, seeds=SEEDS, trials=40,
        construction_model_shot_total=100000, construction_CPU_cap_seconds=60,
        final_reserve_fraction=.5, max_QE_length=8, max_bank_size=4,
        native_B4='unchanged SpinBeamEngine; product-space R16 candidate/R64 joint singlet objective',
        modified_D64='previously qualified frequency-packed spin-complete determinant-D64 objective',
        quantum_initial_state='HF determinant for both modes; no correlated reference preparation',
        classical_initial_data='physical integrals and HF only; paid observed archive supplies evolving CI',
        proposal_comparison='postprocessing common fixed HCI baseline and final D20000; not native end-to-end QRE/RAACS comparison',
        primary_proposal_source='independent final balanced observed counts; complete spatial-occupation spin bundles',
        diagnostics=['exact final support', 'paid construction archive support'],
        actual_QPU_shots=0, reference_information_used=False,
        statistical_scope='20 independent stochastic constructions per mode on one previously used geometry; exploratory',
        source_sha256=hashlib.sha256((ROOT / 'h12_raacs_proposals.py').read_bytes()).hexdigest())
    p = BASE / 'protocol.json'
    if p.exists():
        assert json.loads(p.read_text()) == json.loads(json.dumps(protocol)), 'Protocol drift'
    else:
        write(p, protocol)
    return protocol


def run(mode, seed):
    assert mode in MODES and seed in SEEDS
    protocol = register()
    out = BASE / 'runs' / mode / str(seed)
    if (out / 'result.json').exists():
        return json.loads((out / 'result.json').read_text())
    if (out / 'started.json').exists():
        raise RuntimeError('Reconcile an existing unfinished run; no blind restart')
    meta, h, g = physical()
    run_id = digest(['H12-new-RAACS-construction-v1', mode, seed, meta['problem_id']])
    write(out / 'started.json', dict(pid=os.getpid(), unix=time.time(), mode=mode, seed=seed, run_id=run_id))
    journal = Journal(meta, out, run_id, 100000, ledger_path=out / 'ledger.sqlite')
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        cls = SpinBeamEngine if mode == 'native-B4' else D64Engine
        engine = cls(meta, h, g, journal, out, 100000, 60)
        result = engine.run()
        final = result.pop('final_members')
        counts, balancing = balanced_counts([r['member']['observed'] for r in final],
            int(digest(['H12-final-balance-v1', run_id])[:16], 16))
        raw_final_shots = sum(r['shots'] for r in final)
        assert raw_final_shots + result['pilot_model_shots'] == 100000
        members, probabilities = [], {}
        for row in final:
            member = row['member']; state = {meta['hf_id']: 1.+0j}
            for action in member['actions']:
                state = evolve(state, action, meta['n_qubits'])
            assert abs(sum(abs(v)**2 for v in state.values())-1) < 1e-10
            parity = reduced_circuit_check(member, state, meta['n_qubits'])
            probs = {x: float(abs(v)**2) for x, v in state.items()}
            for x, p in probs.items():
                probabilities[x] = probabilities.get(x, 0.) + p / len(final)
            members.append(dict(id=member['id'], actions=member['actions'], shots=row['shots'],
                resources=member['metadata']['sampling_resources'], parity=parity,
                probability_ids=list(probs), probability_values=list(probs.values())))
        write(out / 'observations.json', dict(final_counts=counts, final_balancing=balancing,
            construction_archive=engine.archive, exact_final_probability=probabilities,
            archive_is_not_independent_final_measurement=True))
        result.update(status='COMPLETED', case=CASE, mode=mode, seed=seed, run_id=run_id,
            input_problem_id=meta['problem_id'], members=members, costs=journal.cost(),
            total_model_shots=100000, actual_QPU_shots=0, raw_final_shots=raw_final_shots,
            final_unique_observed=len(counts), final_exact_support_above_1e24=sum(p>1e-24 for p in probabilities.values()),
            total_CPU_seconds=time.process_time()-cpu, total_wall_seconds=time.perf_counter()-wall,
            scope=protocol['proposal_comparison'], source_sha256=protocol['source_sha256'])
        write(out / 'result.json', result)
        print(json.dumps(dict(mode=mode, seed=seed, status='COMPLETED', depth=result['completed_depth'],
            support=result['final_exact_support_above_1e24'], stop=result['construction_stop_reason'],
            wall=result['total_wall_seconds'])), flush=True)
        return result
    except BaseException as exc:
        write(out / 'failure.json', dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc()))
        raise
    finally:
        journal.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=MODES); p.add_argument('--seed', type=int)
    p.add_argument('--register', action='store_true'); a = p.parse_args()
    if a.register:
        register(); print('Registered 40 constructions')
    else:
        run(a.mode, a.seed)
