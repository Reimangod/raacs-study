"""HF-start ADAPT-QSCI construction using the published Pauli pool and native CI rule."""
import sys
from pathlib import Path
from collections import defaultdict
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'validation'/'source'))
from qualification import write
from qre_inputs import load
from adapt_math import paper_pool, gradient_data, standard_angle
from adapt_experiment import raw_solve, selected
from benchmark.integral_hamiltonian import IntegralHamiltonian
from benchmark.integral_connections import _enumerate

class Hamiltonian(IntegralHamiltonian):
    def action(self, ids, coefficients):
        out = defaultdict(complex)
        for x, c in zip(ids, coefficients):
            x = int(x)
            out[x] += self.matrix([x], [x])[0, 0]*c
            positions, values, _ = _enumerate(np.uint64(x), self.n_qubits, self.h1, self.eri, self.core, 0.)
            for y, val in zip(positions, values):
                out[int(y)] += c*val
        return out

    def expectation(self, ids, coefficients):
        return float(np.vdot(coefficients, self.matrix(ids, ids)@coefficients).real)

def grow(state, op, angle):
    ids = np.array(sorted(state), dtype=np.int64)
    old = np.array([state[x] for x in ids])
    targets, values = op.act(ids, old)
    result = defaultdict(complex, zip(map(int, ids), np.cos(angle)*old))
    for x, value in zip(targets, values):
        result[int(x)] += 1j*np.sin(angle)*value
    assert abs(sum(abs(value)**2 for value in result.values())-1) < 1e-9
    return {x: value for x, value in result.items() if abs(value) > 1e-14}

def build(seed):
    start = time.process_time()
    meta, h, g, _, _ = load('H12_R1.8')
    hf = meta['hf_id']
    ham = Hamiltonian(h, g, meta['core_energy'])
    pool = paper_pool(24)
    rng = np.random.default_rng(seed+810550)
    state = {hf: 1.+0j}
    alpha = 0xaaaaaa
    history, angles = [], []
    for step in range(29):
        keys = sorted(state)
        probs = np.array([abs(state[x])**2 for x in keys])
        counts = rng.multinomial(512, probs/probs.sum())
        observed = {x: int(c) for x, c in zip(keys, counts) if c}
        valid = {x for x in observed if (x & alpha).bit_count() == 6 and (x & (alpha >> 1)).bit_count() == 6}
        if not valid:
            break
        ids = selected(observed, valid, hf, 128, False)
        E, coeff, _ = raw_solve(ham, ids, 12)
        history.append(dict(rotations=step, raw_energy=E, selected_count=len(ids), support=len(state)))
        if step == 28 or len(state) > 100000:
            break
        gradients = gradient_data(ham, ids, coeff, pool)
        i = max(range(len(pool)), key=lambda i: abs(gradients[i]['C']))
        gradient = gradients[i]['C']
        if abs(gradient) < 1e-12:
            break
        op = pool[i]
        acted_ids, acted_coeff = op.act(ids, coeff)
        theta, _ = standard_angle(E, ham.expectation(acted_ids, acted_coeff), gradient)
        angles.append([op.label, theta])
        state = grow(state, op, theta)
    write(HERE/f'adapt-{seed}.json',dict(seed=seed, angles=angles, history=history, shots_per_step=512, total_pilot_shots=512*len(history),
          r_selection_cap=128, max_steps=28, construction_CPU_seconds=time.process_time()-start, hf=hf,
          design='Published Pauli pool, Ritz-vector commutator and analytical angle. Record a fixed sequence of prefixes for common hardware resource ceilings.'))
    print(seed,len(angles),time.process_time()-start,flush=True)

if __name__ == '__main__':
    for seed in map(int,sys.argv[1:]):
        build(seed)
