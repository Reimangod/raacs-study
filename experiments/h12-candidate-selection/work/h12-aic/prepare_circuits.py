"""Build native B4 circuits blind to HCI, export small local unitaries and search provenance."""
import json
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'work/raacs-validation-20261201'))
import qualification as qual
import frontierloop.io as native_io
native_io.ROOT = qual.OUTPUT
import qre_inputs
from circuit_check import reduced_circuit_check
from frontierloop.journal import Journal
from frontierloop.spin_beam import SpinBeamEngine
from paperstudy.sparse_raacs import local_unitary, evolve

def build(distance, seed):
    case = 'H12_R' + distance
    if distance == '1.2':
        qre_inputs.BASE = qual.OUTPUT/'h12-two-bonds-a100-v1/classical'
    # Only the HF determinant and physical integrals are passed to the builder.
    inp = qre_inputs.BASE/'inputs'/case
    meta = json.loads((inp/'physical.json').read_text())
    with np.load(inp/'integrals.npz') as z:
        h,g = z['h1'],z['eri']
    out = qual.OUTPUT/'h12-two-bonds-a100-v1/circuits'/case/str(seed)
    file = root/'outputs/h12-aic-20261209/bundle'/f'circuit-{distance}-{seed}.json'
    if file.exists():
        return
    identity = qual.digest(['H12-new-RAACS-construction-v1','native-B4',seed,meta['problem_id']])
    journal = Journal(meta,out,identity,100000,ledger_path=out/'ledger.sqlite')
    try:
        engine = SpinBeamEngine(meta,h,g,journal,out,100000,60)
        parents = set()
        old = engine.connections.connections
        def logged(parent):
            parents.add(int(parent))
            return old(parent)
        engine.connections.connections = logged
        result = engine.run()
        # The independent verification uses gates of the original compiled circuit.
        members = []
        for row in result['final_members']:
            member = row['member']
            state = {meta['hf_id']:1.+0j}
            gates = []
            for action in member['actions']:
                axes,u = local_unitary(tuple(action['source']),tuple(action['target']),action['theta'])
                gates.append(dict(axes=axes,real=u.real.tolist(),imag=u.imag.tolist()))
                state = evolve(state,action,24)
            check = reduced_circuit_check(member,state,24)
            members.append(dict(gates=gates,actions=member['actions'],audit=check,
                                ideal_support=sorted(state),probs=[abs(state[i])**2 for i in sorted(state)]))
        # Include every determinant passed to candidate singlet-CI, even unobserved product pairs.
        def encode(a,b):
            return sum(((a>>i)&1)<<(23-2*i) | ((b>>i)&1)<<(22-2*i) for i in range(12))
        # Native common_strings uses orbital index i as bit i of blocked strings.
        from paperstudy.ci import interleaved_to_blocked
        for x in list(engine.archive)[:20]:
            blocked = interleaved_to_blocked(x,12)
            assert encode(blocked>>12,blocked&4095)==x or encode(blocked&4095,blocked>>12)==x
        evaluated = {encode(int(a),int(b)) for strings in engine.spin_cache.cache for a in strings for b in strings}
        data = dict(case=case,seed=seed,problem_id=meta['problem_id'],hf=meta['hf_id'],members=members,
                    construction_shots=result['pilot_model_shots'],unused_archived_final_shots=100000-result['pilot_model_shots'],
                    construction_seconds=result['construction_CPU_seconds'],stop=result['construction_stop_reason'],
                    depth=result['completed_depth'],classical_connection_parents=sorted(parents),
                    classical_evaluated_products=sorted(evaluated))
        qual.write(file,data)
        print(case,seed,len(members),flush=True)
    finally:
        journal.close()
if __name__=='__main__':
    build(sys.argv[1],int(sys.argv[2]))
