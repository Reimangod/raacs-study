"""Map a pair of orbital chains and their alpha-beta bridges to IBM heavy-hex."""
from pathlib import Path
import sys

import rustworkx as rx

from build_raacs import HERE, WORKSPACE, write

def service():
    sys.path.append(str(HERE.parent/'h12-ibm-gate-matched/sdk'))
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(name='raacs-h12')

def choose_backend(client):
    choices=[b for b in client.backends(min_num_qubits=156, simulator=False, operational=True)
             if b.num_qubits==156]
    if not choices:
        raise RuntimeError('No operational 156-qubit device')
    preferred=[b for b in choices if b.name=='ibm_marrakesh']
    return preferred[0] if preferred else min(choices,key=lambda b:(b.status().pending_jobs,b.name))

def choose_layout(backend):
    graph=rx.PyGraph(multigraph=False)
    graph.add_nodes_from(range(backend.num_qubits))
    graph.add_edges_from_no_data(list({tuple(sorted(edge)) for edge in backend.coupling_map}))
    base=[(i+shift,i+shift+1) for shift in (0,26) for i in range(25)]
    native=next(g for g in ('cz','ecr','cx') if g in backend.target)
    errors=backend.target[native]
    measurements=backend.target['measure']
    def score(layout,edges):
        total=0.
        for a,b in edges:
            x,y=layout[a],layout[b]
            pair=errors.get((x,y)) or errors.get((y,x))
            total+=pair.error if pair and pair.error is not None else 0.05
        for qubit in layout[:52]:
            prop=measurements.get((qubit,))
            total+=prop.error if prop and prop.error is not None else 0.1
        return total
    for cross in range(7,0,-1):
        pattern=rx.PyGraph(multigraph=False)
        pattern.add_nodes_from(range(52+cross))
        edges=base+[(i,52+c) for c,i in enumerate(range(0,4*cross,4))]+[(52+c,26+i) for c,i in enumerate(range(0,4*cross,4))]
        pattern.add_edges_from_no_data(edges)
        best=None
        for mapping in rx.vf2_mapping(graph, pattern, subgraph=True):
            layout=[None]*(52+cross)
            for actual,logical in mapping.items():layout[logical]=actual
            item=(score(layout,edges),layout)
            if best is None or item<best:best=item
        if best is not None:
            value,layout=best
            return dict(backend=backend.name,num_qubits=backend.num_qubits,cross_links=cross,
                        physical_data_layout=layout[:52],physical_bridges=layout[52:],
                        initial_score=value,native=native,rep_delay=float(backend.default_rep_delay))
    raise RuntimeError(f'{backend.name} has no supported 52-data-qubit orbital layout')

if __name__=='__main__':
    client=service()
    m=choose_layout(choose_backend(client))
    write(WORKSPACE/'layout.json',m)
    print({k:m[k] for k in ('backend','cross_links','native','rep_delay')},flush=True)
