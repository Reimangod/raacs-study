"""Offline topology screening and finite-shot resampling. No live QPU connection."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',QISKIT_PARALLEL='FALSE')
import sys,csv,json,hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean
import numpy as np
from qiskit import qpy,transpile
from qiskit.transpiler import CouplingMap
import networkx as nx
ROOT=Path(__file__).resolve().parent
STUDY=Path('/LOCAL_STUDY_SOURCES')
A=STUDY/'outputs/paper-aligned-confirmation-2026-10-28'
B=STUDY/'outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1'
case='N2-32-R1p2-P2'
def counts():
    with (STUDY/'raacs-study/data/original-tables/large-all-endpoints.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['case']==case and r['target_D']=='1024' and r['method'] in ('B4','LUCJ1','LUCJ2')]
    rng=np.random.default_rng(81723);result=[]
    for row in rows:
        with np.load(row['subset_file']) as z:
            ids=z['blocked_ids'];ns=z['counts'].astype(np.int64)
        assert ns.sum()==85120
        assert all((int(x)&65535).bit_count()==5 and (int(x)>>16).bit_count()==5 for x in ids)
        for n in [4096,16384,32768]:
            ok=0
            for _ in range(100):
                cc=rng.multivariate_hypergeometric(ns,n)
                seen={31}
                for x in ids[cc>0]:
                    seen.add(int(x)&65535);seen.add(int(x)>>16)
                ok+=len(seen)>=32
            result.append(dict(method=row['method'],seed=row['seed'],shots=n,repeats=100,filled=ok))
    (ROOT/'resampling.json').write_text(json.dumps(result,indent=2))
def route():
    g=nx.Graph();config=json.loads((ROOT/'fez-topology.json').read_text());g.add_edges_from(config['coupling_map'])
    center=min(nx.center(g));patch=list(nx.bfs_tree(g,center))[:32]
    cmap=CouplingMap([(patch.index(a),patch.index(b)) for a,b in config['coupling_map'] if a in patch and b in patch])
    fs=[]
    for p in sorted((A/'runs/B4-v2'/case).glob('*/result.json')):
        if p.parent.name not in ('280101','280102','280103'):continue
        d=json.loads(p.read_text())
        for m in d['members']:
            f=p.parent/(m['id']+'.qpy')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==m['QPY_SHA256']
            fs.append(('RAACS',p.parent.name,f,m['shots']))
    f=B/'prepared'/case/'C_LUCJ_COMPRESSED_L1-L1/sampling.qpy';fs.append(('compressed LUCJ L1','fixed',f,1))
    out=[]
    for method,bank,f,weight in fs:
        with f.open('rb') as s:c=qpy.load(s)[0]
        rows=[]
        for seed in [17,41,83]:
            circ=transpile(c,basis_gates=['rz','sx','x','cz'],coupling_map=cmap,optimization_level=3,seed_transpiler=seed)
            rows.append((int(circ.count_ops().get('cz',0)),int(circ.depth(lambda ci:ci.operation.num_qubits==2)),seed))
        cz,depth,seed=min(rows)
        out.append(dict(method=method,bank=bank,weight=weight,cz=cz,depth_2q=depth,selected_seed=seed,routes=rows,file=str(f)))
    (ROOT/'routing.json').write_text(json.dumps(dict(physical_patch=patch,topology_url='https://raw.githubusercontent.com/Qiskit/qiskit-ibm-runtime/main/qiskit_ibm_runtime/fake_provider/backends/fez/conf_fez.json',rows=out),indent=2))
if __name__=='__main__':counts();route()
