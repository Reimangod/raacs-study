"""Paired readout-size sensitivity conditional on nine archived shot histograms."""
from preflight import ROOT,STUDY,B,case
import sys
sys.path.insert(0,str(ROOT.parents[1]/'work/raacs-validation-20261201'))
from fixed_spin_dimension_published import reduced_hamiltonian
from benchmark.integral_hamiltonian import IntegralHamiltonian
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
import csv,json,hashlib
import numpy as np
def run():
    rng=np.random.default_rng(120817);out=[];cache={}
    p=B/'data/physical'/case
    meta=json.loads((p/'problem.json').read_text())
    with np.load(p/'integrals.npz') as z:backend=IntegralHamiltonian(z['h1'],z['eri'],meta['core_energy'])
    with (STUDY/'raacs-study/data/original-tables/large-all-endpoints.csv').open(encoding='utf-8-sig') as f:
        data=[r for r in csv.DictReader(f) if r['case']==case and r['target_D']=='1024' and r['method'] in ('B4','LUCJ1','LUCJ2')]
    for r in data:
        with np.load(r['subset_file']) as z:ids=z['blocked_ids'].astype(np.int64);n=z['counts'].astype(np.int64)
        for rep in range(10):
            hist=n.copy()
            for shots in [85120,32768,16384,4096]:
                if shots!=85120:hist=rng.multivariate_hypergeometric(hist,shots)
                f={}
                for x,k in zip(ids[hist>0],hist[hist>0]):
                    for bit in (int(x)&65535,int(x)>>16):f[bit]=f.get(bit,0)+int(k)
                ss=tuple(sorted([31]+sorted((i for i in f if i!=31),key=lambda i:(-f[i],i))[:31]))
                assert len(ss)==32
                if ss not in cache:
                    mat,entries=reduced_hamiltonian(backend,meta,ss)
                    selected=sorted(range(len(entries)),key=lambda i:entries[i][:5])[:32]
                    assert len(selected)==32
                    cache[ss]=float(eigh(mat[np.ix_(selected,selected)],subset_by_index=[0,0],eigvals_only=True)[0])
                out.append(dict(method=r['method'],source=r['seed'],rep=rep,shots=shots,error_mHa=(cache[ss]+109.09813082003288)*1000))
    (ROOT/'low-shot-energy.json').write_text(json.dumps(out,indent=2))
with threadpool_limits(limits=1):run()
