"""Two fixed one-step classical string selection controls for the original table inputs."""
import itertools, json, sys
from collections import defaultdict
from audit_published_comparisons import BASE,OUT,CASES
from qualification import np,write
from fixed_spin_dimension_published import reduced_hamiltonian
from paperstudy.ci import blocked_to_interleaved
from benchmark.integral_hamiltonian import IntegralHamiltonian,_diagonal
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from frontierloop.singlet import basis,diagonalize
import ffsim
SPEC=dict(cases=CASES[-2:],R=32,D=1024,common_singlets=[32,64,120,186],rule='HF plus top 31 individual spin strings, ties by integer ID; same spin strings on alpha and beta',
    scores=['sum per spin string of |H_a,HF| squared divided by max(|H_aa - H_HF,HF|,0.0001 Ha)','largest abs(H_a,HF) per string'],
    external='every single and double determinant excitation at fixed Nalpha,Nbeta; no selection using FCI or sampled circuits',
    restrictions='both orders of fixed-spin-protocol.json; also full available singlet; only compare dimensions available for classical and all published quantum samples',
    scope='fixed deterministic controls independently specified in an earlier cohort; no perturbative energy correction, classical CPU not matched')
def inputs(m,h,g):
    n=m['norb'];a=m['nalpha'];assert a==m['nbeta']
    hf=(1<<a)-1
    def xs(k):
        return [hf^sum(1<<i for i in u+v) for u in itertools.combinations(range(a),k) for v in itertools.combinations(range(a,n),k)]
    s=xs(1);d=xs(2);pairs=[(x,hf) for x in s+d]+[(hf,x) for x in s+d]+list(itertools.product(s,repeat=2))
    ids=[blocked_to_interleaved(x|(y<<n),n) for x,y in pairs]
    assert len(set(ids))==len(ids) and m['hf_id'] not in ids
    H=IntegralHamiltonian(h,g,m['core_energy'])
    e=H.matrix([m['hf_id']],[m['hf_id']])[0,0]; assert abs(e-m['hf_energy_Ha'])<1e-8
    v=H.matrix(ids,[m['hf_id']]).ravel()
    diag=np.array([_diagonal(np.uint64(x),2*n,H.h1,H.eri,H.core) for x in ids])
    scores=defaultdict(lambda: [0.,0.])
    for (aa,bb),c,e2 in zip(pairs,abs(v),v*v/np.maximum(1e-4,abs(diag-e))):
        for u in (aa,bb):
            if u!=hf:
                scores[u][0]+=e2
                scores[u][1]=max(scores[u][1],c)
    return H, [(key,tuple(sorted([hf]+sorted(scores,key=lambda u:(-scores[u][j],u))[:31]))) for j,key in enumerate(['EN_sum','coupling_max'])],len(ids)
def run():
    reference=json.loads((OUT/'fixed-spin-summary.json').read_text())
    result=[]
    for case in SPEC['cases']:
        p=BASE/'outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1/data/physical'/case
        m=json.loads((p/'problem.json').read_text())
        with np.load(p/'integrals.npz') as z:h,g=z['h1'],z['eri']
        H,rules,npairs=inputs(m,h,g)
        for name,ss in rules:
            mat,entries=reduced_hamiltonian(H,m,ss);full=float(eigh(mat,subset_by_index=[0,0],eigvals_only=True)[0])
            sc=np.asarray(ss,dtype=np.int64);ne=(m['nalpha'],m['nbeta']);Q,_=basis(sc,len(h),ne)
            sol,_=diagonalize(ffsim.MolecularHamiltonian(h,g,constant=m['core_energy']),ne,sc,Q,dict(per_CI_wall_cap_seconds=90,eigenvector_residual_tolerance=1e-7))
            assert abs(sol['energy_Ha']-full)<1e-8
            if case==CASES[-1]:
                saved=json.loads((OUT.parent/'large-classical-hf-v1'/(case+'.json')).read_text())
                independent=next(c['solution'] for c in saved['controls'] if c['rule']==name)
                assert list(ss)==independent['strings'] and abs(independent['singlet_energy_Ha']-full)<1e-8
            values=[]
            for control in (q for q in reference if q['case']==case and q['dim']<=len(entries)):
                rule=control['rule'];dim=control['dim']
                idx=sorted(range(len(entries)),key=lambda i:entries[i][:5] if rule=='block_energy' else (entries[i][0],entries[i][-1],*entries[i][1:5]))[:dim]
                energy=float(eigh(mat[np.ix_(idx,idx)],subset_by_index=[0,0],eigvals_only=True)[0]);assert energy>=full-1e-8
                values.append(dict(dim=dim,rule=rule,energy_Ha=energy))
            result.append(dict(case=case,source=name,strings=ss,D=1024,full_singlet_dimension=len(entries),full_energy_Ha=full,external_determinants=npairs,values=values))
    write(OUT/'classical-sources.json',dict(controls=result,new_model_shots=0))
if __name__=='__main__':
    if '--register' in sys.argv:(OUT/'classical-sources-protocol.json').write_text(json.dumps(SPEC,indent=2))
    else:
        assert json.loads((OUT/'classical-sources-protocol.json').read_text())==SPEC
        with threadpool_limits(limits=1):run()
        # Use the same idle interval between timed H12 pairs for the separately registered audit.
        import subprocess
        from pathlib import Path
        subprocess.run([sys.executable,str(Path(__file__).with_name('kemmoku_spin_matched.py'))],check=True)
        subprocess.run([sys.executable,str(Path(__file__).with_name('naphthalene_reference.py'))],check=True)
