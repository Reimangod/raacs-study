"""Hold the parent and data fixed while re-ranking H6's QE pool under D64 and D128."""
from ci_factorial import BASE,SCORE_BASE,SEEDS
from qualification import OUTPUT,physical,write
from audit_score_v2 import Independent,load_trajectory
from score_search_v2 import build_proposals,IntegralConnections
from classical_controls import Solver
from spin_budget import Cache,select
from paperstudy.sparse_raacs import evolve
from collections import Counter
import hashlib,json,math,sqlite3
from io import BytesIO
from pathlib import Path
import numpy as np

DIR=BASE/'score-cap-mechanism'
def main():
    case='H6_R2.2'
    write(DIR/'protocol.json',dict(case=case,rule='Wγ/C',scope='All 80 H6 full-rule trajectories from all four factorial cells; both caps evaluated on exactly the same archive and parent. Ideal best-of-8 next-step at D128 only. Post-hoc, not an independent rerun.',
         target='Where did a change of D_score alter the two shortlisted operators? Does the immediate ideal D128 energy increase or decrease?',
         code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    m,h,g=physical(case);model=Independent(case);solver=Solver(m,h,g);cache=Cache(m,h,g)
    conn=IntegralConnections(solver.backend,coupling_floor=1e-12,parent_cap=None)
    final=[]
    for s,t in ((64,64),(64,128),(128,64),(128,128)):
        for seed in SEEDS:
            path=(SCORE_BASE/'runs/full/full'/case/str(seed)) if s==t==128 else (BASE/'runs'/case/'full'/f'{s}-{t}'/str(seed))
            records=load_trajectory(path)['records'];archives={};counts=Counter()
            with sqlite3.connect(f'file:{path}/construction/draws.sqlite?mode=ro',uri=True) as db:
                for raw,payload in db.execute('SELECT request,counts FROM draws ORDER BY rowid'):
                    req=json.loads(raw); role=req['role']
                    if role[0]=='independent-final':continue
                    if role[0]=='beam-screen' and role[1] not in archives:archives[role[1]]=dict(counts)
                    with np.load(BytesIO(payload)) as z:counts.update(dict(zip(map(int,z['ids']),map(int,z['counts']))))
            for rec in records:
                depth=rec['call'];parent,=rec['parents'];hist=archives[depth]
                altcap=128 if s==64 else 64
                altered=select(m,hist,altcap)[0]!=rec['CI_ids']
                row=dict(score_cap=s,search_cap=t,seed=seed,depth=depth,space_changed=altered,selected_changed=False,d128_minus_d64_ideal_mHa=0.)
                if altered:
                    solution,_=cache.evaluate(hist,altcap)
                    ci=dict(selected_ids=solution['ids'],coefficients=solution['coefficients'],energy_Ha=solution['energy_Ha'])
                    prop,scope,_=build_proposals(solver.backend,conn,ci,'full')
                    weights=model.scores(dict(CI_ids=ci['selected_ids'],CI_coefficients=ci['coefficients'],CI_energy_Ha=ci['energy_Ha'],scope=scope),'full')[0]
                    assert max(abs(weights[i]-p['residual_priority']) for i,p in enumerate(prop))<1e-8
                    scores={i:p['residual_priority']*d['gamma']/d['cost'] for i,(p,d) in enumerate(zip(prop,parent['details'],strict=True)) if d['eligible']}
                    actual=[model.opindex[(tuple(op['source']),tuple(op['target']))] for op in parent['selected']]
                    alternate=sorted(scores,key=lambda i:(-scores[i],model.ops[i]))[:2]
                    row.update(selected_changed=set(actual)!=set(alternate),actual=actual,alternate=alternate)
                    if row['selected_changed']:
                        state={m['hf_id']:1.+0j}
                        for a in parent['actions']:state=evolve(state,a,m['n_qubits'])
                        energies={}
                        for i in set(actual+alternate):
                            op=model.ops[i];options=[]
                            for angle in (math.pi/8,-math.pi/8,math.pi/4,-math.pi/4):
                                ch=evolve(state,dict(source=op.source,target=op.target,theta=angle),m['n_qubits'])
                                p={x:abs(v)**2 for x,v in ch.items()};norm=sum(p.values())
                                ids,_=select(m,{x:v/norm for x,v in p.items()},128,exact=True)
                                options.append((model.independent_energy(ids),ids))
                            e,ids=min(options,key=lambda v:v[0])
                            assert abs(solver.solve(ids)['energy_Ha']-e)<1e-8
                            energies[i]=e
                        diff=1000*(min(energies[i] for i in alternate)-min(energies[i] for i in actual))
                        row['d128_minus_d64_ideal_mHa']=diff if s==64 else -diff
                final.append(row)
    assert len(final)==640
    groups=[]
    for depth in range(1,9):
        item=[r for r in final if r['depth']==depth];y=[r['d128_minus_d64_ideal_mHa'] for r in item]
        groups.append(dict(depth=depth,contexts=len(item),spaces_changed=sum(r['space_changed'] for r in item),
            shortlist_changed=sum(r['selected_changed'] for r in item),mean_mHa=np.mean(y),higher=sum(v>1e-5 for v in y),lower=sum(v< -1e-5 for v in y)))
    write(DIR/'result.json',dict(groups=groups,rows=final,new_model_shots=0,new_constructions=0))
    print(groups)
if __name__=='__main__':main()
