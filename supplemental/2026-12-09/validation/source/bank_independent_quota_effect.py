"""Use the excluded high-quota runs only to test the effect of extra candidate evaluations."""
import time
from collections import Counter
from io import BytesIO
import hashlib
import sqlite3
import json
from pathlib import Path
from analyze_bank_d128 import Independent,evolve,balanced_counts,select,digest,journal_digest,np,write,DIR
from repair_bank_candidate_caps import REPAIR

def read(p):return json.loads(p.read_text())
def ledger(path):
    with sqlite3.connect(f'file:{path}/draws.sqlite?mode=ro',uri=True) as db:
        return [(eid,json.loads(q),raw) for eid,q,raw in db.execute('select id, request, counts from draws order by rowid')]
def compare(folder,short,model):
    old=read(folder/'result.json');new=read(short/'result.json');cfg=old['config']
    assert cfg==new['config'] and len(old['children'])==len(new['children'])==cfg['K']
    all_counts=[];common=0;total=0;gaps=[]
    for idx,(a,b) in enumerate(zip(old['children'],new['children'])):
        assert a['run_id']==b['run_id'] and a['candidate_cap']==64 and b['candidate_cap']==64//cfg['K']
        old_data=folder/f'child-{idx}';x=ledger(old_data);y=ledger(short/f'child-{idx}')
        old_search=[(i,hashlib.sha256(z).hexdigest()) for i,q,z in x if q['role'][0]!='independent-final']
        new_search=[(i,hashlib.sha256(z).hexdigest()) for i,q,z in y if q['role'][0]!='independent-final']
        assert old_search[:len(new_search)]==new_search
        common+=len(new_search)
        paid=0;probes=0;last=None
        with sqlite3.connect(f'file:{old_data}/ledger.sqlite?mode=ro',uri=True) as db:
            for eid,q,raw in x:
                assert eid==journal_digest(q) and int(q['seed'])==int(journal_digest([a['run_id'],q['role']])[:16],16)
                assert db.execute('select actual,state,artifact_digest from draws where event=? and run=?',(eid,a['run_id'])).fetchone()==(q['shots'],'COMPLETED',hashlib.sha256(raw).hexdigest())
                state={model.m['hf_id']:1.+0j}
                for act in q['actions']:state=evolve(state,act,model.m['n_qubits'])
                ids=sorted(state);pp=np.array([abs(state[i])**2 for i in ids]);counts=np.random.default_rng(int(q['seed'])).multinomial(q['shots'],pp/pp.sum())
                with np.load(BytesIO(raw)) as data:hist=dict(zip(map(int,data['ids']),map(int,data['counts'])))
                assert hist=={i:int(c) for i,c in zip(ids,counts) if c}
                if q['role'][0]=='beam-screen':probes+=1
                if q['role'][0]=='independent-final':
                    assert last is None
                    last=hist
                paid+=q['shots']
        assert paid==100000//cfg['K'] and probes==64
        member,=[r for r in old['final_members'] if r['child']==idx]
        assert last=={int(i):n for i,n in member['observed'].items()}
        all_counts.append(last);total+=probes
    merged,_=balanced_counts(all_counts,int(digest([cfg,'primary','balance'])[:16],16))
    ids,_=select(model.m,merged,128)
    assert ids==old['primary']['ids']
    en=model.independent_energy(ids)
    assert abs(en-old['primary']['energy_Ha'])<1e-9
    val=1000*(en-new['primary']['energy_Ha'])
    return dict(case=cfg['case'],K=cfg['K'],seed=cfg['seed'],large_minus_64_mHa=val,high_candidate_draws=total,low_candidate_draws=64,
               shared_initial_and_candidate_requests=common,high_energy_Ha=en,low_energy_Ha=new['primary']['energy_Ha'])
def main():
    out=DIR/'posthoc-quota-effect'
    write(out/'protocol.json',dict(source='Previously excluded independent constructions with actual 128 (K2) or 256 (K4) candidate evaluations. Compare only to repaired 64-attempt same-run-ID constructions. All have total 100000 model shots. Separate post hoc estimand, never include high-budget arm in joint-vs-independent primary.',
          checks='Require byte-identical measurement counts and identifiers for the entire common construction prefix in every child, replay and verify all high-budget events, recompute final energies independently. Matched-pair bootstrap across 20 seeds per cell, four comparisons.'))
    while not (DIR/'analysis.json').exists():time.sleep(10)
    records=[];effects=[];rng=np.random.default_rng(122269)
    for case in ['BeH2_R2.5','H6_R2.2']:
        model=Independent(case)
        for k in [2,4]:
            group=[]
            for seed in range(120900,120920):
                rel=Path('runs')/case/f'independent-{k}'/str(seed)
                v=compare(DIR/rel,REPAIR/rel,model);group.append(v);records.append(v)
            y=np.array([q['large_minus_64_mHa'] for q in group])
            b=rng.choice(y,(70000,len(y))).mean(axis=1)
            effects.append(dict(case=case,K=k,high_quota=64*k,low_quota=64,mean_mHa=y.mean(),median_mHa=np.median(y),
                    simultaneous95_mHa=np.quantile(b,[.025/4,1-.025/4]),pairs=20))
    write(out/'analysis.json',dict(groups=effects,rows=records,shared_prefix_verified=True,new_constructions=0,actual_QPU_shots=0))
    lines=['# 独立に作る各回路に、候補評価数を追加すると何が変わるか','',
    '候補評価数を超過していた80試行は、同一費用での主解析から除外した。ここではその測定記録を保存し、実際に使った候補評価数を一つの実験条件として、別の事後解析に用いた。各構成で乱数の識別子を共通にした。両条件に共通する探索区間は、測定要求と結果のハッシュがすべて一致した。総測定回数は各10万回。候補を余分に評価した分、最終回路に使う測定数は減る。','',
    '| 分子 | 回路数 | 総候補評価数の変更 | 増やした場合の平均エネルギー差（mHa） | 4比較を調整した95%区間 |','|---|---:|---:|---:|---:|']
    for r in effects:lines.append('| {} | {} | 64→{} | {:+.3f} | [{:+.3f}, {:+.3f}] |'.format(r['case'],r['K'],r['high_quota'],r['mean_mHa'],*r['simultaneous95_mHa']))
    lines+=['','各条件20組。負値は候補評価を増やした方が低いことを表す。回路を独立に構成する方法の、候補評価と最終測定への配分の比較である。共同選択を同じ高候補数まで拡張した直接比較には当たらない。','',
    '[元の誤りと修正](../independent-cap-repair/protocol.json) ／ [共通候補上限での主解析](../回路数の比較.md) ／ [80組の記録と検算](analysis.json)']
    (out/'候補評価数の効果.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
