"""Summaries of the matched additions. Random repeats are averaged within a source trial."""
from pathlib import Path
import csv,json
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
OUT=Path(__file__).resolve().parent
rows=[]
for i in range(4):
    with (OUT/f'chunk-{i}.csv').open() as f:rows.extend(csv.DictReader(f))
assert len(rows)==320
rows.sort(key=lambda r:(r['source'],int(r['seed']),r['arm'],int(r['rep'])))
with (OUT/'results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

metrics=('K','admitted','tested_admitted','gain_mHa','direct_tested_original','direct_tested_source_target',
         'source_target_in_pool','source_target_in_final','direct_tested_in_final','valid_source_shots')
def matrix(source,arm,metric):
    subset=[r for r in rows if r['source']==source and r['arm']==arm]
    data=defaultdict(list)
    for r in subset:data[int(r['seed'])].append(float(r[metric]))
    assert len(data)==20 and all(len(x)==(5 if arm=='random' else 1) for x in data.values())
    return np.array([np.mean(v) for _,v in sorted(data.items())])
def stats(a):
    return dict(mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()))
report={}
for src in ('RAACS','QRE'):
    res={}
    for arm in ('source','HCI-next','random','head-to-head'):
        res[arm]={m:stats(matrix(src,arm,m)) for m in metrics}
    for method in ('HCI-next','random'):
        paired={}
        for metric in ('gain_mHa','admitted','tested_admitted'):
            diff=matrix(src,'source',metric)-matrix(src,method,metric)
            paired[metric]=dict(**stats(diff),wins=int((diff>1e-7).sum()),ties=int((abs(diff)<=1e-7).sum()))
        target=matrix(src,'source','direct_tested_source_target')
        pairhits=matrix(src,method,'source_target_in_final')
        paired['recovery_fraction_pooled']=float(pairhits.sum()/target.sum())
        paired['recovery_pool_fraction_pooled']=float(matrix(src,method,'source_target_in_pool').sum()/target.sum())
        res['versus_'+method]=paired
    report[src]=res
def comparison(first,second,metric):
    d=first-second
    return dict(**stats(d),greater=int(sum(d>1e-7)),ties=int(sum(abs(d)<=1e-7)))
report['same_K']={}
for stat in ('gain_mHa','tested_admitted','admitted','direct_tested_in_final'):
    report['same_K'][stat]={}
    for method in ('RAACS','HCI-next','random'):
        comp=matrix('RAACS','head-to-head' if method=='RAACS' else method,stat)
        report['same_K'][stat]['QRE_minus_'+method]=comparison(matrix('QRE','head-to-head',stat),comp,stat)
assert np.array_equal(matrix('RAACS','head-to-head','K'),matrix('QRE','head-to-head','K'))
(OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
for s in ('RAACS','QRE'):
    for a in ('source','HCI-next','random','head-to-head'):
        m=report[s][a]
        print(s,a,*[round(m[k]['mean'],3) for k in metrics])
    print('paired',s,report[s]['versus_HCI-next'],report[s]['versus_random'])
print('equal K',report['same_K'])
font='/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10})
fig,axes=plt.subplots(1,2,figsize=(9.2,4.8))
labels=['HCI次点','無作為','RAACS','QRE']
colors=['#846128','#6e7581','#007f75','#354f95']
for ax,metric,title in zip(axes,['gain_mHa','tested_admitted'],['エネルギー低下（mHa）','検査済みの追加候補から採用した数']):
    series=[matrix('RAACS','HCI-next',metric),matrix('RAACS','random',metric),matrix('RAACS','head-to-head',metric),matrix('QRE','head-to-head',metric)]
    for j,(values,col) in enumerate(zip(series,colors)):
        jitter=np.linspace(-.14,.14,20)[np.random.default_rng(451+j).permutation(20)]
        ax.scatter(j+jitter,values,s=20,color=col,alpha=.65,linewidth=0,zorder=3)
        ax.plot([j-.22,j+.22],[values.mean()]*2,color=col,lw=3,zorder=4)
    ax.set_xticks(range(4),labels);ax.set_xlim(-.45,3.45);ax.set_title(title,loc='left')
    ax.grid(axis='y',color='#e2e5e9');ax.set_axisbelow(True)
fig.suptitle('同じ数の候補を追加したときの20試行の分布',fontsize=16)
fig.text(.08,.035,'各点は1試行、横線は平均。無作為は各試行5回の平均。全手法でCEN2を用い、最終CIは2万行列式。',fontsize=9)
fig.subplots_adjust(left=.08,right=.98,top=.80,bottom=.18,wspace=.25)
fig.savefig(OUT/'same-K.png',dpi=180)
