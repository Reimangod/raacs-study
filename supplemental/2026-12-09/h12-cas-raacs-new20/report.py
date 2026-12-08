"""Summarize all banks without selecting seeds by their outcome."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import NormalDist
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

OUT=Path(__file__).resolve().parent
rows=list(csv.DictReader((OUT/'results.csv').open()))
assert [int(r['seed']) for r in rows]==list(range(7100,7120))
prior=json.loads((OUT.parent/'h12-fixed-readouts/summary.json').read_text())
a=np.array([int(r['unseen_admitted']) for r in rows])
y=np.array([float(r['gain_mHa']) for r in rows])
u=np.array([float(r['unseen_ablation_mHa']) for r in rows])
obs=np.array([int(r['unseen_observed']) for r in rows])
seeds=np.arange(7100,7120)
assert np.all(a<=obs)
n=len(rows)
def frequency(mask):
    k=int(mask.sum())
    p=k/n
    z=NormalDist().inv_cdf(.975)
    center=p+z*z/(2*n)
    delta=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    scale=1+z*z/n
    return dict(k=k,n=n,fraction=p,wilson95=[max(0,(center-delta)/scale),min(1,(center+delta)/scale)])

def describe(x):
    if not len(x):
        return None
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else None,
                min=float(x.min()),q1=float(np.quantile(x,.25)),median=float(np.median(x)),
                q3=float(np.quantile(x,.75)),max=float(x.max()))

report=dict(
    case='linear H12, 1.8 Angstrom, CAS(8,8) input',seeds=seeds.tolist(),final_shots_per_bank=10000,
    fixed_classical_candidates=30000,final_determinants=20000,
    classical_control_Ha=float(rows[0]['HCI_CEN2_Ha']),number_of_positive_gains=int((y>1e-7).sum()),
    observed_unseen=frequency(obs>=1),admitted_any=frequency(a>=1),admitted_at_least_four=frequency(a>=4),
    match_or_exceed_prior_mean_count=frequency(a>=prior['unseen_admitted']['means'][0]),
    match_or_exceed_prior_min_count_and_gain=frequency((a>=4)&(y>=prior['gain_mHa']['min'][0])),
    prior_7000_min_gain_mHa=prior['gain_mHa']['min'][0],counts_distribution=dict(sorted(Counter(map(int,a)).items())),
    admitted_count=describe(a),gain_mHa=describe(y),gain_by_admitted=dict(zero=describe(y[a==0]),one_to_three=describe(y[(a>0)&(a<4)]),four_or_more=describe(y[a>=4])),
    unseen_ablation_mHa=describe(u),unseen_ablation_extrema_seeds=[int(seeds[np.argmin(u)]),int(seeds[np.argmax(u)])],
    gain_extrema_seeds=[int(seeds[np.argmin(y)]),int(seeds[np.argmax(y)])],
    sum_pilot_shots=sum(int(r['pilot_shots']) for r in rows),sum_final_shots=sum(int(r['final_shots']) for r in rows))
(OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
font='/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.unicode_minus':False,'font.size':10})
order=np.argsort(-y,kind='stable')
pos=np.arange(n)
fig,(left,right)=plt.subplots(1,2,figsize=(8.6,6.8),sharey=True,gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.13,right=.96,top=.90,bottom=.12,wspace=.13)
fig.suptitle('H₁₂（1.8 Å）で新しく構築したRAACSの20組',fontsize=17,x=.11,ha='left')
left.set_title('HCI＋CEN2からのエネルギー低下',loc='left',fontsize=12)
right.set_title('HCI未検査配置の採用数',loc='left',fontsize=12)
for ax in (left,right):
    ax.set_axisbelow(True)
    ax.grid(axis='both',color='#e1e5e7',linewidth=.6)
    ax.tick_params(axis='both',length=0)
colors=np.where(a[order]>=4,'#007d70',np.where(a[order]>0,'#35779a','#6c7078'))
left.hlines(pos,0,y[order],color=colors,linewidth=2)
left.scatter(y[order],pos,c=colors,s=31,zorder=3)
left.set_yticks(pos,labels=seeds[order])
left.invert_yaxis()
left.set_ylabel('構築時の乱数種')
left.set_xlabel('エネルギー低下（mHa）')
right.axvline(4,color='#007d70',ls='--',lw=1)
right.scatter(a[order],pos,c=colors,s=36,zorder=3)
right.set_xlabel('最終CIに入った異なる行列式の数')
right.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
right.set_xlim(-.45,max(5,a.max()+1))
left.set_xlim(min(-.35,y.min()-.4),max(1,y.max()*1.06))
fig.text(.13,.025,'各組につき最終測定は1万ショット。破線は以前の回路組7000で10回の測定すべてが達した4個の水準。',fontsize=9)
fig.savefig(OUT/'distribution.png',dpi=180,facecolor='white')
print(json.dumps(report,indent=2))
