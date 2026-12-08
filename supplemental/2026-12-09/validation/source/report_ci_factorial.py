"""Report audited factorial estimates and a stratified label-randomization sensitivity check."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci_factorial import BASE,SCORE_BASE,CASES,SCORE_RULES,SEEDS
from qualification import OUTPUT,write
def main():
    audit=json.loads((BASE/'analysis.json').read_text());assert audit['verified_new']==240
    refs={j['case']:j['reference_energy_Ha'] for j in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    rng=np.random.default_rng(122033)
    cells={};rows=[];contrasts=[]
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),sharey='row',layout='constrained')
    combos=[(64,64),(64,128),(128,64),(128,128)]
    for i,case in enumerate(CASES):
        for j,rule in enumerate(SCORE_RULES):
            ax=axes[i,j]
            for k,(s,t) in enumerate(combos):
                src=(SCORE_BASE/'runs/full'/rule/case) if s==t==128 else (BASE/'runs'/case/rule/f'{s}-{t}')
                y=[]
                for seed in SEEDS:
                    r=json.loads((src/str(seed)/'result.json').read_text())
                    E=(r['primary'] if s==t==128 else r['final'])['energy_Ha']
                    y.append(1000*(E-refs[case]))
                    rows.append(dict(case=case,rule=rule,score_cap=s,search_cap=t,seed=seed,FCI_error_mHa=y[-1]))
                cells[case,rule,s,t]=np.array(y)
                ax.scatter(np.arange(20)*.017-.1615+k,sorted(y),color=['#35648a','#886429'][j],s=17,alpha=.75)
                ax.plot([k-.20,k+.20],[np.mean(y)]*2,color='#172329',lw=2)
            for which in ('D_score','D_search'):
                other=[]
                for fixed in (64,128):
                    a,b=[cells[(case,rule,v,fixed) if which=='D_score' else (case,rule,fixed,v)] for v in (64,128)]
                    other.append(np.r_[a,b])
                def stat(groups):
                    dsum=0.;vsum=0.
                    for a,b in groups:
                        dsum+=b.mean(axis=-1)-a.mean(axis=-1)
                        vsum+=(b.var(axis=-1,ddof=1)+a.var(axis=-1,ddof=1))/20
                    return dsum/np.sqrt(np.maximum(vsum,1e-24))
                obs=stat([(a[:20],a[20:]) for a in other]); hits=0
                for block in range(100):
                    groups=[]
                    for a in other:
                        orders=np.argsort(rng.random((1000,40)),axis=1)
                        vals=a[orders];groups.append((vals[:,:20],vals[:,20:]))
                    hits+=int(np.sum(abs(stat(groups))>=abs(obs)-1e-12))
                contrasts.append(dict(case=case,rule=rule,effect=which,stratified_two_sided_permutation_p=(1+hits)/100001))
            ax.set_title(f"{case.replace('_R', ', R = ')} Å   /   "+('Wγ/C' if rule=='full' else 'CI gradient'))
            ax.set_xticks(range(4),['64 / 64','64 / 128','128 / 64','128 / 128'])
            if i==1:ax.set_xlabel('Score cap / candidate evaluation cap')
            if j==0:ax.set_ylabel('Energy above FCI (mHa)')
            ax.grid(axis='y',alpha=.2)
            ax.spines[['right','top']].set_visible(False)
    prev=0.
    for idx,r in enumerate(sorted(contrasts,key=lambda x:x['stratified_two_sided_permutation_p'])):
        prev=max(prev,min(1.,(8-idx)*r['stratified_two_sided_permutation_p']));r['Holm_p_8_main_effects']=prev
    fig.savefig(BASE/'factorial-distributions.pdf');fig.savefig(BASE/'factorial-distributions.png',dpi=170);plt.close(fig)
    with (BASE/'trial-energies.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(BASE/'sensitivity.json',dict(contrasts=contrasts,unit='independent construction',reference_FCI_Ha=refs,
           scope='post hoc sensitivity, stratified label permutation within fixed other factor; tests sharp null of no effect of that cap at either level; 8 main effects, Holm. Interactions retain primary bootstrap only.'))
if __name__=='__main__':main()
