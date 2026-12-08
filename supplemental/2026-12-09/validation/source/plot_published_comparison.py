"""Plot descriptive energy errors at the same number of singlet basis functions."""
from audit_published_comparisons import OUT,CASES
from collections import defaultdict
from pathlib import Path
import json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
FONTS=['/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc','/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc']
for file in FONTS:
    if Path(file).is_file():
        font_manager.fontManager.addfont(file)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=file).get_name()
        break
plt.rcParams['axes.unicode_minus']=False
plt.rcParams['font.size']=10
table=json.loads((OUT/'audit.json').read_text())['rows']
refs={r['case']:statistics.mean(r['final_energy_Ha'])-r['error_mHa']/1000 for r in table if r['method']=='B4' and r['case'] in CASES[-2:]}
records=json.loads((OUT/'fixed-spin-dimensions.json').read_text())['rows']
classical=json.loads((OUT/'classical-sources.json').read_text())['controls']
fig,axes=plt.subplots(1,2,figsize=(9.3,4.8))
colors={'B4':'#00695c','LUCJ1':'#9f532c','LUCJ2':'#ba7935','LUCJ4':'#865458','SqDRIFT20':'#364d9c','EN_sum':'#182435','coupling_max':'#696e78'}
for ax,case,title in zip(axes,CASES[-2:],['ナフタレン','N₂  1.2 Å']):
    group=defaultdict(lambda:defaultdict(list))
    for r in records:
        if r['case']==case and r['rule']=='block_energy':
            group[r['method']][r['dim']].append(1000*(r['energy_Ha']-refs[case]))
    for r in classical:
        if r['case']==case:
            for result in r['values']:
                if result['rule']=='block_energy':
                    group[r['source']][result['dim']].append(1000*(result['energy_Ha']-refs[case]))
    for name,color in colors.items():
        xs=sorted(group[name]);ys=[statistics.mean(group[name][x]) for x in xs]
        labels={'B4':'RAACS','EN_sum':'古典 EN','coupling_max':'古典 |H|'}
        cat=name in ('EN_sum','coupling_max')
        ax.plot(xs,ys,'--' if cat else '-',color=color,label=labels.get(name,name),marker='s' if cat else 'o',lw=2.4 if name=='B4' else 1.25,ms=4.6)
        if name=='B4':
            ax.fill_between(xs,[min(group[name][x]) for x in xs],[max(group[name][x]) for x in xs],alpha=.12,color=color,linewidth=0)
    ax.set_title(title,loc='left',fontsize=13)
    ax.set_xlabel('一重項の基底数')
    ax.set_xticks(sorted(group['B4']))
    ax.grid(axis='y',alpha=.22)
    for side in ('right','top'):ax.spines[side].set_visible(False)
axes[0].set_ylabel('参照値からの誤差（mHa）')
handles,labels=axes[1].get_legend_handles_labels()
fig.legend(handles,labels,ncol=7,fontsize=8,frameon=False,loc='lower center',bbox_to_anchor=(.5,.004))
fig.tight_layout(rect=(0,.07,1,1))
fig.savefig(OUT/'同一次元のエネルギー誤差.png',dpi=190)
