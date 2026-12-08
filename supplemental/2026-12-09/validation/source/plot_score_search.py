"""Publication-style static plots from audited completed trials only."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import OUTPUT

def main():
    out=OUTPUT/'score-search-v1/analysis'
    assert json.loads((out/'audit.json').read_text())['status']=='COMPLETED'
    rows=list(csv.DictReader((out/'trials.csv').open()))
    criteria=['full','noactivation','noresource','residual','CIgradient','same_pool_QRE','random','full_no_positive_filter']
    labels=['All terms','No gamma\nweight','No resource\nweight','Residual\nonly','CI\ngradient','QRE-like\n(same QE pool)','Random','No positive\ngamma filter']
    colors=['#2463eb','#e47c00','#069e8b','#8a61c9','#bf4163','#367684','#909aa8','#5f8030']
    fig,axes=plt.subplots(2,2,figsize=(16,11));rng=np.random.default_rng(120640)
    for ri,case in enumerate(['BeH2_R2.5','H6_R2.2']):
        for ci,cap in enumerate([64,232]):
            ax=axes[ri,ci]
            for i,(criterion,color) in enumerate(zip(criteria,colors)):
                values=np.array([float(r['error_mHa']) for r in rows if r['case']==case and int(r['cap'])==cap and r['criterion']==criterion]);assert len(values)==20
                ax.scatter(i+rng.uniform(-.15,.15,len(values)),values,color=color,alpha=.45,s=18,zorder=2)
                ax.errorbar(i,float(values.mean()),yerr=float(values.std(ddof=1)),fmt='o',capsize=5,color='#111827',ms=5,lw=1.5,zorder=3)
            ax.set_xticks(range(8),labels,rotation=35,ha='right',fontsize=9)
            ax.set_title(f"{case.replace('_R',' / ')} Å — {cap} candidate evaluations (cap)")
            ax.set_ylabel('Variational energy error (mHa)');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('End-to-end score ablation at a common spin-complete D ≤ 64',fontsize=19)
    fig.subplots_adjust(left=.065,right=.985,top=.92,bottom=.22,hspace=.6,wspace=.22)
    fig.text(.5,.035,'Dots: 20 construction trials per condition. Black marker/error bar: mean ± trial SD.\nK = 4; 100,000 total model shots; maximum QE length 8; 60 CPU-second construction cap.\nSame proposal-generation rule, not identical evolving candidate sets. QRE-like is a ranking control, not full QRE.',ha='center',fontsize=10)
    for ext in ('png','pdf'):fig.savefig(out/f'score-ablation.{ext}',dpi=150)
    plt.close(fig)
    inc=OUTPUT/'incremental-proposals-v1';assert json.loads((inc/'audit.json').read_text())['status']=='COMPLETED'
    data=list(csv.DictReader((inc/'summary.csv').open()));fig,axes=plt.subplots(1,2,figsize=(12,5))
    branches=['classical','measured_only','union','classical_plus_random'];labels=['Classical\nonly','Measured\nonly','Classical +\nmeasured','Classical +\nrandom']
    for ax,pool in zip(axes,['128','all']):
        subset=[r for r in data if r['case']=='H6_R2.2' and r['pool_cap']==pool and r['D_cap']=='64' and r['rule']=='CEN2']
        ordered=[next(r for r in subset if r['branch']==b) for b in branches]
        ax.bar(range(4),[float(r['mean_error_mHa']) for r in ordered],yerr=[float(r['sd_error_mHa']) for r in ordered],capsize=5,color=['#909aa8','#e47c00','#2463eb','#069e8b'])
        ax.set_xticks(range(4),labels);ax.set_ylabel('Variational energy error (mHa)');ax.set_title('Classical pool: '+('128 determinants' if pool=='128' else 'all 178 connected determinants'));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylim(bottom=0)
    fig.suptitle('H6 / 2.2 Å: incremental value of existing measured proposals',fontsize=16)
    fig.subplots_adjust(top=.82,bottom=.25,wspace=.25)
    fig.text(.5,.055,'Fixed 16-determinant baseline; single-pass CEN2 ranking; final D ≤ 64.\nMeasured pools from 10 existing RAACS banks. Random pools match spin-bundle sizes and total cardinality.\nClassical-only bars are deterministic, not 10 independent repetitions. No new circuit construction or QPU shots.',ha='center',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(inc/f'incremental-H6-D64.{ext}',dpi=150)
    plt.close(fig)
    print('Saved audited score-ablation and incremental-proposal plots')

if __name__=='__main__':main()
