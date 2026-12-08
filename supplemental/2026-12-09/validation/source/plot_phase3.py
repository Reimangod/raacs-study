"""Plots of audited D64 results, retaining readout and method caveats."""
import os
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import OUTPUT


def main():
    out=OUTPUT/'phase3-analysis';audit=json.loads((out/'audit.json').read_text())
    if audit['status']!='COMPLETED':raise RuntimeError('Audit not terminal')
    summary=audit['summary'];cases=['BeH2_R2.5','H6_R2.2'];spaces=['product','raw']
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for i,case in enumerate(cases):
        for j,space in enumerate(spaces):
            ax=axes[i,j];stages=['native','screen','joint','both']
            data=[next(r for r in summary if r['case']==case and r['method']==f'phase3-{space}-D64-{s}' and r['space']==space) for s in stages]
            ax.bar(range(4),[r['mean_error_mHa'] for r in data],yerr=[r['sd_error_mHa'] for r in data],capsize=4,
                   color=['#64748b','#d97706','#0d9488','#2563eb'])
            ax.set_xticks(range(4),['Original\nscores','Screen\naligned','Bank selection\naligned','Both\naligned'])
            ax.set_title(case.replace('_R',' / ')+' Å — '+('Product space' if space=='product' else 'Observed determinants + HF'))
            ax.set_ylabel('Energy error (mHa)');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Which scoring stage matters? Final cap: 64 determinants',fontsize=14)
    fig.text(.5,.015,'Mean ± trial SD; 10 independent constructions per arm; 100,000 total model shots. Exact S=0 in final spaces.\nProposal CI/pool and spin-string novelty tie rule remain unchanged. Noiseless classical simulations.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.075,1,.95]);fig.savefig(out/'stage-alignment-D64.png',dpi=170);fig.savefig(out/'stage-alignment-D64.pdf');plt.close(fig)
    classical=list(csv.DictReader((OUTPUT/'analysis/classical-summary.csv').open()))
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for i,case in enumerate(cases):
        for j,space in enumerate(spaces):
            ax=axes[i,j];methods=[f'phase3-{space}-D64-both','adapt-qsci-Ns1024-D64','hf-separated-exact2-Ns1024-D64']
            data=[next(r for r in summary if r['case']==case and r['method']==s and r['space']==space) for s in methods]
            mean=[r['mean_error_mHa'] for r in data];sd=[r['sd_error_mHa'] for r in data]
            labels=['RAACS\nboth aligned','ADAPT\n1024/step','HF-sep.*\n1024/step'];colors=['#2563eb','#b45309','#7c3aed']
            if space=='product':
                c=next(r for r in classical if r['case']==case and r['method']=='classical_product_greedy' and r['criterion']=='en_energy_importance' and r['R']=='8' and r['parent_cap']=='')
                mean.append(float(c['error_mHa']));sd.append(0.);labels.append('Classical\nEN direct');colors.append('#15803d')
            ax.bar(range(len(mean)),mean,yerr=sd,capsize=4,color=colors)
            ax.set_xticks(range(len(mean)),labels);ax.set_ylabel('Energy error (mHa)');ax.set_ylim(bottom=0)
            ax.set_title(case.replace('_R',' / ')+' Å — '+('Product space' if space=='product' else 'Observed determinants + HF'))
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('D64 comparison under two final singlet readouts',fontsize=14)
    fig.text(.5,.012,'Mean ± trial SD (10 runs); actual D may be below 64. RAACS is constructed for each final objective.\nADAPT retains native Sz-sector search; these are common final readouts, not all-method S=0 objective alignment.\n*Exact two-determinant initializer, not original greedy preparation. Classical EN direct is deterministic.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.095,1,.95]);fig.savefig(out/'method-comparison-D64.png',dpi=170);fig.savefig(out/'method-comparison-D64.pdf');plt.close(fig)
    print('Saved four phase3 plot files',flush=True)


if __name__=='__main__':main()
