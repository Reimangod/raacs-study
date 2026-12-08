"""Figures for common spin-complete budgets and circuit-bank controls."""
import os
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import OUTPUT


def main():
    out=OUTPUT/'bank-budget/analysis';audit=json.loads((out/'audit.json').read_text())
    if audit['status']!='COMPLETED':raise RuntimeError('Incomplete batch')
    rows=[r for r in audit['summary'] if r['D_cap']==64];cases=['BeH2_R2.5','H6_R2.2']
    labels=['Joint K1','Joint K2','Joint K4','Independent K2','Independent K4']
    names=['joint-K1','joint-K2','joint-K4','independent-K2','independent-K4']
    colors=['#94a3b8','#0d9488','#2563eb','#d97706','#be123c']
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for i,case in enumerate(cases):
        for j,quota in enumerate(['free','matched64']):
            ax=axes[i,j];data=[next(r for r in rows if r['case']==case and r['method']==name+'-'+quota) for name in names]
            ax.bar(range(5),[r['mean_error_mHa'] for r in data],yerr=[r['sd_error_mHa'] for r in data],capsize=3,color=colors)
            ax.set_xticks(range(5),[x.replace(' ','\n') for x in labels],fontsize=9);ax.set_ylabel('Energy error (mHa)');ax.set_ylim(bottom=0)
            ax.set_title(case.replace('_R',' / ')+' Å — '+('Length cap only' if quota=='free' else '64 evaluated candidates total'))
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Joint circuit selection versus independent searches',fontsize=15)
    fig.text(.5,.018,'All arms: 100,000 total model shots and 60 CPU-second construction cap; maximum QE length 8.\nSpin-complete final determinant budget 64; underfilled spaces retained. Mean ± trial SD, 10 trials.\nIndependent searches split the total budgets equally; final counts are balanced, with discarded excess shots still charged.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.10,1,.95]);fig.savefig(out/'joint-independent-D64.png',dpi=170);fig.savefig(out/'joint-independent-D64.pdf');plt.close(fig)
    old=json.loads((OUTPUT/'spin-budget-crossreadout/audit.json').read_text())['summary']
    classic=list(csv.DictReader((OUTPUT/'classical-spin-budget/summary.csv').open()))
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for case,ax in zip(cases,axes):
        raacs=next(r for r in rows if r['case']==case and r['method']=='joint-K4-free')
        adapt=next(r for r in old if r['case']==case and r['method']=='adapt-qsci-Ns1024' and r['D_cap']==64)
        modified=next(r for r in rows if r['case']==case and r['method']=='ADAPT-spin-bundle')
        hf=next(r for r in old if r['case']==case and r['method']=='hf-separated-exact2-Ns1024' and r['D_cap']==64)
        c=next(r for r in classic if r['case']==case and r['D_cap']=='64' and r['criterion']=='en_energy_importance' and r['per_determinant']=='False')
        data=[raacs,adapt,modified,hf]
        ax.bar(range(5),[r['mean_error_mHa'] for r in data]+[float(c['error_mHa'])],
            yerr=[r['sd_error_mHa'] for r in data]+[0.],capsize=3,color=['#2563eb','#d97706','#7c3aed','#0d9488','#15803d'])
        ax.set_xticks(range(5),['RAACS\njoint K4','ADAPT\noriginal','ADAPT\nmodified S0','HF-sep.*','Classical\nEN bundles'],fontsize=9)
        ax.set_title(case.replace('_R',' / ')+' Å');ax.set_ylabel('Energy error (mHa)');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Common spin-complete final budget: at most 64 determinants',fontsize=14)
    fig.text(.5,.018,'Original ADAPT / HF-sep.* circuits are reprocessed, not retrained. Modified S0 uses this objective during construction.\nRAACS and ADAPT arms use 100,000 model shots; classical EN is deterministic and uses zero quantum shots.\n*Exact two-determinant initialization differs from the paper. Actual dimensions and all classical variants are reported in CSV.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.13,1,.94]);fig.savefig(out/'common-spin-budget-methods.png',dpi=170);fig.savefig(out/'common-spin-budget-methods.pdf');plt.close(fig)
    print('Saved joint/independent and common-spin-budget figures',flush=True)


if __name__=='__main__':main()
