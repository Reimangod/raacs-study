"""Standalone scientific plots of the already audited data."""
import os
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import OUTPUT,CASES


def main():
    out=OUTPUT/'analysis';audit=json.loads((out/'audit.json').read_text())
    if audit['status']!='COMPLETE_BATCHES':raise RuntimeError('Wait for registered batches before final plots')
    groups=list(csv.DictReader((out/'group-summary.csv').open()))
    mins=list(csv.DictReader((out/'restricted-space-minima.csv').open()))
    ct=list(csv.DictReader((out/'classical-summary.csv').open()))
    fig,axes=plt.subplots(2,3,figsize=(13,8));colors=['#64748b','#2563eb','#b45309','#7c3aed','#15803d']
    for case,ax in zip(CASES,axes.ravel()):
        phase='phase1' if case.startswith('LiH') else 'phase2'
        methods=[f'{phase}-native',f'{phase}-aligned-R4','adapt-qsci-Ns1024','hf-separated-exact2-Ns1024']
        labels=['RAACS\noriginal','RAACS\naligned','ADAPT\n1024/step','HF-sep.*\n1024/step','Classical\nEN direct']
        means=[];deviations=[]
        for method in methods:
            row=next(r for r in groups if r['case']==case and r['method']==method and int(r['R'])==4)
            if int(row['n'])!=10:raise RuntimeError('Incomplete group')
            means.append(float(row['mean_error_mHa']));deviations.append(float(row['sd_error_mHa']))
        row=next(r for r in ct if r['case']==case and r['method']=='classical_product_greedy' and r['criterion']=='en_energy_importance' and r['parent_cap']=='' and r['R']=='4')
        means.append(float(row['error_mHa']));deviations.append(0.)
        floor=float(next(r for r in mins if r['case']==case and r['R']=='4')['error_floor_mHa'])
        ax.bar(np.arange(5),means,color=colors,yerr=deviations,capsize=3)
        ax.axhline(floor,color='#111827',ls='--',lw=1.2,label='Restricted-family minimum')
        ax.set_xticks(np.arange(5),labels,fontsize=8);ax.set_ylabel('Energy error (mHa)');ax.set_title(case.replace('_R','  r=')+' Å');ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0,0].legend(fontsize=7,loc='upper left')
    fig.suptitle('Common singlet readout: at most 4 spin strings / 16 determinants',fontsize=14)
    fig.text(.5,.015,'Noiseless simulations; 100,000 total shots; means ± trial SD (10 runs). *Exact two-determinant initializer; not original paper preparation.\nClassical EN direct is deterministic. Dashed line is an exhaustive bound only for the restricted readout family.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.95]);fig.savefig(out/'comparison-R4.png',dpi=180);fig.savefig(out/'comparison-R4.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    variants=['aligned-R4','aligned-R4-K1','aligned-R4-K2','aligned-R4-noresource','aligned-R4-noactivation','aligned-R4-residual','aligned-R4-gradient','aligned-R4-random']
    labels=['Full / K4','K1','K2','No cost','No activity weight','Residual only','CI gradient','Random']
    for case,ax in zip(['BeH2_R2.5','H6_R2.2'],axes):
        for i,(variant,label) in enumerate(zip(variants,labels)):
            r=next(x for x in groups if x['case']==case and x['method']=='phase2-'+variant and x['R']=='4')
            ax.errorbar(float(r['mean_total_CNOT_applications'])/1e6,float(r['mean_error_mHa']),yerr=float(r['sd_error_mHa']),fmt='o',label=label,capsize=3)
        ax.set_title(case);ax.set_xlabel('Total CNOT applications / 10^6');ax.set_ylabel('Energy error (mHa)');ax.grid(alpha=.2)
    axes[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
    fig.suptitle('Exploratory score / circuit-bank ablations (mean ± trial SD)');fig.tight_layout();fig.savefig(out/'ablation-cost-error.png',dpi=180);plt.close(fig)
    cross=json.loads((OUTPUT/'readout-crosscheck/summary.json').read_text())['summary']
    fig,axes=plt.subplots(2,3,figsize=(12,7.5))
    for case,ax in zip(CASES,axes.ravel()):
        phase='phase1' if case.startswith('LiH') else 'phase2';methods=[f'{phase}-aligned-R4','adapt-qsci-Ns1024','hf-separated-exact2-Ns1024']
        rs=[next(r for r in cross if r['case']==case and r['method']==method) for method in methods];x=np.arange(3)
        ax.bar(x-.18,[r['mean_product_error_mHa'] for r in rs],width=.36,color='#2563eb',label='Product space (R <= 4)')
        ax.bar(x+.18,[r['mean_raw_singlet_error_mHa'] for r in rs],width=.36,color='#ea580c',label='Observed determinants + HF (D <= 16)')
        ax.set_xticks(x,['RAACS aligned','ADAPT','HF-sep.*'],fontsize=8);ax.set_title(case.replace('_R','  r=')+' Å');ax.set_ylabel('Mean energy error (mHa)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Readout sensitivity: fixed circuits and identical independent final samples')
    fig.text(.5,.015,'Exact S=0 in both readouts. Actual dimensions may be below the cap. Circuits were not reoptimized for the alternate readout.\nADAPT / HF-separated use 1024 shots per construction step; HF-sep.* uses the explicitly counted exact two-determinant initializer.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.95]);fig.savefig(out/'readout-sensitivity.png',dpi=180);plt.close(fig)
    print('Saved comparison-R4.png/.pdf and ablation-cost-error.png')


if __name__=='__main__':main()
