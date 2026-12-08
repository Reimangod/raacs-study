"""Predeclared 38 contrasts, development-molecule results only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,html,json
from collections import defaultdict,Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import OUTPUT,write
from score_search_v2 import BASE,CASES,CRITERIA,SCOPES

LABELS={'full':'W gamma / C','noactivation':'W / C','noresource':'W gamma','residual':'W only',
        'CIgradient':'CI gradient','same_pool_QRE':'QRE-like score','random':'Random'}

def csvwrite(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def contrast(x,y,rng):
    x=np.asarray(x);y=np.asarray(y);nx=len(x);ny=len(y)
    boot=rng.choice(x,(20000,nx)).mean(1)-rng.choice(y,(20000,ny)).mean(1)
    lo,hi=np.quantile(boot,[.025,.975]);delta=x.mean()-y.mean()
    def statistic(a,b):
        den=np.sqrt(np.var(a,axis=-1,ddof=1)/nx+np.var(b,axis=-1,ddof=1)/ny)
        return (np.mean(a,axis=-1)-np.mean(b,axis=-1))/np.maximum(den,1e-14)
    obs=abs(statistic(x,y));pool=np.r_[x,y];hits=0
    for _ in range(20):
        perms=np.array([rng.permutation(pool) for __ in range(1000)])
        hits+=int(np.sum(abs(statistic(perms[:,:nx],perms[:,nx:]))>=obs-1e-12))
    return dict(mean_difference_mHa=float(delta),bootstrap95_low_mHa=float(lo),bootstrap95_high_mHa=float(hi),
                permutation_p=(hits+1)/20001,statistic='Welch-studentized independent permutation')

def main():
    audit=json.loads((BASE/'main-audit.json').read_text());assert audit['status']=='PASSED' and audit['trials']==560
    protocol=json.loads((BASE/'main-protocol.json').read_text());assert len(protocol['specs'])==560
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    out=BASE/'analysis';out.mkdir(exist_ok=True);trials=[];reads=[];groups=defaultdict(list)
    for spec in protocol['specs']:
        folder=BASE/'runs'/spec['scope']/spec['criterion']/spec['case']/str(spec['seed'])
        r=json.loads((folder/'result.json').read_text());primary=r['primary']
        final=json.loads((folder/'independent-final.json').read_text());exact=next(x for x in r['readouts'] if x['D_cap']==128 and x['exact_probability'])
        row=dict(**spec,energy_Ha=primary['energy_Ha'],error_mHa=1000*(primary['energy_Ha']-refs[spec['case']]),
                 actual_d=primary['actual_d'],singlet_dimension=primary['singlet_dimension'],
                 candidate_draws=r['candidate_draws'],pilot_shots=r['pilot_model_shots'],final_shots=r['final_shots'],
                 construction_CPU_seconds=r['construction_CPU_seconds'],all_model_CNOT_applications=r['costs']['all_model_CNOT_applications'],
                 final_QE_length=len(final['actions']),final_CNOTs=final['resources']['cnot_count'],
                 stop=r['construction_stop_reason'],fallbacks=r['score_fallback_calls'],
                 construction_timing_complete=r.get('construction_timing_complete',True),
                 finite_minus_exact_mHa=1000*(primary['energy_Ha']-exact['energy_Ha']))
        trials.append(row);groups[spec['case'],spec['scope'],spec['criterion']].append(row)
        for readout in r['readouts']:
            assert readout['energy_Ha']>=refs[spec['case']]-1e-8
            reads.append(dict(**spec,D_cap=readout['D_cap'],exact_probability=readout['exact_probability'],actual_d=readout['actual_d'],
                              energy_Ha=readout['energy_Ha'],error_mHa=1000*(readout['energy_Ha']-refs[spec['case']])))
    rng=np.random.default_rng(202612022);summary=[]
    for case in CASES:
        for scope in SCOPES:
            for criterion in CRITERIA:
                rows=groups[case,scope,criterion];assert len(rows)==20
                errors=np.array([r['error_mHa'] for r in rows]);boot=rng.choice(errors,(20000,20)).mean(1);lo,hi=np.quantile(boot,[.025,.975])
                summary.append(dict(case=case,scope=scope,criterion=criterion,n=20,mean_error_mHa=float(errors.mean()),
                    sd_error_mHa=float(errors.std(ddof=1)),median_error_mHa=float(np.median(errors)),mean95_low_mHa=float(lo),mean95_high_mHa=float(hi),
                    min_actual_d=min(r['actual_d'] for r in rows),max_actual_d=max(r['actual_d'] for r in rows),
                    mean_CNOT_applications=float(np.mean([r['all_model_CNOT_applications'] for r in rows])),
                    mean_construction_CPU_seconds=float(np.mean([r['construction_CPU_seconds'] for r in rows if r['construction_timing_complete']])) if any(r['construction_timing_complete'] for r in rows) else None,
                    CPU_timing_valid_trials=sum(r['construction_timing_complete'] for r in rows),
                    min_candidate_draws=min(r['candidate_draws'] for r in rows),max_candidate_draws=max(r['candidate_draws'] for r in rows),
                    total_fallbacks=sum(r['fallbacks'] for r in rows),stop_counts=json.dumps(dict(Counter(r['stop'] for r in rows))),
                    successes_1p6mHa=int(sum(errors<=1.6)),successes_10mHa=int(sum(errors<=10))))
    contrasts=[]
    values=lambda case,scope,criterion:[r['error_mHa'] for r in groups[case,scope,criterion]]
    for case in CASES:
        for scope in SCOPES:
            for other in CRITERIA[1:]:
                contrasts.append(dict(kind='full_score_minus_alternative',case=case,scope=scope,criterion=other,
                    **contrast(values(case,scope,'full'),values(case,scope,other),rng)))
        for criterion in CRITERIA:
            contrasts.append(dict(kind='full_pool_minus_bounded',case=case,scope='contrast',criterion=criterion,
                **contrast(values(case,'full',criterion),values(case,'bounded',criterion),rng)))
    assert len(contrasts)==38
    previous=0.
    for rank,i in enumerate(sorted(range(38),key=lambda i:contrasts[i]['permutation_p'])):
        previous=max(previous,min(1.,(38-rank)*contrasts[i]['permutation_p']));contrasts[i]['Holm_p']=previous
    csvwrite(out/'trials.csv',trials);csvwrite(out/'readouts.csv',reads);csvwrite(out/'summary.csv',summary);csvwrite(out/'contrasts.csv',contrasts)
    write(out/'summary.json',dict(groups=summary,contrasts=contrasts,primary_D=128,new_constructions=560,
        new_model_shots=56000000,engineering_constructions_separate=28,engineering_model_shots_separate=2800000,actual_QPU_shots=0,
        mean_intervals_are_unadjusted=True,Holm_family_size=38,practical_equivalence_not_tested=True,
        limitations=['Previously studied molecules','K1 and max8QE','modified singlet D128 at all3stages',
                    'Full vs bounded changes parent,target,operator caps; not a one-factor screening decomposition',
                    'Same-pool QRE-like ranking is not QRE method','CPU cost is simulation cost, not QPU runtime']))
    lines=['D128・1回路・全演算子候補の選択基準比較','',
           '560独立構成。既存2系×7規則×2候補生成×20構成。実装確認28構成は解析から除外。',
           '参照CI・候補評価・最終評価は全てスピン補完後D128上限、厳密な一重項。原RAACSの改変版。',
           '全候補は570局所QE、親・外部配置・演算子個数の打切りなし。結合要素のしきい値1e-12は残す。',
           '従来候補は親ごと128結合、外部配置128、演算子32の上限。全条件でgamma>0の適用条件を共通にする。',
           '各10万モデル測定、候補評価64回まで、回路長8まで。実機測定は0。',
           '平均差の95%区間は未補正、検定は38比較へのHolm補正。独立構成として解析し、対応付き解析はしない。','']
    for case in CASES:
        lines.append(case+'：平均誤差 ± 標準偏差（mHa）')
        for criterion in CRITERIA:
            a=next(r for r in summary if r['case']==case and r['scope']=='bounded' and r['criterion']==criterion)
            b=next(r for r in summary if r['case']==case and r['scope']=='full' and r['criterion']==criterion)
            lines.append(f"{LABELS[criterion]}: 従来候補 {a['mean_error_mHa']:.6f} ± {a['sd_error_mHa']:.6f}; 全候補 {b['mean_error_mHa']:.6f} ± {b['sd_error_mHa']:.6f}")
        lines.append('')
    lines.append('38比較のうちHolm補正後p<0.05の比較（負値は左側の条件の誤差が小さい）：')
    significant=[r for r in contrasts if r['Holm_p']<.05 and abs(r['mean_difference_mHa'])>1e-5]
    if not significant:lines.append('該当なし。差がないことや同等性を証明したという意味ではない。')
    for r in significant:
        lines.append(f"{r['case']} / {r['kind']} / {r['scope']} / {r['criterion']}: 差 {r['mean_difference_mHa']:.6f} mHa, 95%区間 [{r['bootstrap95_low_mHa']:.6f}, {r['bootstrap95_high_mHa']:.6f}], Holm p={r['Holm_p']:.6g}")
    lines+=['','停止理由：'+json.dumps(dict(Counter(r['stop'] for r in trials)),ensure_ascii=False),
            '構成時間が完全に得られない復旧系列はCPU平均から除外し、CPU_timing_valid_trialsに有効件数を記録する。エネルギーと測定数からは除外しない。',
            '数値検算の許容差1e-8 Ha（1e-5 mHa）以内の差は、p値だけで数値的な改善と解釈しない。',
            '途中の候補評価数・実際のCI次元・全乱数試行はtrials.csvに保存。',
            '過去のD64/K4実験から参照CIのスピン規則も変更しているので、過去との差をDまたはK単独の効果には帰さない。',
            '全候補と従来候補の差には複数の打切り変更が含まれる。独立した打切り診断は別に必要。',
            '本比較は式の条件付き効果を調べる。QRE原法、反復古典法、未使用分子、量子優位性との比較を完了したものではない。',
            'ADAPT-QSCI: https://arxiv.org/html/2311.01105v2',
            'QRE: https://arxiv.org/html/2611.12672v1']
    (out/'findings.txt').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(15,10));colors=['#2563eb','#b45309'];plotrng=np.random.default_rng(422)
    for i,case in enumerate(CASES):
        for j,scope in enumerate(SCOPES):
            ax=axes[i,j]
            for k,criterion in enumerate(CRITERIA):
                yy=values(case,scope,criterion)
                ax.scatter(k+plotrng.uniform(-.15,.15,20),yy,s=16,alpha=.45,color=colors[j])
                group=next(r for r in summary if (r['case'],r['scope'],r['criterion'])==(case,scope,criterion))
                mean=group['mean_error_mHa'];ax.errorbar(k,mean,yerr=[[max(0,mean-group['mean95_low_mHa'])],[max(0,group['mean95_high_mHa']-mean)]],fmt='o',color='black',capsize=4,ms=4)
            ax.set_xticks(range(7),[LABELS[c] for c in CRITERIA],rotation=30,ha='right',fontsize=9)
            ax.set_title(case+' / '+('Preselected operators' if scope=='bounded' else 'All 570 QE operators'))
            ax.set_ylabel('Variational energy error (mHa)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('D <= 128 at all three CI stages; one circuit; 560 new constructions',fontsize=17)
    fig.subplots_adjust(top=.92,bottom=.19,left=.07,right=.98,wspace=.22,hspace=.55)
    fig.text(.5,.035,'Dots: 20 independent constructions. Black bars: unadjusted 95% bootstrap intervals for the mean.\n100,000 model shots / construction; at most 64 candidate evaluations and 8 QE rotations.\nModified RAACS controls on two development molecules. QRE-like score is not the full QRE algorithm.',ha='center',fontsize=10)
    for suffix in ('png','pdf'):fig.savefig(out/('score-comparison.'+suffix),dpi=160)
    plt.close(fig)
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ['case','scope','criterion','mean_error_mHa','sd_error_mHa','mean_CNOT_applications','mean_construction_CPU_seconds'])+'</tr>' for r in summary)
    doc='<meta charset="utf-8"><title>D128 score comparison</title><style>body{max-width:1150px;margin:40px auto;font:16px/1.8 sans-serif;padding:0 24px}pre{white-space:pre-wrap}td,th{padding:6px;border-bottom:1px solid #ddd}img{width:100%}table{font-size:12px}</style>'
    doc+='<h1>D128・1回路の選択基準比較</h1><img src="score-comparison.png"><pre>'+html.escape('\n'.join(lines))+'</pre>'
    doc+='<table><tr><th>系</th><th>候補</th><th>規則</th><th>平均誤差/mHa</th><th>標準偏差</th><th>総CNOT適用回数</th><th>構成CPU秒</th></tr>'+table+'</table>'
    (out/'report.html').write_text(doc)
    print(json.dumps(dict(trials=len(trials),contrasts=38,Holm_significant=len(significant),full_goal_complete=False)),flush=True)

if __name__=='__main__':main()
