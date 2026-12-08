"""Replay journals, independent archived-H scores and singlet energies."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,gzip,lzma,hashlib,json,sqlite3
from io import BytesIO
from collections import defaultdict
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from openfermion import get_sparse_operator,s_squared_operator
from qualification import OUTPUT,REFERENCES,physical,write,digest
from score_search_v2 import BASE,operator_pool
from qualify_score_v2 import sector_ids,key_between
from benchmark.local_sampler_primitives import LocalQE
from benchmark.ansatz import measurement_equivalent_circuit,resources
from raacsnext.sampler import circuit_from_actions
from paperstudy.sparse_raacs import evolve
from spin_budget import select
from frontierloop.io import digest as journal_digest

def load_trajectory(folder):
    path=folder/'construction/score-trajectories.json.xz'
    if path.exists():return json.loads(lzma.decompress(path.read_bytes()))
    return json.loads(gzip.decompress((folder/'construction/score-trajectories.json.gz').read_bytes()))

class Independent:
    def __init__(self,case):
        self.m,self.h,self.g=physical(case);self.sector=sector_ids(self.m);self.index={x:i for i,x in enumerate(self.sector)}
        self.H=sparse.load_npz(REFERENCES/case/'hamiltonian.npz')[self.sector][:,self.sector].toarray()
        self.S=get_sparse_operator(s_squared_operator(self.m['norb']),n_qubits=self.m['n_qubits']).tocsr()[self.sector][:,self.sector].toarray()
        self.ops=operator_pool(self.m['n_qubits']);self.opindex={(o.source,o.target):i for i,o in enumerate(self.ops)}
        self.labels=np.full(self.H.shape,-1,int);self.complete_mask=abs(self.H)>1e-12;np.fill_diagonal(self.complete_mask,False)
        self.bounded_mask=self.complete_mask.copy()
        for j,y in enumerate(self.sector):
            valid=np.flatnonzero(self.complete_mask[:,j]);order=sorted(valid,key=lambda i:(-abs(self.H[i,j]),self.sector[i]))
            self.bounded_mask[order[128:],j]=False
            for i,x in enumerate(self.sector):
                if (x^y).bit_count() in (2,4):self.labels[i,j]=self.opindex[key_between(y,x,self.m['n_qubits'])]
        self.energy_cache={}

    def independent_energy(self,ids):
        key=tuple(ids)
        if key not in self.energy_cache:
            ii=[self.index[x] for x in ids];H=self.H[np.ix_(ii,ii)];S=self.S[np.ix_(ii,ii)]
            w,v=eigh(S);Q=v[:,abs(w)<1e-10];assert Q.shape[1]>0
            self.energy_cache[key]=float(eigh(Q.T@H@Q,eigvals_only=True)[0])
        return self.energy_cache[key]

    def scores(self,record,scope):
        ids=record['CI_ids'];ii=[self.index[x] for x in ids];c=np.array(record['CI_coefficients']);E=record['CI_energy_Ha']
        vec=np.zeros(len(self.sector));vec[ii]=c;hv=self.H@vec
        assert abs(np.linalg.norm(c)-1)<1e-9 and np.linalg.norm(self.S@vec)<1e-8
        assert np.linalg.norm(hv[ii]-E*c)<1e-8 and abs(self.independent_energy(ids)-E)<1e-8
        mask=(self.complete_mask if scope=='full' else self.bounded_mask)[:,ii].copy();mask[ii,:]=False
        matrix=self.H[:,ii];partial=(matrix*mask)@c
        en=abs(partial)**2/np.maximum(abs(E-np.diag(self.H)),1e-4);en[ii]=0
        ti=[self.index[x] for x in record['scope']['target_ids']]
        terms=abs(matrix[ti,:]*c);totals=terms.sum(axis=1)
        weights=en[ti,None]*terms/np.maximum(totals[:,None],1e-100)
        labels=self.labels[np.ix_(ti,ii)];valid=(terms>1e-14)&(totals[:,None]>1e-14)&(labels>=0)
        W=np.bincount(labels[valid],weights=weights[valid],minlength=len(self.ops))
        return W,hv,en,dict(zip(ids,c))

def audit(engineering=False,completed_only=False):
    tag='engineering' if engineering else 'main';protocol=json.loads((BASE/(tag+'-protocol.json')).read_text())
    terminal=json.loads((BASE/(tag+'-terminal.json')).read_text())
    if not completed_only:assert terminal['status']=='COMPLETED' and terminal['failed']==0
    if completed_only:
        assert not engineering
        protocol['specs']=[spec for spec in protocol['specs'] if (BASE/'runs'/spec['scope']/spec['criterion']/spec['case']/str(spec['seed'])/'result.json').exists()]
    outputtag=tag+'-partial' if completed_only else tag
    cache={};checks=defaultdict(int);maxerr=defaultdict(float);rows=[]
    for spec in protocol['specs']:
        case=spec['case'];scope=spec['scope'];criterion=spec['criterion']
        if case not in cache:cache[case]=Independent(case)
        independent=cache[case];m=independent.m
        folder=BASE/('engineering' if engineering else 'runs')/scope/criterion/case/str(spec['seed'])
        result=json.loads((folder/'result.json').read_text());final=json.loads((folder/'independent-final.json').read_text())
        for k,v in spec.items():assert result['config'][k]==v
        db=sqlite3.connect('file:'+str(folder/'construction/draws.sqlite')+'?mode=ro&immutable=1',uri=True)
        ledger=sqlite3.connect('file:'+str(folder/'construction/ledger.sqlite')+'?mode=ro&immutable=1',uri=True)
        paid=cnots=candidates=0;histograms={};archive=defaultdict(int);archive_by_call={};final_hist=None
        for eid,req,payload,metadata in db.execute('SELECT id,request,counts,metadata FROM draws ORDER BY rowid'):
            q=json.loads(req);md=json.loads(metadata)
            with np.load(BytesIO(payload),allow_pickle=False) as z:hist={int(x):int(v) for x,v in zip(z['ids'],z['counts'])}
            row=ledger.execute('SELECT request,reserved,actual,state,artifact_digest FROM draws WHERE event=? AND run=?',(eid,result['run_id'])).fetchone()
            assert row and json.loads(row[0])==q and row[1]==row[2]==q['shots']==sum(hist.values())
            assert row[3]=='COMPLETED' and row[4]==hashlib.sha256(payload).hexdigest()
            assert q['seed']==str(int(journal_digest([result['run_id'],q['role']])[:16],16))
            assert journal_digest(q)==eid
            state={m['hf_id']:1.+0j}
            for action in q['actions']:state=evolve(state,action,m['n_qubits'])
            ids=sorted(state);p=np.array([abs(state[x])**2 for x in ids]);expected=np.random.default_rng(int(q['seed'])).multinomial(q['shots'],p/p.sum())
            assert hist=={x:int(v) for x,v in zip(ids,expected) if v>0}
            paid+=q['shots'];cnots+=q['shots']*md['sampling_resources']['cnot_count'];checks['draws_replayed']+=1
            role=q['role']
            if isinstance(role,list) and role[0]=='independent-final':final_hist=hist
            else:
                histograms[q['circuit_id']]=hist
                if isinstance(role,list) and role[0]=='beam-screen':
                    depth=role[1]
                    if depth not in archive_by_call:archive_by_call[depth]=dict(archive)
                    candidates+=1
                for x,v in hist.items():archive[x]+=v
        assert ledger.execute('SELECT cap FROM budgets WHERE run=?',(result['run_id'],)).fetchone()==(100000,)
        assert ledger.execute("SELECT COUNT(*) FROM draws WHERE state!='COMPLETED'").fetchone()==(0,)
        db.close();ledger.close()
        assert paid==100000==result['total_model_shots'] and cnots==result['costs']['all_model_CNOT_applications']
        assert candidates==result['candidate_draws']<=64 and final_hist=={int(x):v for x,v in final['counts'].items()}
        assert result['pilot_model_shots']+sum(final_hist.values())==100000 and sum(final_hist.values())>=50000
        for readout in result['readouts']:
            weights={int(x):v for x,v in final['probabilities'].items()} if readout['exact_probability'] else final_hist
            ids,info=select(m,weights,readout['D_cap'],readout['exact_probability'])
            assert ids==readout['ids'] and len(ids)<=readout['D_cap']
            delta=abs(independent.independent_energy(ids)-readout['energy_Ha']);assert delta<1e-8
            maxerr['energy_Ha']=max(maxerr['energy_Ha'],delta);checks['readouts_independently_checked']+=1
        trajectory=load_trajectory(folder)
        for record in trajectory['records']:
            if record['call'] in archive_by_call:
                ids,_=select(m,archive_by_call[record['call']],128);assert ids==record['CI_ids'];checks['archive_CI_selections_checked']+=1
            W,hv,en,reference=independent.scores(record,scope);checks['CI_states_independently_checked']+=1
            operators={}
            for p in record['operators']:
                op=LocalQE(tuple(p['operator']['source']),tuple(p['operator']['target']),m['n_qubits'])
                idx=independent.opindex[(op.source,op.target)];delta=abs(W[idx]-p['residual_priority'])
                assert delta<1e-8;maxerr['W']=max(maxerr['W'],delta);operators[op]=p;checks['W_values_checked']+=1
                if criterion=='CIgradient':
                    action=op.action(reference);gradient=float(2*sum(np.conj(hv[independent.index[x]])*a for x,a in action.items()).real)
                    delta=abs(gradient-p['ci_gradient_proxy']);assert delta<1e-8
                    maxerr['gradient']=max(maxerr['gradient'],delta);checks['gradients_checked']+=1
            if scope=='full':assert set(operators)==set(independent.ops)
            for parent in record['parents']:
                counts={int(x):v for x,v in parent['observed'].items()}
                assert counts==histograms[parent['parent_id']]
                qc=circuit_from_actions(m,parent['actions']);old=resources(measurement_equivalent_circuit(qc)[0],len(parent['actions']),len(parent['actions']))
                chosen={LocalQE(tuple(p['source']),tuple(p['target']),m['n_qubits']) for p in parent['selected']};ranked=[]
                for d in parent['details']:
                    op=LocalQE(tuple(d['operator']['source']),tuple(d['operator']['target']),m['n_qubits']);p=operators[op]
                    src=sum(1<<(m['n_qubits']-1-q) for q in op.source);dst=sum(1<<(m['n_qubits']-1-q) for q in op.target)
                    gamma=sum(v for x,v in counts.items() if ((x&src)==src and not x&dst) or ((x&dst)==dst and not x&src))/sum(counts.values())
                    assert abs(gamma-d['gamma'])<1e-14 and d['eligible']==(gamma>0)
                    if not d['eligible']:continue
                    cost=d['cost']
                    if cost is not None and (engineering or op in chosen):
                        q,_=measurement_equivalent_circuit(op.append(qc,np.pi/8));r=resources(q,len(parent['actions'])+1,len(parent['actions'])+1)
                        expectedcost=1+max(0,r['cnot_count']-old['cnot_count'])+.5*max(0,r['cnot_depth']-old['cnot_depth'])
                        assert cost==expectedcost;checks['resource_costs_recompiled']+=1
                    w=p['residual_priority']
                    if criterion=='full':expected=w*gamma/cost
                    elif criterion=='noactivation':expected=w/cost
                    elif criterion=='noresource':expected=w*gamma
                    elif criterion=='residual':expected=w
                    elif criterion=='CIgradient':expected=abs(p['ci_gradient_proxy'])
                    elif criterion=='same_pool_QRE':expected=sum(abs(a)*en[independent.index[x]] for x,a in op.action(reference).items() if x not in reference)
                    elif criterion=='random':expected=int(digest(['score-random',result['run_id'],record['call'],parent['parent_id'],op.identity])[:16],16)/2**64
                    delta=abs(expected-d['score']);assert delta<1e-8
                    maxerr['rank_score']=max(maxerr['rank_score'],delta);checks['rank_scores_checked']+=1;ranked.append((d['score'],op))
                if not parent['fallback']:assert set(op for _,op in sorted(ranked,key=lambda z:(-z[0],z[1]))[:2])==chosen
                else:checks['fallbacks_present']+=1
        rows.append(dict(**spec,result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()))
        write(BASE/(outputtag+'-audit-progress.json'),dict(checked=len(rows),planned=len(protocol['specs']),checks=dict(checks)))
    report=dict(status='PASSED_COMPLETED_SUBSET' if completed_only else 'PASSED',trials=len(rows),checks=dict(checks),max_errors=dict(maxerr),sources=rows,
                all_draws_replayed=True,actual_QPU_shots=0,
                resource_scope='all eligible engineering candidates' if engineering else 'selected main candidates; all engineering eligible candidates previously checked')
    write(BASE/(outputtag+'-audit.json'),report);print(json.dumps({k:v for k,v in report.items() if k!='sources'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--engineering',action='store_true');p.add_argument('--completed-only',action='store_true')
    a=p.parse_args();audit(a.engineering,a.completed_only)
