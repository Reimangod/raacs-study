"""One budgeted IBM Sampler job. Does not resubmit if the remote response was ambiguous."""
import argparse
import hashlib
import inspect
import json
import time

from qiskit import qpy
from prepare import HERE,backend_service,build
from qualification import write

WORK = HERE/'live'
RECORD = WORK/'job.json'
CLAIM = WORK/'submit.started'
HARD_LIMIT = 540

def run(backend_name, prepared=False):
    from qiskit_ibm_runtime import SamplerV2, __version__
    from packaging.version import Version
    service=backend_service()
    if RECORD.exists():
        job=service.job(json.loads(RECORD.read_text())['job_id'])
    else:
        if CLAIM.exists():
            raise RuntimeError('Submission outcome unknown; reconcile on IBM Quantum Workloads.')
        if not prepared:
            build(live=True,backend_name=backend_name)
        data=json.loads((WORK/'preflight.json').read_text())
        if not data['live_backend_used'] or (backend_name and backend_name!=data['backend']):
            raise RuntimeError('The preflight must match the requested live backend')
        if data['estimated_usage_seconds']>480:
            raise RuntimeError('Budget check failed before submission')
        with (WORK/'circuits.qpy').open('rb') as f: circuits=qpy.load(f)
        assert len(circuits)==len(data['entries'])
        expected_methods={'raacs','adapt','hf','fold'}
        assert set(x['method'] for x in data['entries'])==expected_methods
        assert sum(x['shots'] for x in data['entries'])==393216
        assert all(
            x['gate_count']<=data['caps'][0] and x['depth']<=data['caps'][1]
            for x in data['entries'] if x['method'] in {'raacs','adapt'}
        )
        pubs=[(q,None,x['shots']) for q,x in zip(circuits,data['entries'])]
        options={'max_execution_time':HARD_LIMIT,
                 'execution':{'rep_delay':data['rep_delay_seconds'],'init_qubits':True},
                 'twirling':{'enable_gates':False,'enable_measure':False},
                 'dynamical_decoupling':{'enable':False},
                 'environment':{'job_tags':['h12-raacs-adapt-cen2']}}
        sampler=SamplerV2(mode=service.backend(data['backend']),options=options)
        if Version(__version__)>=Version('0.51.0') and 'dry_run' in inspect.signature(sampler.run).parameters:
            try:
                dry=sampler.run(pubs,dry_run=True)
                write(WORK/'dry-run-job.json',dict(job_id=dry.job_id()))
                dry.result()
                dry_seconds=float(dry.usage())
            except Exception as error:
                # Some IBM plans do not permit dry runs. Require a recognized plan restriction.
                message=str(error).lower()
                if not ('plan' in message and ('dry run' in message or 'dry-run' in message)):
                    raise
                write(WORK/'dry-run-not-available.json',dict(reason='The account plan does not support dry runs.'))
            else:
                write(WORK/'dry-run.json',dict(job_id=dry.job_id(),estimated_seconds=dry_seconds))
                if not 0<dry_seconds<=480:raise RuntimeError('IBM dry run exceeds budget or omitted a usage value')
        else:
            write(WORK/'dry-run-not-available.json',dict(reason='Installed SDK is below the documented v0.51.0 minimum.', sdk_version=__version__))
        with CLAIM.open('x') as claim:
            json.dump(dict(backend=data['backend'],max_execution_time=HARD_LIMIT,
                           qpy_sha256=hashlib.sha256((WORK/'circuits.qpy').read_bytes()).hexdigest(),
                           estimated_usage_seconds=data['estimated_usage_seconds']),claim)
        job=sampler.run(pubs)
        write(RECORD,dict(job_id=job.job_id(),backend=data['backend'],max_execution_time=HARD_LIMIT))
        print('Submitted',job.job_id(),flush=True)
    while not job.in_final_state():
        print(job.status(),flush=True)
        time.sleep(20)
    result=job.result()
    data=json.loads((WORK/'preflight.json').read_text())
    assert len(result)==len(data['entries'])
    rows=[]
    for row,value in zip(data['entries'],result):
        counts=value.data.config.get_int_counts()
        assert sum(counts.values())==row['shots']
        rows.append(dict(**row,counts=counts))
    write(WORK/'counts.json',dict(job_id=job.job_id(),backend=data['backend'],qpu_seconds=job.usage(),rows=rows))
    print('Job complete. Run analyze.py live to evaluate the data.',flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--backend')
    args.add_argument('--prepared',action='store_true')
    settings=args.parse_args()
    run(settings.backend,prepared=settings.prepared)
