"""Run one independent audit at a pair boundary without overlapping H12 trials."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
w=Path(__file__).resolve().parent
p=w.parents[1]/'outputs/raacs-validation-2026-12-01/h12-paired-cpu-v1'
out=p.parent/'published-controls-audit-v1'
schedule=json.loads((p/'protocol.json').read_text())['schedule']
def command(pid):
    return subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout.strip()
controller=int(sys.argv[1])
script=sys.argv[2] if len(sys.argv)>2 else 'fixed_spin_dimension_published.py'
assert script in ('fixed_spin_dimension_published.py','kemmoku_fixed_circuits.py','published_classical_sources.py','naphthalene_reference.py')
if script in ('kemmoku_fixed_circuits.py','published_classical_sources.py'):
    prior='dimension-run-interval.json' if script.startswith('kemmoku') else 'kemmoku-run-interval.json'
    while not (out/prior).is_file(): time.sleep(2)
    time.sleep(3)
assert command(controller).endswith('/h12_paired_cpu.py')
for attempt in range(1200):
    unfinished=[(i,s,m,p/'runs'/str(s)/m) for i,(s,m) in enumerate(schedule) if not (p/'runs'/str(s)/m/'result.json').is_file()]
    if not unfinished: raise RuntimeError('Timing schedule already finished')
    i,seed,method,folder=unfinished[0]
    if i%2 and (folder/'started.json').is_file():
        pid=json.loads((folder/'started.json').read_text())['pid']
        if ' --method ' in command(pid): break
    time.sleep(1)
else: raise RuntimeError('No inter-pair slot')
assert command(controller).endswith('/h12_paired_cpu.py')
os.kill(controller,signal.SIGSTOP)
try:
    for _ in range(900):
        if (folder/'result.json').is_file() and ' --method ' not in command(pid):break
        if (folder/'failure.json').is_file():raise RuntimeError('Timing child failed')
        time.sleep(1)
    else: raise RuntimeError('Timeout waiting for child')
    assert not any((p/'runs'/str(s)/m/'started.json').exists() for s,m in schedule[i+1:])
    start=time.time()
    rc=subprocess.run([sys.executable,str(w/script)],timeout=900)
    (out/('dimension-run-interval.json' if script.startswith('fixed_') else ('kemmoku-run-interval.json' if script.startswith('kemmoku') else ('classical-run-interval.json' if script.startswith('published') else 'naphthalene-run-interval.json')))).write_text(json.dumps(dict(start=start,finish=time.time(),after_completed_pair=seed,returncode=rc.returncode)))
    rc.check_returncode()
finally:
    os.kill(controller,signal.SIGCONT)
