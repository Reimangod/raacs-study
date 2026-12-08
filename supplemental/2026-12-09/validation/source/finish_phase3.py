"""Observe the specific live batch, then run dependent audit and diagnostics."""
import os,json,time,subprocess
from start_phase1 import OUT,HERE,PYTHON,atomic


def main():
    while not (OUT/'phase3-terminal.json').exists():
        status=json.loads((OUT/'phase3-status.json').read_text())
        os.kill(status['controller_pid'],0) # liveness observation only, no signal
        time.sleep(5)
    records=[]
    for name in ('analyze_phase3.py','spin_space_diagnostic.py','plot_phase3.py'):
        log=OUT/(name.replace('.py','.log'))
        with log.open('w') as stream:
            completed=subprocess.run([str(PYTHON),str(HERE/name)],stdout=stream,stderr=subprocess.STDOUT)
        records.append(dict(script=name,exit_code=completed.returncode,log=str(log.relative_to(OUT))))
        if completed.returncode:break
    atomic(OUT/'phase3-postprocessing-terminal.json',dict(records=records,passed=len(records)==3 and all(r['exit_code']==0 for r in records)))
    print(json.dumps(records),flush=True)


if __name__=='__main__':main()
